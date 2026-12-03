"""Snapshot pool for hybrid models' per-request recurrent state.

Hybrid models (Qwen3.5 and friends) keep two kinds of state: paged KV for the
full-attention layers, and a recurrent state (plus a short conv state) per linear
layer that is a function of the *whole* prefix.  Prefix reuse therefore needs
both: a radix node may only be reused when its paged KV is cached **and** a state
snapshot exists at that boundary.  This pool owns the snapshots.

A snapshot covers every linear layer at one token boundary (states are only
self-consistent per boundary, never per layer), is reference counted by the radix
nodes that point at it, and is evicted LRU-first once nothing references it.
See `docs/混合模型_KV与递归状态共存的缓存设计.md` for the matching rule.
"""

import os
from dataclasses import dataclass

import torch

from miniinfer.utils import get_logger

from . import packed_codec

tier = None  # Legacy Rust TierDir removed; C++ L2 tier lands in Phase 3.
from .tier_io import (
  KIND_STATE_SNAP,
  QUANT_FP32 as _QUANT_FP32,
  QUANT_INT8 as _QUANT_INT8,
  ExtentRef,
  FlashExtentStore,
  HostExtentArena,
  TierRecord,
  TokenBucket,
  align_up,
)

logger = get_logger(__name__)


def _bandwidth_from_env(name: str, default_gbps: float) -> float:
  """带宽标定值（GB/s → B/s）；非法值退回默认，不抛。"""
  try:
    return float(os.environ.get(name, default_gbps)) * 1e9
  except (TypeError, ValueError):
    return default_gbps * 1e9


def host_tier_bandwidth() -> float:
  """L2 主机的有效带宽（与 `MINIINFER_HICACHE_BW_GBPS` 同口径）。"""
  return _bandwidth_from_env("MINIINFER_HICACHE_BW_GBPS", 6.0)


def flash_tier_bandwidth() -> float:
  """L3 的有效带宽（NVMe/eMMC 差异很大，必须按机型标定）。"""
  return _bandwidth_from_env("MINIINFER_TIER_FLASH_BW_GBPS", 1.8)


def _flash_capacity_bytes(flash) -> int:
  """目录里 flash 后端的字节预算（L3 是 append-only 文件，容量是**策略**数字）。"""
  if flash is None:
    return 0
  mb = float(os.environ.get("MINIINFER_TIER_FLASH_CAPACITY_MB", "4096"))
  return max(int(mb * (1 << 20)), 1)


#: L3 目录键的盐：同一段前缀的 L2 快照与 L3 记录必须是**两个**目录对象（生命周期不同）。
_FLASH_KEY_SALT = 1 << 62


@dataclass(frozen=True)
class HybridStateSpec:
  """Shape/dtype description of one snapshot."""

  num_layers: int  # linear-attention layers only
  num_value_heads: int
  key_head_dim: int
  value_head_dim: int
  conv_dim: int
  conv_kernel: int
  recurrent_dtype: torch.dtype = torch.float32
  conv_dtype: torch.dtype = torch.bfloat16
  #: 快照里 recurrent 状态的存储方式：``none`` 原样存（recurrent_dtype），
  #: ``int8`` 存 int8 + per-(head, k-channel) 对称 scale（约 4× 容量），
  #: ``packed6``/``packed4`` 存**真 bitstream**（`packed_codec`）+ 每组 FP16/FP32 scale。
  #: 运行缓冲始终是全精度（recurrent_dtype）——量化误差只在「存一次/读一次」发生，
  #: 不会每一步都回到递推里累积（同 SGLang MambaCheckpointPool 的取舍）。
  #: 实测（`experiments/quantization`，4 篇自然文档、prefix 1024）：packed6 的
  #: ΔNLL 在 ±0.03 nat 内（近无损），packed4 裸量化 +0.38…+0.58 nat，
  #: 加固定 Hadamard 后回到 +0.02…+0.07 nat。
  recurrent_store: str = "none"
  #: packed 存储的量化分组（沿 Dv 轴）与可选正交变换（none|hadamard）。
  recurrent_group: int = 128
  recurrent_transform: str = "none"
  #: ``mixed46`` 的离线冻结参数；外层 tuple 按 GDN pool layer rank，内层按 value head。
  recurrent_layer_bits: tuple[tuple[int, ...], ...] | None = None
  recurrent_layer_clips: tuple[tuple[float, ...], ...] | None = None
  recurrent_codec_sha256: str = ""
  #: Packed code scale plane. ``None`` preserves the historical working-state
  #: dtype; recovery-aware mixed46 freezes FP16 scales as calibrated.
  recurrent_scale_dtype: torch.dtype | None = None

  @property
  def packed_scale_dtype(self) -> torch.dtype:
    return (
      self.recurrent_dtype if self.recurrent_scale_dtype is None else self.recurrent_scale_dtype
    )

  @property
  def packed_bits(self) -> int:
    """6/4 when a packed bitstream is requested, else 0."""
    if self.recurrent_store == "packed6":
      return 6
    if self.recurrent_store == "packed4":
      return 4
    return 0

  @property
  def recurrent_elems(self) -> int:
    return self.num_layers * self.num_value_heads * self.key_head_dim * self.value_head_dim

  @property
  def recurrent_store_itemsize(self) -> int:
    if self.recurrent_store == "int8":
      return 1
    return torch.tensor([], dtype=self.recurrent_dtype).element_size()

  @property
  def recurrent_scale_elems(self) -> int:
    """int8 模式下每个快照的 scale 元素数（[Hv, Dk, 1]）。"""
    if self.recurrent_store != "int8":
      return 0
    return self.num_layers * self.num_value_heads * self.key_head_dim

  def packed_layout(self) -> dict | None:
    """Bitstream geometry of a packed snapshot (None when not packed).

    Returns `bytes_per_row` (the packed stream for one (head, key-channel) row),
    `n_groups` (scale count per row) and the padded column count. The engine stores
    one row's stream separately so a row can be replaced without touching its
    neighbours.
    """
    bits = self.packed_bits
    mixed = self.recurrent_store == "mixed46"
    if not bits and not mixed:
      return None
    group = max(1, int(self.recurrent_group))
    cols = int(self.value_head_dim)
    cols_padded = cols + ((-cols) % group)
    base = {
      "bits": bits,
      "group": group,
      "cols": cols,
      "cols_padded": cols_padded,
      "n_groups": cols_padded // group,
      "rows": self.num_value_heads * self.key_head_dim,
    }
    if not mixed:
      return {
        **base,
        "mixed": False,
        "bytes_per_row": packed_codec.bytes_for_codes(cols_padded, bits),
      }
    layer_bits = self.recurrent_layer_bits
    layer_clips = self.recurrent_layer_clips
    if layer_bits is None or layer_clips is None:
      raise ValueError("mixed46 needs recurrent_layer_bits and recurrent_layer_clips")
    if len(layer_bits) != self.num_layers or len(layer_clips) != self.num_layers:
      raise ValueError("mixed46 layer map does not match num_layers")
    layers = []
    for layer, (head_bits, head_clips) in enumerate(zip(layer_bits, layer_clips)):
      if len(head_bits) != self.num_value_heads or len(head_clips) != self.num_value_heads:
        raise ValueError(f"mixed46 layer {layer} does not match num_value_heads")
      if any(int(x) not in (4, 6) for x in head_bits):
        raise ValueError(f"mixed46 layer {layer} has a bit width outside 4/6")
      if any(float(x) <= 0 for x in head_clips):
        raise ValueError(f"mixed46 layer {layer} has a non-positive clip")
      offsets: list[tuple[int, int] | None] = [None] * self.num_value_heads
      bit_groups = {}
      byte_cursor = 0
      for head_bit in (4, 6):
        heads = tuple(i for i, value in enumerate(head_bits) if int(value) == head_bit)
        start = byte_cursor
        per_row = packed_codec.bytes_for_codes(cols_padded, head_bit)
        for head in heads:
          head_bytes = self.key_head_dim * per_row
          offsets[head] = (byte_cursor, byte_cursor + head_bytes)
          byte_cursor += head_bytes
        bit_groups[head_bit] = {
          "heads": heads,
          "range": (start, byte_cursor),
          "bytes_per_row": per_row,
        }
      layers.append(
        {
          "bits": tuple(int(x) for x in head_bits),
          "clips": tuple(float(x) for x in head_clips),
          "head_offsets": tuple(offsets),
          "bit_groups": bit_groups,
          "code_bytes": byte_cursor,
        }
      )
    return {**base, "mixed": True, "layers": tuple(layers)}

  @property
  def conv_elems(self) -> int:
    return self.num_layers * self.conv_dim * self.conv_kernel

  def bytes_per_snapshot(self) -> int:
    conv_itemsize = torch.tensor([], dtype=self.conv_dtype).element_size()
    layout = self.packed_layout()
    if layout is not None:
      if layout.get("mixed"):
        code_bytes = sum(layer["code_bytes"] for layer in layout["layers"])
        scale_bytes = (
          self.num_layers
          * layout["rows"]
          * layout["n_groups"]
          * torch.tensor([], dtype=self.packed_scale_dtype).element_size()
        )
        return code_bytes + scale_bytes + self.conv_elems * conv_itemsize
      rep = packed_codec.state_bytes(
        self.num_layers,
        self.num_value_heads,
        self.key_head_dim,
        self.value_head_dim,
        bits=layout["bits"],
        group=layout["group"],
        scale_dtype_bytes=torch.tensor([], dtype=self.packed_scale_dtype).element_size(),
        transform=self.recurrent_transform,
      )
      return rep["payload_bytes"] + self.conv_elems * conv_itemsize
    return (
      self.recurrent_elems * self.recurrent_store_itemsize
      + self.recurrent_scale_elems * torch.tensor([], dtype=self.recurrent_dtype).element_size()
      + self.conv_elems * conv_itemsize
    )


@dataclass
class _PendingStateSpill:
  """Own the source and Writing destination until actual completion or drain."""

  identity: tuple[int, int]
  device_pool: object
  device_slot: int
  ticket: object | None = None
  failed: bool = False
  transfer_done: bool = False
  directory_done: bool = False
  source_released: bool = False


def state_slot_tensors(spec, device_pool: "StatePool", slot: int):
  """Fixed spill/restore order: per layer, recurrent, scale, conv."""
  for layer in range(spec.num_layers):
    yield device_pool.recurrent(slot, layer)
    yield device_pool.recurrent_scale(slot, layer)
    yield device_pool.conv(slot, layer)


def state_slot_copies(
  source: torch.Tensor, device_pool: "StatePool", slot: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
  """``[(source_byte_slice, device_flat_uint8)]`` for one slot's layer views.

  The host side of a checkpoint is one flat byte range; the device side is one
  tensor per (layer, plane). Layer order is what makes both directions agree,
  and it is the same order a spill writes, so a restore is its exact inverse.
  """
  copies = []
  offset = 0
  for tensor in state_slot_tensors(device_pool.spec, device_pool, slot):
    if tensor is None:
      continue
    flat = tensor.detach().reshape(-1).view(torch.uint8)
    nbytes = flat.numel()
    copies.append((source[offset : offset + nbytes], flat))
    offset += nbytes
  return copies


def state_slot_spill_copies(
  target: torch.Tensor, device_pool: "StatePool", slot: int
) -> list[tuple[torch.Tensor, torch.Tensor]]:
  """``[(device_flat_uint8, host_byte_slice)]`` for a D2H checkpoint spill.

  Keep the direction in the tuple contract.  Reusing the restore tuple order at
  the production spill call site once turned D2H into H2D while all byte counts
  and completion events still looked valid.
  """
  return [
    (device_source, host_target)
    for host_target, device_source in state_slot_copies(target, device_pool, slot)
  ]


class StateHostPool:
  """Legacy reference adapter for state snapshots; production hybrid tiers refuse it.

  Mutable compression and asynchronous radix publication are unsupported. This
  adapter retains failed copy ownership until explicit shutdown drain; native
  immutable hybrid state copies still require a separate migration.


  两种权威的分工（方案 P1）：

  * **字节**在 `HostExtentArena`：一条 pinned 缓冲 + 字节粒度首次适配（释放合并），
    状态快照与 KV 页 envelope 因此可以共用同一条缓冲、同一个容量账本；
  * **身份与生命周期**在 `tier` 目录（Rust `TierDir`，缺扩展时拒绝启动）：两阶段写
    （`admit → commit`）、generation 防别名、pin 防淘汰。

  radix 侧仍然只拿一个不透明的槽号；槽号 → (extent, object) 的映射留在本类。
  与旧实现（一组等长 pinned 缓冲 + `_in_use` 数组）相比，对外行为保持一致：
  未被引用的槽可以被下一个快照覆盖，`free_slots` 把「未发出」与「无引用」都算作可用。
  """

  def __init__(
    self,
    spec: HybridStateSpec,
    num_slots: int,
    *,
    directory=None,
    arena: "HostExtentArena | None" = None,
    flash: "FlashExtentStore | None" = None,
    transfers=None,
  ):
    if num_slots <= 0:
      raise ValueError("StateHostPool needs at least one slot")
    self.spec = spec
    self.num_slots = int(num_slots)
    self.slot_bytes = spec.bytes_per_snapshot()
    self._alloc_bytes = align_up(self.slot_bytes, 8)
    capacity = self._alloc_bytes * self.num_slots
    self._arena = arena if arena is not None else HostExtentArena(capacity, label="state-l2")
    if directory is not None:
      self._dir = directory
    else:
      self._dir = tier.create(
        capacity,
        _flash_capacity_bytes(flash),
        host_bandwidth=host_tier_bandwidth(),
        flash_bandwidth=flash_tier_bandwidth(),
      )
    #: 可选 L3（flash/文件）：主机层满且对象值得留时落盘，而不是丢掉。
    self.flash = flash
    self._flash_refs: dict[int, "ExtentRef"] = {}
    #: flash 句柄 → 目录对象（L3 也要进目录，五动作才对它生效）
    self._flash_objects: dict[int, tuple[int, int]] = {}
    #: 被节点引用（pin）的 L3 句柄：淘汰与剪枝都动不了它们
    self._flash_pins: set[int] = set()
    self._next_flash_handle = 1
    self.flash_spills = 0
    self.flash_restores = 0
    self.flash_bytes = 0
    self.flash_full = 0
    self.flash_evicted = 0
    self.pruned_by_plan = 0
    #: TierQoS：传输预算（MB/s；0 = 不限速）。前台与搬运抢同一条总线时，先让搬运让路。
    qos_mbps = float(os.environ.get("MINIINFER_TIER_QOS_MBPS", "0") or 0)
    self.qos = TokenBucket(qos_mbps * 1e6) if qos_mbps > 0 else None
    self.qos_throttled = 0
    #: TTL：按「换出轮次」计龄淘汰 L2/L3 对象（0 = 不淘汰）。
    self.ttl_spills = int(os.environ.get("MINIINFER_TIER_TTL_SPILLS", "0") or 0)
    self._epoch = 0
    self._stamp: dict[int, int] = {}
    self._flash_stamp: dict[int, int] = {}
    self.ttl_expired = 0
    #: 逐对象压缩的布局（slot → "fp" | "int8"）与计数
    self._layouts: dict[int, str] = {}
    self.compressed = 0
    #: 槽号 → arena extent / 目录对象 (object_id, generation)
    self._extents: dict[int, object] = {}
    self._objects: dict[int, tuple[int, int]] = {}
    self._refcount: dict[int, int] = {}
    self._lru: list[int] = []
    self._free: list[int] = []
    self._next_slot = 0
    self._next_key = 1
    #: 统计：spill（D2H）与 restore（H2D）次数
    self.spills = 0
    self.restores = 0
    #: 异步传输（SGLang 式两条专属流）：None/未启用时一切走同步拷贝（默认路径不变）。
    self.transfers = transfers
    if transfers is not None and getattr(transfers, "lease_authority", None) is not None:
      self._arena.install_lease_authority(transfers.lease_authority)
    #: 主机槽 → completion journal：直到目录终结和源引用归还均成功
    self._pending_commit: dict[int, _PendingStateSpill] = {}
    self.deferred_commits = 0
    self.commit_waits = 0
    self.stalled_frees = 0
    #: 可观测性：尝试 spill 的次数与「主机层没有槽」导致的失败次数
    self.spill_attempts = 0
    self.spill_no_slot = 0
    #: 复用（覆盖无引用槽）与新建 extent 的次数
    self.slot_reuses = 0
    self.slot_grows = 0

  def _per_layer_bytes(self) -> int:
    """一份快照的字节数（整份，名字里的 "per layer" 是历史遗留）。"""
    return self.slot_bytes

  def bytes_per_slot(self) -> int:
    return self.slot_bytes

  # ------------------------------------------------------------ slot bookkeeping
  def _touch(self, slot: int) -> None:
    if slot in self._lru:
      self._lru.remove(slot)
    self._lru.insert(0, slot)

  def _recycle(self, slot: int) -> None:
    """把槽从目录里摘掉（保留 extent 字节，槽可被下一个快照复用）。"""
    if slot in self._pending_commit:
      raise RuntimeError("state spill is pending; retain storage")
    entry = self._objects.get(slot)
    if entry is not None:
      object_id, generation = entry
      if self._dir.object(object_id) is not None:
        self._dir.remove(object_id, generation)
      del self._objects[slot]

  def _ensure_full_extent(self, slot: int) -> bool:
    """保证这个槽的 extent 装得下一整份快照。

    压缩过的槽只有 ``int8`` 布局那么大；它被**复用**（写一份新的 fp 快照）之前必须换回整份
    缓冲，否则 fp 数据会写进小缓冲 —— 实测就是这样崩的（262144 vs 1048576 字节）。
    换不出来就如实返回 False，让调用方换下一个候选。
    """
    extent = self._extents.get(slot)
    if extent is None:
      return False
    if not self._arena.reusable(extent):
      return False
    if extent.nbytes >= self._alloc_bytes:
      return True
    self._arena.release(extent)
    self._extents.pop(slot, None)
    self._layouts.pop(slot, None)
    full = self._arena.allocate(self._alloc_bytes)
    if full is None:
      return False
    self._extents[slot] = full
    return True

  def allocate(self) -> int | None:
    """Reserve a slot: reuse the least recently used unreferenced one, else grow."""
    for slot in reversed(self._lru):
      if self._refcount.get(slot, 0) == 0 and slot in self._objects:
        if not self._arena.reusable(self._extents[slot]):
          continue
        if slot in self._pending_commit:
          continue  # D2H 还在飞：复用会把它落地的字节写进别的对象（同一条流也救不回）
        if not self._ensure_full_extent(slot):
          continue  # 腾不出整份缓冲：试下一个候选（别把 fp 数据写进压缩后的小缓冲）
        self._recycle(slot)
        self._touch(slot)
        self.slot_reuses += 1
        return slot
    if self._free:
      extent = self._arena.allocate(self._alloc_bytes)
      if extent is None:
        return None
      slot = self._free.pop(0)
      self._extents[slot] = extent
      self._refcount[slot] = 0
      self._layouts.pop(slot, None)  # 新缓冲是整份 fp：清掉旧布局标记
      self._touch(slot)
      self.slot_grows += 1
      return slot
    extent = self._arena.allocate(self._alloc_bytes)
    if extent is None:
      return None
    slot = self._next_slot
    self._next_slot += 1
    self._extents[slot] = extent
    self._refcount[slot] = 0
    self._touch(slot)
    self.slot_grows += 1
    return slot

  def acquire(self, slot: int) -> int:
    if slot not in self._objects:
      raise ValueError(f"StateHostPool slot {slot} has no snapshot")
    self._dir.pin(*self._objects[slot])
    self._refcount[slot] = self._refcount.get(slot, 0) + 1
    self._touch(slot)
    return slot

  def release(self, slot: int) -> None:
    if self._refcount.get(slot, 0) <= 0:
      raise ValueError(f"StateHostPool slot {slot} released more often than acquired")
    object_id, _generation = self._objects[slot]
    self._dir.unpin(object_id)
    self._refcount[slot] -= 1

  @property
  def free_slots(self) -> int:
    """可立即被新快照使用的槽：从未发出的，加上当前无引用的。"""
    unreferenced = sum(
      1
      for slot in self._objects
      if self._refcount.get(slot, 0) == 0
      and slot not in self._pending_commit
      and self._arena.reusable(self._extents[slot])
    )
    return len(self._free) + unreferenced

  def live_slots(self) -> set[int]:
    return {slot for slot, rc in self._refcount.items() if rc > 0}

  # ------------------------------------------------------------ 字节搬运工具
  def _iter_layer_tensors(self, device_pool: "StatePool", device_slot: int):
    """按 spill/restore 的固定顺序产出 (tensor|None)：每层 recurrent, scale, conv。"""
    return state_slot_tensors(self.spec, device_pool, device_slot)

  def _copy_from_device_slot(
    self, device_pool: "StatePool", device_slot: int, dst: torch.Tensor
  ) -> int:
    offset = 0
    for tensor in self._iter_layer_tensors(device_pool, device_slot):
      if tensor is None:
        continue
      flat = tensor.detach().reshape(-1).view(torch.uint8)
      nbytes = flat.numel()
      dst[offset : offset + nbytes].copy_(flat)
      offset += nbytes
    if offset > self.slot_bytes:
      raise RuntimeError(f"快照写了 {offset} 字节，超过槽容量 {self.slot_bytes}")
    return offset

  # ------------------------------------------------- 异步传输（对齐 SGLang L2Transfer）
  def _transfers_active(self) -> bool:
    # A synchronous transfer must still pass the Rust physical lease gate.
    return self.transfers is not None and (
      bool(getattr(self.transfers, "enabled", False))
      or getattr(self.transfers, "lease_authority", None) is not None
    )

  def _spill_slices(
    self, device_pool: "StatePool", device_slot: int, dst: torch.Tensor
  ) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """D2H 拷贝清单 ``[(device_flat, host_slice)]``——与 ``_copy_from_device_slot`` 同布局。"""
    copies = []
    offset = 0
    for tensor in self._iter_layer_tensors(device_pool, device_slot):
      if tensor is None:
        continue
      flat = tensor.detach().reshape(-1).view(torch.uint8)
      nbytes = flat.numel()
      copies.append((flat, dst[offset : offset + nbytes]))
      offset += nbytes
    if offset > self.slot_bytes:
      raise RuntimeError(f"快照写了 {offset} 字节，超过槽容量 {self.slot_bytes}")
    return copies

  def _restore_slices(
    self, src: torch.Tensor, device_pool: "StatePool", device_slot: int
  ) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """H2D 拷贝清单 ``[(host_slice, device_flat)]``。"""
    return state_slot_copies(src, device_pool, device_slot)

  def pending_commits(self) -> int:
    """Still-owned spill journals, including publication or release retries."""
    return len(self._pending_commit)

  def _finish_spill(self, host_slot: int, *, abort: bool = False) -> None:
    entry = self._pending_commit[host_slot]
    if self._objects.get(host_slot) != entry.identity:
      raise RuntimeError("pending state spill identity changed; retain ownership")
    if not entry.directory_done:
      if abort:
        self._dir.abort(*entry.identity)
      else:
        self._dir.commit(*entry.identity)
      entry.directory_done = True
    # StatePool.release validates before mutating. On failure retain this phase
    # so retry cannot commit/abort the directory twice.
    if not entry.source_released:
      entry.device_pool.release(entry.device_slot)
      entry.source_released = True
    if abort:
      # The failed snapshot cannot become a reusable cached object. Release its
      # extent only after real drain; keep the journal if release itself fails.
      self._arena.release(self._extents[host_slot])
      del self._extents[host_slot]
      del self._objects[host_slot]
      self._refcount.pop(host_slot, None)
      self._layouts.pop(host_slot, None)
      if host_slot in self._lru:
        self._lru.remove(host_slot)
      self._free.append(host_slot)
    del self._pending_commit[host_slot]

  def _complete_commit(self, host_slot: int) -> None:
    entry = self._pending_commit[host_slot]
    if entry.failed or entry.ticket is None:
      raise RuntimeError("state spill submission failed; drain_spills before reuse")
    if not entry.transfer_done:
      self.transfers.wait(entry.ticket)
      entry.transfer_done = True
    self._finish_spill(host_slot)

  def drain_spills(self) -> None:
    """Shutdown recovery: drain real DMA before aborting failed destinations.

    This may block. It is never called from admission, pin or decode polling.
    A failed drain leaves every source reference and Writing destination owned.
    """
    if not self._pending_commit:
      return
    self.transfers.sync()
    for slot, entry in list(self._pending_commit.items()):
      if entry.failed or entry.ticket is None:
        self._finish_spill(slot, abort=True)
      else:
        self._complete_commit(slot)

  def _ensure_ready(self, host_slot: int) -> None:
    if host_slot in self._pending_commit:
      self.commit_waits += 1
      self._complete_commit(host_slot)

  def poll_commits(self) -> int:
    """Publish completed spills; a submission failure remains fail-stop."""
    landed = []
    for slot, entry in self._pending_commit.items():
      if entry.failed or entry.ticket is None:
        raise RuntimeError("state spill submission failed; drain_spills before reuse")
      ticket = entry.ticket
      if (
        entry.transfer_done
        or ticket.done
        or (ticket.finish_event is not None and bool(ticket.finish_event.query()))
      ):
        landed.append(slot)
    for slot in landed:
      self._complete_commit(slot)
    return len(landed)

  def transfer_stats(self) -> dict:
    """给 `[diag]` 那一行用的账本（默认路径全 0）。"""
    return {
      "async": bool(getattr(self.transfers, "enabled", False)),
      "pending": self.pending_commits(),
      "deferred": self.deferred_commits,
      "waits": self.commit_waits,
    }

  def _copy_to_device_slot(
    self, src: torch.Tensor, device_pool: "StatePool", device_slot: int
  ) -> None:
    if self.transfers is not None and getattr(self.transfers, "lease_authority", None) is not None:
      ticket = self.transfers.submit_h2d(
        self._restore_slices(src, device_pool, device_slot),
        fence=self.transfers.fence(),
        tag="state-restore",
      )
      self.transfers.wait(ticket)  # this API promises ready state on return
      return
    offset = 0
    for tensor in self._iter_layer_tensors(device_pool, device_slot):
      if tensor is None:
        continue
      flat = tensor.detach().reshape(-1).view(torch.uint8)
      nbytes = flat.numel()
      flat.copy_(src[offset : offset + nbytes])
      offset += nbytes

  def _copy_into_targets(
    self,
    src: torch.Tensor,
    recurrent: list[torch.Tensor],
    conv: list[torch.Tensor],
    *,
    validate: bool = True,
  ) -> None:
    """把整份字节拷进任意目标张量（运行缓冲）。``validate`` 校验 dtype 字节数。"""
    if len(recurrent) != self.spec.num_layers or len(conv) != self.spec.num_layers:
      raise ValueError(
        f"expected {self.spec.num_layers} layer states, got {len(recurrent)}/{len(conv)}"
      )
    rec_bytes = (
      self.spec.num_value_heads
      * self.spec.key_head_dim
      * self.spec.value_head_dim
      * torch.tensor([], dtype=self.spec.recurrent_dtype).element_size()
    )
    conv_bytes = (
      self.spec.conv_dim
      * self.spec.conv_kernel
      * torch.tensor([], dtype=self.spec.conv_dtype).element_size()
    )
    offset = 0
    copies = []
    for layer in range(self.spec.num_layers):
      for tensor, expected in ((recurrent[layer], rec_bytes), (conv[layer], conv_bytes)):
        if tensor is None:
          continue
        if not tensor.is_contiguous():
          raise ValueError("目标张量必须连续（否则会拷进临时副本）")
        flat = tensor.reshape(-1).view(torch.uint8)
        nbytes = flat.numel()
        if validate and nbytes != expected:
          raise ValueError(
            f"目标字节数 {nbytes} != spec {expected}（dtype 用错会越界读写，必须显式报错）"
          )
        copies.append((src[offset : offset + nbytes], flat))
        offset += nbytes
    if self.transfers is not None and getattr(self.transfers, "lease_authority", None) is not None:
      ticket = self.transfers.submit_h2d(
        copies, fence=self.transfers.fence(), tag="state-restore-into"
      )
      self.transfers.wait(ticket)
    else:
      for source, target in copies:
        target.copy_(source)

  def _quant_code(self) -> int:
    return _QUANT_INT8 if self.spec.recurrent_store == "int8" else _QUANT_FP32

  # ------------------------------------------------------------ 搬运（设备↔主机）
  def _flash_is_host_backend(self) -> bool:
    """目录里没有独立的 flash 后端时（flash_bytes=0），只能记在 host 账上。"""
    try:
      self._dir.free_bytes(tier.FLASH)
      return False
    except Exception:  # noqa: BLE001 - 没有 flash 后端
      return True

  # ------------------------------------------------------------ 逐对象压缩（P4）
  def slot_layout(self, slot: int) -> str:
    """这个槽里的状态是 ``fp`` 还是 ``int8``（逐对象 Compress 的结果）。"""
    return self._layouts.get(slot, "fp")

  def compress_slot(self, slot: int) -> bool:
    """Legacy mutable compression was removed before touching any bytes.

    Compression needs a private native transform destination and actual ACK;
    StateHostPool has not migrated to that immutable-copy contract.
    """
    raise NotImplementedError(
      "StateHostPool in-place compression removed; use native immutable host transform"
    )

  def _dequant_slot_into(
    self, host_slot: int, recurrent: list[torch.Tensor], conv: list[torch.Tensor]
  ) -> None:
    """把 int8 布局的 L2 槽逐层解量化进 fp 目标（运行缓冲 / 设备槽）。"""
    src = self._arena.view(self._extents[host_slot])
    rec_elems = self.spec.num_value_heads * self.spec.key_head_dim * self.spec.value_head_dim
    scale_elems = self.spec.num_value_heads * self.spec.key_head_dim
    conv_bytes = (
      self.spec.conv_dim
      * self.spec.conv_kernel
      * torch.tensor([], dtype=self.spec.conv_dtype).element_size()
    )
    offset = 0
    for layer in range(self.spec.num_layers):
      quantized = torch.frombuffer(
        bytearray(src[offset : offset + rec_elems].numpy().tobytes()), dtype=torch.int8
      ).reshape(self.spec.num_value_heads, self.spec.key_head_dim, self.spec.value_head_dim)
      offset += rec_elems
      scale = torch.frombuffer(
        bytearray(src[offset : offset + scale_elems * 4].numpy().tobytes()), dtype=torch.float32
      ).reshape(self.spec.num_value_heads, self.spec.key_head_dim, 1)
      offset += scale_elems * 4
      if recurrent[layer] is not None:
        recurrent[layer].copy_(
          StatePool.dequantize_recurrent(quantized, scale, self.spec.recurrent_dtype)
        )
      if conv[layer] is not None:
        target = conv[layer].reshape(-1).view(torch.uint8)
        target.copy_(src[offset : offset + conv_bytes])
      offset += conv_bytes

  def spill(
    self,
    device_pool: "StatePool",
    device_slot: int,
    key: int | None = None,
    tokens: int = 0,
  ) -> int | None:
    """把设备槽整份拷到主机（D2H），返回主机槽号；没有空位返回 None。

    ``tokens`` 是这份快照覆盖的 token 数（= 边界的长度）：目录用它做「拉回来 vs 重算」判据。
    """
    self.spill_attempts += 1
    if key is None:
      while self._dir.id_for_key(self._dir_key(self._next_key, tier.HOST)) is not None:
        self._next_key += 1
    elif self._dir.id_for_key(self._dir_key(int(key), tier.HOST)) is not None:
      return None  # Never replace a Writing/Serving copy or enqueue duplicate DMA.
    if self.qos is not None and not self.qos.take(self.slot_bytes):
      self.qos_throttled += 1  # 前台预算不够：这次先不搬（下次压力时再来）
      return None
    host_slot = self.allocate()
    if host_slot is None:
      self.spill_no_slot += 1
      return None
    dst = self._arena.view(self._extents[host_slot])
    if dst.numel() < self.slot_bytes:
      # 兜底：正常路径下 allocate() 已经换回整份缓冲；这里把「写进小缓冲」变成清晰报错。
      raise RuntimeError(
        f"槽 {host_slot} 的缓冲只有 {dst.numel()} 字节，装不下 {self.slot_bytes} 字节的快照"
      )
    self._copy_or_submit_spill(device_pool, device_slot, dst, host_slot, key, tokens)
    self._epoch += 1
    self._stamp[host_slot] = self._epoch
    self.spills += 1
    return host_slot

  def _copy_or_submit_spill(
    self,
    device_pool: "StatePool",
    device_slot: int,
    dst: torch.Tensor,
    host_slot: int,
    key: int | None,
    tokens: int,
  ) -> None:
    """同一条 spill 的两种搬法：默认同步拷贝；开异步时提交 D2H 并把 commit 延后。

    两阶段写（``admit → commit``）在这里是安全绳：没 commit 的对象不可命中
    （Rust 侧 ``batch_exists`` 明确跳过 ``Writing``），所以"登记了但字节还没到"的窗口
    不会让任何人读到半份快照。
    """
    object_key = self._next_key if key is None else int(key)
    if key is None:
      self._next_key += 1
    if not self._transfers_active():
      self._copy_from_device_slot(device_pool, device_slot, dst)
      self._objects[host_slot] = self._admit_state_object(
        object_key, int(tokens), self.slot_bytes, tier.HOST
      )
      return
    self._objects[host_slot] = self._admit_state_object(
      object_key, int(tokens), self.slot_bytes, tier.HOST, commit=False
    )
    # 设备槽要一直持到拷贝落地：调用方 spill 之后立刻 release，池子随即可以把它分配给
    # 下一个快照——那时 D2H 若还在飞，主机上落下的就是两个快照的混合字节（静默脏读）。
    device_pool.acquire(device_slot)
    entry = _PendingStateSpill(self._objects[host_slot], device_pool, device_slot)
    self._pending_commit[host_slot] = entry
    try:
      entry.ticket = self.transfers.submit_d2h(
        self._spill_slices(device_pool, device_slot, dst),
        fence=self.transfers.fence(),
        tag="state-spill",
      )
    except BaseException:
      # TransferEngine may already own a partially enqueued ticket. Neither
      # record_stream nor a submission exception permits subregion reuse.
      entry.failed = True
      raise
    if entry.ticket.done:
      self._complete_commit(host_slot)
    else:
      self.deferred_commits += 1

  def restore(self, device_pool: "StatePool", host_slot: int, device_slot: int) -> None:
    """把主机槽整份拷回设备槽（H2D）；int8 布局先逐层解量化。"""
    self._ensure_ready(host_slot)
    if self.slot_layout(host_slot) == "int8":
      recurrent = [
        device_pool.recurrent(device_slot, layer) for layer in range(self.spec.num_layers)
      ]
      conv = [device_pool.conv(device_slot, layer) for layer in range(self.spec.num_layers)]
      self._restore_dequant_leased(host_slot, recurrent, conv)
      self.restores += 1
      return
    self._copy_to_device_slot(self._arena.view(self._extents[host_slot]), device_pool, device_slot)
    self.restores += 1

  def restore_into(
    self, host_slot: int, recurrent: list[torch.Tensor], conv: list[torch.Tensor]
  ) -> None:
    """把主机槽整份拷进目标张量，不需要临时设备槽。

    leased 压缩恢复只接受显式声明且遵循原生 writer/fence 协议的 managed
    checkpoint 目标；注册 byte domain 不是 producer 完成证据，不能自动提升任意
    外部 allocation。Rust active/pad execution-only 目标仍拒绝原始 DMA。

    只在 ``recurrent_store == "none"`` 时可用：int8 存储要先解量化，走 ``restore()``
    的临时槽路径（那里有 scale 视图）。目标张量必须逐层同形且**行内连续**（``zeros`` 建的
    运行缓冲满足）；非连续会直接报错而不是悄悄拷进副本。
    """
    if self.spec.recurrent_store != "none":
      raise ValueError("restore_into 只支持非量化存储；int8 请走 restore()")
    self._ensure_ready(host_slot)
    if self.slot_layout(host_slot) == "int8":
      # 逐对象压缩过的槽：先解量化回 fp，再进运行缓冲（目标本身是 fp）
      self._restore_dequant_leased(host_slot, recurrent, conv)
      self.restores += 1
      return
    self._copy_into_targets(self._arena.view(self._extents[host_slot]), recurrent, conv)
    self.restores += 1

  def _restore_dequant_leased(self, host_slot, recurrent, conv):
    if self.transfers is None or getattr(self.transfers, "lease_authority", None) is None:
      self._dequant_slot_into(host_slot, recurrent, conv)
      return
    source = self._arena.view(self._extents[host_slot])
    targets = [tensor for tensor in recurrent + conv if tensor is not None]
    self.transfers.run_leased(
      "h2d",
      [(source, target) for target in targets],
      lambda: self._dequant_slot_into(host_slot, recurrent, conv),
    )

  # ------------------------------------------------------------------ L3（flash）
  def flash_available(self) -> bool:
    return self.flash is not None

  def spill_to_flash(
    self, device_pool: "StatePool", device_slot: int, key: int | None = None, tokens: int = 0
  ) -> int | None:
    """把设备槽整份写成一条 L3 记录，返回 flash 句柄；没开 L3 返回 None。

    记录是自描述的（magic/version/kind/quant/key/字节数/crc），所以目录可以在重启后
    ``scan_rebuild`` 重建（见 `tier_io.FlashExtentStore`）。
    """
    if self.flash is None:
      return None
    if self.qos is not None and not self.qos.take(self.slot_bytes):
      self.qos_throttled += 1
      return None
    staging = torch.empty(self.slot_bytes, dtype=torch.uint8)
    written = self._copy_from_device_slot(device_pool, device_slot, staging)
    object_key = self._next_key if key is None else int(key)
    if key is None:
      self._next_key += 1
    # 先登记（容量不够时按淘汰序腾），再 append —— 反过来会往 append-only 文件里留下孤儿记录。
    entry = self._admit_flash_object(object_key, int(tokens), self.slot_bytes)
    if entry is None:
      return None
    meta = TierRecord(
      key=object_key & 0xFFFFFFFFFFFFFFFF,
      kind=KIND_STATE_SNAP,
      quant=self._quant_code(),
      page_size=0,
      model_tag=0,
      token_first=0,
      token_len=0,
      nbytes=self.slot_bytes,
      page_hashes=(),
    )
    ref = self.flash.append(meta, staging.numpy().tobytes())
    handle = self._next_flash_handle
    self._next_flash_handle += 1
    self._flash_refs[handle] = ref
    self._flash_objects[handle] = entry
    self._epoch += 1
    self._flash_stamp[handle] = self._epoch
    self.flash_spills += 1
    self.flash_bytes += written
    return handle

  def _admit_flash_object(
    self, object_key: int, tokens: int, nbytes: int
  ) -> tuple[int, int] | None:
    """登记一个 L3 对象；容量满时按目录的淘汰序腾地方，仍装不下就**如实返回 None**。

    L3 的字节预算是策略数字（`MINIINFER_TIER_FLASH_CAPACITY_MB`）：跑满时**必须**能淘汰
    旧对象或如实拒绝，绝不能把 ``ValueError: tier full`` 抛进前向 —— 实测就是这样把
    32 会话 × 6 轮的 L3 一侧整轮打崩的（`[diag] flash_spills 217`，每份 19.76 MB）。
    被节点引用的对象（`acquire_flash` 过的）不会出现在 ``evict_candidates`` 里 ✓。
    """
    if self._dir.id_for_key(self._dir_key(object_key, tier.FLASH)) is not None:
      return None
    try:
      return self._admit_state_object(object_key, int(tokens), nbytes, tier.FLASH)
    except ValueError as error:
      if "tier full" not in str(error):
        raise
    freed = 0
    for object_id in self._dir.evict_candidates(tier.FLASH, int(nbytes)):
      handle = self._flash_handle_for(object_id)
      entry = self._flash_objects.get(handle) if handle is not None else None
      if entry is None:
        continue
      obj = self._dir.object(entry[0])
      freed += int(obj[5]) if obj is not None else 0
      self.release_flash(handle)
    if freed < int(nbytes):
      self.flash_full += 1
      return None
    self.flash_evicted += 1
    try:
      return self._admit_state_object(object_key, int(tokens), nbytes, tier.FLASH)
    except ValueError as error:
      if "tier full" not in str(error):
        raise
      self.flash_full += 1
      return None

  def _flash_handle_for(self, object_id: int) -> int | None:
    """目录对象 → flash 句柄（反查 `_flash_objects`；表很小，线性扫够用）。"""
    for handle, entry in self._flash_objects.items():
      if entry[0] == int(object_id):
        return handle
    return None

  def acquire_flash(self, handle: int) -> int:
    """节点要引用这个 L3 对象：pin 住它，淘汰/剪枝就动不了（否则句柄会悬空）。"""
    entry = self._flash_objects.get(int(handle))
    if entry is None:
      raise ValueError(f"unknown flash handle {handle}")
    self._dir.pin(*entry)
    self._flash_pins.add(int(handle))
    return int(handle)

  def has_flash(self, handle: int) -> bool:
    """这个 L3 句柄还活着吗（命中路径用它决定"读 L3"还是"重算"）。"""
    return int(handle) in self._flash_objects

  def flash_pinned(self, handle: int) -> bool:
    return int(handle) in self._flash_pins

  def _dir_key(self, object_key: int, backend: str | None) -> int:
    """目录里的键：**L3（文件后端）与 L2 各占一个**。

    同一段前缀的 L2 快照与 L3 记录内容相同，但两份字节各有各的生命周期：共用一个键会让
    「回收 L2 槽」顺手去删 L3 的目录条目（或反之），实测就是这样炸的——
    ``ValueError: object 1 is pinned``（L2 槽回收时撞上被节点 pin 住的 L3 对象）。
    记录（``TierRecord.key``）仍写内容键：flash 自己的索引按内容去重，与目录对象无关。
    """
    if backend == tier.FLASH and self.flash is not None and not self._flash_is_host_backend():
      return int(object_key) ^ _FLASH_KEY_SALT
    return int(object_key)

  def _admit_state_object(
    self, object_key: int, tokens: int, nbytes: int, backend: str | None, commit: bool = True
  ) -> tuple[int, int]:
    """Admit a fresh identity; duplicates never mutate an existing copy."""
    object_id, _backend, _offset = self._dir.admit(
      self._dir_key(object_key, backend),
      tier.KIND_STATE,
      int(tokens),
      nbytes,
      self._quant_code(),
      has_scale=(self._quant_code() == tier.QUANT_INT8),
      backend=None if (backend == tier.FLASH and self._flash_is_host_backend()) else backend,
    )
    if commit:
      self._dir.commit(object_id, 0)
    return (object_id, 0)

  def restore_from_flash(
    self,
    flash_handle: int,
    *,
    device_pool: "StatePool | None" = None,
    device_slot: int | None = None,
    recurrent: list[torch.Tensor] | None = None,
    conv: list[torch.Tensor] | None = None,
  ) -> None:
    """从 L3 读回一份快照：目标要么是设备槽，要么是运行缓冲（二选一）。"""
    if self.flash is None:
      raise RuntimeError("没有启用 L3（MINIINFER_TIER_FLASH），无法从 flash 恢复")
    ref = self._flash_refs.get(flash_handle)
    if ref is None:
      raise ValueError(f"unknown flash handle {flash_handle}")
    _meta, payload = self.flash.read(ref)
    src = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    if device_pool is not None and device_slot is not None:
      self._copy_to_device_slot(src, device_pool, device_slot)
    elif recurrent is not None and conv is not None:
      self._copy_into_targets(src, recurrent, conv)
    else:
      raise ValueError("restore_from_flash 需要 (device_pool, device_slot) 或 (recurrent, conv)")
    self.flash_restores += 1

  def release_flash(self, flash_handle: int) -> None:
    """摘掉 flash 句柄（文件是 append-only，字节留给后续复用/GC）。"""
    handle = int(flash_handle)
    entry = self._flash_objects.get(handle)
    if entry is not None and handle in self._flash_pins:
      # 先解 pin 再摘：pin 保护的是"不被淘汰"，摘自己时必须先放开
      if self._dir.object(entry[0]) is not None:
        self._dir.unpin(entry[0])
      self._flash_pins.discard(handle)
    self._flash_refs.pop(handle, None)
    entry = self._flash_objects.pop(handle, None)
    if entry is not None and self._dir.object(entry[0]) is not None:
      try:
        self._dir.remove(*entry)
      except ValueError:
        pass  # 还被别的引用钉着：字节已归句柄表，目录条目留给后续回收

  # ------------------------------------------------------------ 五动作（策略）
  def plan_for_slot(
    self, slot: int, *, prefill_tps: float, margin: float, compress_watermark: float
  ) -> str | None:
    """目录给这个 L2 对象的裁决（retain/compress/recompute/discard）。"""
    entry = self._objects.get(slot)
    if entry is None:
      return None
    return str(self._dir.plan(entry[0], prefill_tps, margin, compress_watermark))

  def plan_for_flash(
    self, handle: int, *, prefill_tps: float, margin: float, compress_watermark: float
  ) -> str | None:
    entry = self._flash_objects.get(handle)
    if entry is None:
      return None
    return str(self._dir.plan(entry[0], prefill_tps, margin, compress_watermark))

  def expire_stale(self) -> int:
    """按「换出轮次」计龄淘汰 L2/L3 对象（TTL；``MINIINFER_TIER_TTL_SPILLS=0`` 关闭）。

    用轮次而不是墙钟：端侧的换出频率就是负载节奏，而挂钟会让「很久没有新换出」的安静期
    把刚写的对象也判老。

    **作用主要在 L3**：L2 的槽会被 ``allocate()`` 优先复用（最久未引用的先被覆盖），
    所以 L2 上很难出现「没人引用却很老」的对象；而 L3 是 append-only 文件、只会累积。
    """
    if self.ttl_spills <= 0:
      return 0
    removed = 0
    for slot in list(self._objects):
      if slot in self._pending_commit:
        continue
      if self._refcount.get(slot, 0) > 0:
        continue
      if not self._arena.reusable(self._extents[slot]):
        continue
      if self._epoch - self._stamp.get(slot, self._epoch) > self.ttl_spills:
        self._recycle(slot)
        removed += 1
    for handle in list(self._flash_objects):
      if self._epoch - self._flash_stamp.get(handle, self._epoch) > self.ttl_spills:
        self.release_flash(handle)
        removed += 1
    self.ttl_expired += removed
    return removed

  def prune_by_plan(
    self, *, prefill_tps: float, margin: float, compress_watermark: float
  ) -> list[int]:
    """把目录判为 ``recompute``/``discard`` 的 **L2/L3** 对象直接摘掉，返回释放的槽。

    这是减压的第一步：**按定义无损**（重算比留着更便宜），而且不需要动设备槽。
    """
    freed: list[int] = []
    self.expire_stale()  # TTL（按换出轮次计龄）：比按 plan 剪枝更早、更便宜的一步
    for slot, entry in list(self._objects.items()):
      if slot in self._pending_commit or self._refcount.get(slot, 0) > 0:
        continue
      if not self._arena.reusable(self._extents[slot]):
        continue
      verdict = self.plan_for_slot(
        slot, prefill_tps=prefill_tps, margin=margin, compress_watermark=compress_watermark
      )
      if verdict == "compress":
        continue  # Native immutable state transforms are not wired here.
      if verdict in ("recompute", "discard"):
        self._recycle(slot)
        self.pruned_by_plan += 1
        freed.append(slot)
    for handle, entry in list(self._flash_objects.items()):
      if handle in self._flash_pins:
        continue  # 被节点引用：剪枝/淘汰都动不了（句柄会悬空）
      verdict = self.plan_for_flash(
        handle,
        prefill_tps=prefill_tps,
        margin=margin,
        compress_watermark=compress_watermark,
      )
      if verdict in ("recompute", "discard"):
        self.release_flash(handle)
        self.pruned_by_plan += 1
    return freed

  def write_filter(self, working_set_bytes: int, capacity_bytes: int, hit_count: int) -> bool:
    """论文 §3.2 的系统判据：tier 装不下工作集时，只写「已经被命中过」的对象。"""
    return bool(self._dir.write_filter(int(working_set_bytes), int(capacity_bytes), int(hit_count)))

  def demote_slot_to_flash(
    self, host_slot: int, key: int | None = None, tokens: int = 0
  ) -> int | None:
    """把 L2 槽整份下沉成一条 L3 记录（腾出主机槽给别的快照）。"""
    if self.flash is None or host_slot not in self._extents:
      return None
    self._ensure_ready(host_slot)  # 读字节前先等这次 D2H 落地
    src = self._arena.view(self._extents[host_slot])
    object_key = self._next_key if key is None else int(key)
    if key is None:
      self._next_key += 1
    entry = self._admit_flash_object(object_key, int(tokens), int(src.numel()))
    if entry is None:
      return None  # L3 真的装不下：调用方保留主机槽（返回 None 不丢数据）
    meta = TierRecord(
      key=object_key & 0xFFFFFFFFFFFFFFFF,
      kind=KIND_STATE_SNAP,
      quant=self._quant_code(),
      page_size=0,
      model_tag=0,
      token_first=0,
      token_len=0,
      nbytes=src.numel(),
      page_hashes=(),
    )
    ref = self.flash.append(meta, bytes(src.cpu().numpy().tobytes()))
    handle = self._next_flash_handle
    self._next_flash_handle += 1
    self._flash_refs[handle] = ref
    self._flash_objects[handle] = entry
    self.flash_spills += 1
    return handle

  def free_slot(self, slot: int) -> None:
    """把一个**无引用**的槽连同字节一起还给 arena（与「回收复用」不同：字节真的释放）。"""
    if self._refcount.get(slot, 0) > 0:
      raise ValueError(f"StateHostPool slot {slot} 仍被引用，不能释放")
    if slot in self._extents and not self._arena.reusable(self._extents[slot]):
      self.stalled_frees += 1
      return
    if slot in self._pending_commit:
      # 释放前必须等字节落地：否则 extent 还给 arena 后，那次 D2H 会写进别人的缓冲。
      self._ensure_ready(slot)
      self.stalled_frees += 1
    self._recycle(slot)
    extent = self._extents.get(slot)
    if extent is not None:
      self._arena.release(extent)
      del self._extents[slot]
    if slot in self._lru:
      self._lru.remove(slot)
    self._refcount.pop(slot, None)
    self._layouts.pop(slot, None)  # 布局标记必须跟着槽一起清（否则复用时会走错恢复路径）
    if slot not in self._free:
      self._free.append(slot)

  def flash_handles(self) -> int:
    return len(self._flash_refs)

  def bandwidth(self, tier_name: str) -> float:
    """该层的有效带宽（B/s）：问目录里存的标定值，缺了就退回 env/默认。"""
    probe = "host" if tier_name == "host" else "flash"
    try:
      return float(self._dir.bandwidth(probe))
    except Exception:  # noqa: BLE001 - 目录不认这个名字时退回标定默认
      return host_tier_bandwidth() if probe == "host" else flash_tier_bandwidth()

  # ------------------------------------------------------------------ 观测
  def directory_stats(self) -> dict:
    """目录与 arena 的账本（诊断「L2 容量/碎片/对象」用）。"""
    objects, serving, bytes_used = self._dir.stats()
    return {
      "objects": objects,
      "serving": serving,
      "bytes": bytes_used,
      "arena_free": self._arena.free_bytes(),
      "arena_largest_run": self._arena.largest_free_run(),
      "arena_fragmentation": self._arena.fragmentation(),
      "slot_reuses": self.slot_reuses,
      "slot_grows": self.slot_grows,
    }

  def object_for_slot(self, slot: int) -> tuple[int, int] | None:
    """槽当前承载的目录对象（(object_id, generation)），没有则 None。"""
    return self._objects.get(slot)

  def object_key(self, slot: int) -> int | None:
    """槽当前承载对象的**内容键**（页哈希链），没有则 None。"""
    entry = self._objects.get(slot)
    if entry is None:
      return None
    obj = self._dir.object(entry[0])
    return None if obj is None else int(obj[0])

  def __repr__(self) -> str:  # pragma: no cover - 诊断用
    return (
      f"StateHostPool(slots={self.num_slots}, free={self.free_slots}, "
      f"spills={self.spills}, restores={self.restores})"
    )


class StatePool:
  """Fixed-capacity pool of hybrid-state snapshots indexed by slot id.

  Slots are allocated on demand (LRU among unreferenced slots) and released by
  the radix tree when a node is evicted.  Buffers are per-layer lists so they can
  be handed to the model layer by layer without any view gymnastics.
  """

  def __init__(
    self,
    spec: HybridStateSpec,
    num_slots: int,
    device: str = "cuda",
    views: dict | None = None,
  ):
    if num_slots <= 0:
      raise ValueError("StatePool needs at least one slot")
    self.spec = spec
    self.num_slots = num_slots
    self.device = device
    if spec.recurrent_store not in ("none", "int8", "packed6", "packed4", "mixed46"):
      raise ValueError(
        f"未知 recurrent_store={spec.recurrent_store!r}（可选 none/int8/packed6/packed4/mixed46）"
      )
    packed_layout = spec.packed_layout()
    if packed_layout is not None and views is not None:
      # The unified pool cuts fixed byte views per slot; a packed snapshot has a
      # different geometry (uint8 stream + scale plane). Re-cutting that layout is
      # C2 work (it also has to keep the slot-address stability the pool relies on),
      # so refuse instead of handing out a wrong view.
      raise ValueError(
        "packed recurrent stores need the independent state pool: run with "
        "MINIINFER_UNIFIED_POOL=0 (unified-pool packed views are not implemented)"
      )
    self._packed_layout = packed_layout
    self._hadamard = (
      packed_codec.hadamard(spec.value_head_dim, device=device, dtype=torch.float32)
      if packed_layout is not None and spec.recurrent_transform == "hadamard"
      else None
    )
    if views is not None:
      # 统一池：状态张量是缓冲区高端区域的视图（本池不再自己分配）
      self._recurrent = list(views["recurrent"])
      if len(self._recurrent) != num_slots * spec.num_layers:
        raise ValueError("views['recurrent'] 长度与槽位/层数不匹配")
    elif packed_layout is not None:
      if packed_layout.get("mixed"):
        self._recurrent = [
          torch.zeros(
            (packed_layout["layers"][layer]["code_bytes"],), dtype=torch.uint8, device=device
          )
          for _slot in range(num_slots)
          for layer in range(spec.num_layers)
        ]
      else:
        self._recurrent = [
          torch.zeros(
            (packed_layout["rows"], packed_layout["bytes_per_row"]),
            dtype=torch.uint8,
            device=device,
          )
          for _ in range(num_slots * spec.num_layers)
        ]
    else:
      self._recurrent = [
        torch.zeros(
          (spec.num_value_heads, spec.key_head_dim, spec.value_head_dim),
          dtype=torch.int8 if spec.recurrent_store == "int8" else spec.recurrent_dtype,
          device=device,
        )
        for _ in range(num_slots * spec.num_layers)
      ]
    # int8 快照的 per-(head, k-channel) 对称 scale：[Hv, Dk, 1]，用工作精度存，
    # 保证量化与反量化用的是同一个 scale（避免二次舍入）。
    if spec.recurrent_store == "int8":
      if views is not None and views.get("recurrent_scale") is not None:
        self._recurrent_scale = list(views["recurrent_scale"])
      else:
        self._recurrent_scale = [
          torch.zeros(
            (spec.num_value_heads, spec.key_head_dim, 1),
            dtype=spec.recurrent_dtype,
            device=device,
          )
          for _ in range(num_slots * spec.num_layers)
        ]
    elif packed_layout is not None:
      self._recurrent_scale = [
        torch.zeros(
          (packed_layout["rows"], packed_layout["n_groups"]),
          dtype=spec.packed_scale_dtype,
          device=device,
        )
        for _ in range(num_slots * spec.num_layers)
      ]
    else:
      self._recurrent_scale = None
    if views is not None:
      self._conv = list(views["conv"])
      if len(self._conv) != num_slots * spec.num_layers:
        raise ValueError("views['conv'] 长度与槽位/层数不匹配")
    else:
      self._conv = [
        torch.zeros((spec.conv_dim, spec.conv_kernel), dtype=spec.conv_dtype, device=device)
        for _ in range(num_slots * spec.num_layers)
      ]
    #: 0 = every byte in this store is the exact working precision; 1 = the
    #: snapshot codec is lossy (int8/packed), so anything derived from a restored
    #: slot inherits that depth. Re-encoding to a wider container never resets it.
    self.codec_depth = 1 if (packed_layout is not None or spec.recurrent_store == "int8") else 0
    self._refcount = [0] * num_slots
    self.slot_depth = [-1] * num_slots
    #: Optional `(slot, depth) -> None` sink. The engine points it at the ledger
    #: so a checkpoint's host identity carries its lineage ("a restored state is
    #: not exact even if it is re-encoded into a wider container").
    self.depth_sink = None
    # `in_use` separates "never handed out" from "holds a snapshot that nothing
    # references yet": the latter is evictable, the former is not handed out twice.
    self._in_use = [False] * num_slots
    # Slots are anchored to the right end of the unified buffer, so the *tail*
    # (highest indices, lowest addresses) is what the KV side borrows back via
    # `reclaim_tail_slots`. Filling from the low end keeps that tail free for as
    # long as possible — with the old order (slot 0 treated as MRU) the very
    # first snapshot landed on the highest slot and pinned the whole boundary.
    self._lru: list[int] = list(reversed(range(num_slots)))  # most recently used first
    #: Slots the views were cut for; `num_slots` may shrink below this (boundary
    #: lend to KV) and grow back (`restore_tail_slots`) without re-cutting them.
    self.capacity_slots = int(num_slots)
    self.lease_authority = None
    #: 按组件淘汰的回调（radix 安装）；池满时用它丢掉一个状态而不是直接失败
    self._evict_hook = None
    #: 池满时靠减压（spill > 按组件淘汰）腾出槽位的次数
    self.pressure_reliefs = 0
    #: 可观测性：槽位分配触发减压的次数 / 减压后仍失败的次数 / 捕获直接失败的次数
    #: （捕获失败此前是静默的：只在日志里留一句 "state snapshot absent"）
    self.relief_attempts = 0
    self.relief_failures = 0
    self.capture_misses = 0
    #: 可选的主机层（HiCache L2）
    self.host: StateHostPool | None = None

  # -- slot bookkeeping ----------------------------------------------------

  def _touch(self, slot: int) -> None:
    self._lru.remove(slot)
    self._lru.insert(0, slot)

  def enable_host_tier(
    self, num_slots: int, *, flash: "FlashExtentStore | None" = None, transfers=None
  ) -> StateHostPool:
    """开 L2 主机层（可选同时挂 L3 flash 存储）。"""
    self.host = StateHostPool(self.spec, num_slots, flash=flash, transfers=transfers)
    return self.host

  def slot_nbytes(self) -> int:
    """一份状态快照的字节数（代价模型用它算拉取时间）。"""
    if self.host is not None:
      return self.host.bytes_per_slot()
    return self.spec.bytes_per_snapshot()

  def set_evict_hook(self, hook) -> None:
    """装一个「按组件淘汰」回调：所有槽位都被节点钉住时，请上层丢一个状态。

    SGLang 的 UnifiedRadixCache 允许只淘汰 Mamba 状态而保留 Full KV；这里把该策略
    的反向调用留给 radix（它才知道哪个节点最没价值），池自己只负责在腾出槽位后重试。
    """
    self._evict_hook = hook

  def allocate(self) -> int | None:
    """Reserve a slot, evicting the least recently used unreferenced snapshot.

    所有槽位都被 radix 节点钉住时，先请 ``_evict_hook`` 丢一个状态（保留页），再重试；
    连一个可丢的都没有才返回 None。
    """
    for slot in reversed(self._lru):  # least recently used first
      if slot >= self.num_slots:
        continue  # handed to KV by a boundary lend: not ours to allocate
      if not self._in_use[slot] or self._refcount[slot] == 0:
        if self.lease_authority is not None and not self.lease_authority.reusable_slot(self, slot):
          continue
        self._in_use[slot] = True
        self._touch(slot)
        return slot
    hook = getattr(self, "_evict_hook", None)
    if hook is not None:
      self.relief_attempts += 1
      if hook():
        # 计数「靠减压腾出的分配」；真正丢状态的数量看 radix.state_evictions
        self.pressure_reliefs = getattr(self, "pressure_reliefs", 0) + 1
        return self.allocate()
      self.relief_failures += 1
    return None

  def acquire(self, slot: int) -> int:
    """Pin a slot (a radix node started pointing at it)."""
    self._refcount[slot] += 1
    self._touch(slot)
    return slot

  def release(self, slot: int) -> None:
    if self._refcount[slot] <= 0:
      raise ValueError(f"StatePool slot {slot} released more often than acquired")
    self._refcount[slot] -= 1

  @property
  def refcount(self) -> list[int]:
    return list(self._refcount)

  @property
  def free_slots(self) -> int:
    """Slots a new snapshot can use right now (never used, or evictable)."""
    return sum(
      1
      for slot in range(self.num_slots)
      if (not self._in_use[slot] or self._refcount[slot] == 0)
      and (self.lease_authority is None or self.lease_authority.reusable_slot(self, slot))
    )

  # -- payload access ------------------------------------------------------

  def live_slots(self) -> set[int]:
    """有引用的槽（让位回收不能碰这些）。只看引用计数：统一池里每个槽都常驻视图。"""
    return {i for i in range(self.num_slots) if self._refcount[i] > 0}

  def reclaim_tail_slots(self, count: int) -> int:
    """把**下标最大**的 count 个空闲槽交出去（= 地址最靠近动态边界的那一端）。

    槽自右向左锚定（`slot i` 地址 = `total − (i+1)·slot_bytes`），所以丢最高下标等于把边界
    往上挪，**其余槽地址不变** ⇒ 不需要搬数据、不需要重切视图、CUDA Graph 地址不失效。
    前提：这些槽没有引用（`live_slots()` 不含它们）；至少保留 1 个槽。

    Views are kept (only the usable limit moves), so
    [`StatePool.restore_tail_slots`] can hand the same bytes back later — the KV
    side must have drained them first, which is the caller's contract.
    """
    live = self.live_slots()
    freed = 0
    while freed < max(int(count), 0) and self.num_slots - 1 - freed >= 0:
      slot = self.num_slots - 1 - freed
      if slot in live or (
        self.lease_authority is not None and not self.lease_authority.reusable_slot(self, slot)
      ):
        break
      freed += 1
    freed = min(freed, max(self.num_slots - 1, 0))
    if freed == 0:
      return 0
    # Bytes may be repurposed as KV: old payload is no longer a checkpoint.
    for slot in range(self.num_slots - freed, self.num_slots):
      self._in_use[slot] = False
    self.num_slots -= freed
    return freed

  def restore_tail_slots(self, count: int) -> int:
    """Take back up to `count` boundary-side slots (the reverse of a reclaim).

    The views still exist, so nothing is re-cut or re-allocated; the slots must
    still be unreferenced, which holds because nothing could have allocated them
    while `num_slots` excluded them.
    """
    gained = max(min(int(count), self.capacity_slots - self.num_slots), 0)
    for slot in range(self.num_slots, self.num_slots + gained):
      if self._refcount[slot] != 0 or self._in_use[slot]:
        raise ValueError(f"state slot {slot} is not free, refusing to restore it")
    self.num_slots += gained
    return gained

  def recurrent(self, slot: int, layer: int) -> torch.Tensor:
    return self._recurrent[slot * self.spec.num_layers + layer]

  def conv(self, slot: int, layer: int) -> torch.Tensor:
    return self._conv[slot * self.spec.num_layers + layer]

  QMAX = 127

  @classmethod
  def quantize_recurrent(cls, state: torch.Tensor, scale_dtype: torch.dtype):
    """[Hv, Dk, Dv] fp -> (int8, scale[Hv, Dk, 1])，scale 轴归约 d_v（per k-channel）。

    scale 用状态的工作精度存（与 SGLang 同口径），量化/反量化共用同一 scale。
    """
    state_fp32 = state.to(torch.float32)
    amax = state_fp32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / cls.QMAX).to(scale_dtype)
    q = torch.round(state_fp32 / scale.to(torch.float32)).clamp(-cls.QMAX, cls.QMAX).to(torch.int8)
    return q, scale

  @classmethod
  def dequantize_recurrent(cls, q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype):
    return (q.to(torch.float32) * scale.to(torch.float32)).to(out_dtype)

  def recurrent_scale(self, slot: int, layer: int) -> torch.Tensor | None:
    """int8 存储时的 per-(head,k-channel) scale；``none`` 模式返回 None。"""
    if self._recurrent_scale is None:
      return None
    return self._recurrent_scale[slot * self.spec.num_layers + layer]

  def save(self, slot: int, recurrent: list[torch.Tensor], conv: list[torch.Tensor]) -> None:
    """Copy a request's working state into a snapshot slot（int8/packed 模式顺便量化）。"""
    if len(recurrent) != self.spec.num_layers or len(conv) != self.spec.num_layers:
      raise ValueError(
        f"expected {self.spec.num_layers} layer states, got {len(recurrent)}/{len(conv)}"
      )
    packed = self._packed_layout
    for layer in range(self.spec.num_layers):
      if packed is not None:
        state = recurrent[layer].to(torch.float32)
        if self._hadamard is not None:
          state = state @ self._hadamard
        if packed.get("mixed"):
          layer_layout = packed["layers"][layer]
          code_target = self.recurrent(slot, layer)
          scale_target = self.recurrent_scale(slot, layer).reshape(
            self.spec.num_value_heads, self.spec.key_head_dim, packed["n_groups"]
          )
          for bits, bit_group in layer_layout["bit_groups"].items():
            heads = bit_group["heads"]
            if not heads:
              continue
            head_index = torch.tensor(heads, dtype=torch.long, device=state.device)
            selected = state.index_select(0, head_index)
            clips = (
              torch.tensor(
                [layer_layout["clips"][head] for head in heads],
                dtype=torch.float32,
                device=state.device,
              )
              .repeat_interleave(self.spec.key_head_dim)
              .reshape(-1, 1, 1)
            )
            enc, scale, _cols = packed_codec.encode_rows(
              selected.reshape(-1, self.spec.value_head_dim),
              bits,
              group=packed["group"],
              symmetric=True,
              scale_dtype=self.spec.packed_scale_dtype,
              amax_scale=clips,
            )
            start, end = bit_group["range"]
            code_target[start:end].copy_(enc.reshape(-1))
            scale_target.index_copy_(
              0, head_index, scale.reshape(len(heads), self.spec.key_head_dim, packed["n_groups"])
            )
        else:
          rows = state.reshape(packed["rows"], self.spec.value_head_dim)
          enc, scale, _cols = packed_codec.encode_rows(
            rows,
            packed["bits"],
            group=packed["group"],
            symmetric=True,
            scale_dtype=self.spec.packed_scale_dtype,
          )
          self.recurrent(slot, layer).copy_(enc)
          self.recurrent_scale(slot, layer).copy_(scale)
      elif self._recurrent_scale is None:
        self.recurrent(slot, layer).copy_(recurrent[layer])
      else:
        q, scale = self.quantize_recurrent(recurrent[layer], self.spec.recurrent_dtype)
        self.recurrent(slot, layer).copy_(q)
        self.recurrent_scale(slot, layer).copy_(scale)
      self.conv(slot, layer).copy_(conv[layer])

  def load(self, slot: int, recurrent: list[torch.Tensor], conv: list[torch.Tensor]) -> int:
    """Copy a snapshot back into a request's working state（int8/packed 先反量化）。

    Returns the snapshot's lineage depth so the caller can carry it forward: a
    checkpoint captured from this state is *not* exact even if it is stored raw.
    """
    packed = self._packed_layout
    for layer in range(self.spec.num_layers):
      if packed is not None:
        if packed.get("mixed"):
          layer_layout = packed["layers"][layer]
          code_source = self.recurrent(slot, layer)
          scale_source = self.recurrent_scale(slot, layer).reshape(
            self.spec.num_value_heads, self.spec.key_head_dim, packed["n_groups"]
          )
          decoded = torch.empty(
            (self.spec.num_value_heads, self.spec.key_head_dim, packed["cols"]),
            dtype=torch.float32,
            device=code_source.device,
          )
          for bits, bit_group in layer_layout["bit_groups"].items():
            heads = bit_group["heads"]
            if not heads:
              continue
            head_index = torch.tensor(heads, dtype=torch.long, device=code_source.device)
            start, end = bit_group["range"]
            encoded = code_source[start:end].reshape(
              len(heads) * self.spec.key_head_dim, bit_group["bytes_per_row"]
            )
            head_scales = scale_source.index_select(0, head_index).reshape(
              len(heads) * self.spec.key_head_dim, packed["n_groups"]
            )
            values = packed_codec.decode_rows(
              encoded, head_scales, bits, packed["cols_padded"], packed["cols"], dtype=torch.float32
            ).reshape(len(heads), self.spec.key_head_dim, packed["cols"])
            decoded.index_copy_(0, head_index, values)
          rows = decoded.reshape(packed["rows"], packed["cols"])
        else:
          rows = packed_codec.decode_rows(
            self.recurrent(slot, layer),
            self.recurrent_scale(slot, layer),
            packed["bits"],
            packed["cols_padded"],
            packed["cols"],
            dtype=torch.float32,
          )
        if self._hadamard is not None:
          rows = rows @ self._hadamard.t()
        recurrent[layer].copy_(
          rows.reshape(
            self.spec.num_value_heads, self.spec.key_head_dim, self.spec.value_head_dim
          ).to(recurrent[layer].dtype)
        )
      elif self._recurrent_scale is None:
        recurrent[layer].copy_(self.recurrent(slot, layer))
      else:
        recurrent[layer].copy_(
          self.dequantize_recurrent(
            self.recurrent(slot, layer),
            self.recurrent_scale(slot, layer),
            self.spec.recurrent_dtype,
          )
        )
      conv[layer].copy_(self.conv(slot, layer))
    self._report_depth(slot)
    return self.lineage_depth(slot)

  def snapshot(
    self, recurrent: list[torch.Tensor], conv: list[torch.Tensor], *, source_depth: int = 0
  ) -> int | None:
    """Save a working state into a fresh slot, or None when the pool is full.

    `source_depth` is the lineage depth of the state being copied (0 = exact).
    The stored depth is `max(source_depth, this store's own depth)`, because
    re-encoding an already-lossy state into a higher-precision container does not
    make it exact again (C2 lineage rule).
    """
    slot = self.allocate()
    if slot is None:
      # 静默失败的元凶就在这里：饱和时所有槽都被钉住、减压又腾不出，捕获直接放弃。
      self.capture_misses += 1
      logger.debug("state pool exhausted: %d slots all referenced", self.num_slots)
      return None
    self.save(slot, recurrent, conv)
    self.slot_depth[slot] = max(int(source_depth), self.codec_depth)
    self._report_depth(slot)
    return slot

  def _report_depth(self, slot: int) -> None:
    if self.depth_sink is not None:
      self.depth_sink(int(slot), int(self.slot_depth[slot]))

  def lineage_depth(self, slot: int) -> int:
    """Lineage depth of the snapshot in `slot` (-1 when nothing was stored)."""
    return int(self.slot_depth[slot])

  def tier_stats(self) -> dict:
    """L1/L2 的可观测性快照（低压/饱和时都值得打一行）。"""
    host = self.host
    return {
      "device_slots": self.num_slots,
      "device_free_slots": self.free_slots,
      "relief_attempts": self.relief_attempts,
      "relief_failures": self.relief_failures,
      "pressure_reliefs": self.pressure_reliefs,
      "capture_misses": self.capture_misses,
      "codec_depth": self.codec_depth,
      "max_slot_depth": max(self.slot_depth) if self.slot_depth else -1,
      "host_enabled": host is not None,
      "host_slots": None if host is None else host.num_slots,
      "host_free_slots": None if host is None else host.free_slots,
      "spills": None if host is None else host.spills,
      "spill_no_slot": None if host is None else host.spill_no_slot,
      "restores": None if host is None else host.restores,
      "flash_enabled": None if host is None else host.flash_available(),
      "flash_spills": None if host is None else host.flash_spills,
      "flash_restores": None if host is None else host.flash_restores,
      "flash_handles": None if host is None else host.flash_handles(),
      "flash_full": None if host is None else host.flash_full,
      "flash_evicted": None if host is None else host.flash_evicted,
      "flash_pinned": None if host is None else len(host._flash_pins),
      "qos_throttled": None if host is None else host.qos_throttled,
      "ttl_expired": None if host is None else host.ttl_expired,
      "pruned_by_plan": None if host is None else host.pruned_by_plan,
      "compressed": None if host is None else host.compressed,
      # 异步传输（SGLang 式 ack 排水）：在飞/已提交/命中等待/释放受阻
      "async_transfer": None if host is None else bool(getattr(host.transfers, "enabled", False)),
      "commit_pending": None if host is None else host.pending_commits(),
      "commit_deferred": None if host is None else host.deferred_commits,
      "commit_waits": None if host is None else host.commit_waits,
      "stalled_frees": None if host is None else host.stalled_frees,
    }
