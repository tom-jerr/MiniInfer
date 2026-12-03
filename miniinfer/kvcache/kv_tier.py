"""KV 页组的 L2 层（方案 P2）：整页 envelope 存进 arena，对象登记在目录（kind=kv）。

为什么要「整页 envelope」：页主序布局（`MHAKVCacheStorage.page_is_compact()`）下，一个 token 的
2L 行连续，所以**一页**（`page_size` 个 token × 2L 行）是一条紧凑、可整体搬迁的字节区间
（`page_size · 2L · row_bytes`）。于是 KV 页组可以像状态快照一样：字节进 arena、身份进目录、
命中判定用**内容键**（页哈希链）。

与状态层的两点不同：

* 内容键是**页**哈希链：`key_i = mix(key_{i-1}, page_tokens_i)`，所以「从 keys[0] 起连续命中」
  的语义（HiCache 的 ``batch_exists``）可以逐页判定，缺一页就停；
* 恢复必须落进**新分配的页**（旧页早还给分配器了），因此 `restore` 的目标页由调用方给。

本模块只管字节与目录，**不决定**换出谁/何时换（那是引擎的 evict/materialize 环节）。
"""

from __future__ import annotations

import os

import torch

from . import packed_codec, tier
from .tier_io import HostExtentArena, align_up


def _bandwidth_from_env(name: str, default_gbps: float) -> float:
  try:
    return float(os.environ.get(name, default_gbps)) * 1e9
  except (TypeError, ValueError):
    return default_gbps * 1e9


def kv_tier_available(enable_overlap: bool, *, transfers=None) -> tuple[bool, str]:
  """KV 页组层能不能安全开启，以及为什么。

  **栅栏契约**：换出时先把页字节 D2H 拷出、再把这批页还给分配器。正确性依赖「拷贝与后续
  对同一批页的写入在同一条 stream 上顺序执行」——同步执行路径下成立，所以不需要额外 event。
  一旦开 overlap（下一个 batch 可能在别的 stream 上启动），"逻辑空闲 ≠ 设备完成" 这条不变量
  就被破坏了，必须等事件栅栏接进来才能开：`MINIINFER_TIER_ASYNC=1` 的传输层提供两样东西
  —— D2H 先等前向流栅栏（`TransferEngine.fence()`），且**页释放挂在 ticket 上**
  （`KvRunTier.poll()` 落地后才还给分配器），所以这条禁令在异步路径下可以撤掉。
  """
  if enable_overlap and not (transfers is not None and getattr(transfers, "enabled", False)):
    return False, (
      "overlap（双 batch 流水）下换出需要 event 栅栏，KV 页组层暂不开启"
      "（MINIINFER_TIER_ASYNC=1 打开传输层后可用）"
    )
  return True, ""


class KvRunTier:
  """页组的 L2 层：``offload(pages) -> handle`` / ``restore(handle, dst_pages)``。"""

  def __init__(
    self,
    storage,
    *,
    num_pages: int,
    directory=None,
    arena: HostExtentArena | None = None,
    host_bandwidth: float | None = None,
    flash_bandwidth: float | None = None,
    transfers=None,
    codec: str = "raw",
    quality_permitted: bool = False,
    quant_group: int = 128,
  ) -> None:
    if num_pages <= 0:
      raise ValueError("KvRunTier needs a positive page capacity")
    if not storage.page_is_compact():
      raise ValueError("KV 页组换出需要页主序布局（MINIINFER_KV_LAYOUT=page_major）")
    self.storage = storage
    self.page_bytes = int(storage.page_envelope_bytes())
    self.codec = str(codec).strip().lower()
    if self.codec not in ("raw", "int8", "int4"):
      raise ValueError("cold KV codec must be raw, int8, or int4 (tier ABI has no INT2 id)")
    if self.codec != "raw" and not quality_permitted:
      raise ValueError(
        "lossy cold KV codec requires an explicit quality_permitted artifact decision"
      )
    self.bits = {"raw": 16, "int8": 8, "int4": 4}[self.codec]
    self.quant_group = int(quant_group)
    if self.quant_group <= 0:
      raise ValueError("quant_group must be positive")
    self._page_rows = (
      self.storage.page_size * 2 * self.storage.num_layers * self.storage.k_buffer[0].shape[1]
    )
    self._head_dim = int(self.storage.k_buffer[0].shape[2])
    self._padded_dim = self._head_dim + (-self._head_dim) % self.quant_group
    if self.codec == "raw":
      self.stored_page_bytes = self.page_bytes
    else:
      code_bytes = self._page_rows * packed_codec.bytes_for_codes(self._padded_dim, self.bits)
      scale_bytes = self._page_rows * (self._padded_dim // self.quant_group) * 2
      self.stored_page_bytes = code_bytes + scale_bytes
    self.num_pages = int(num_pages)
    # num_pages denotes the raw-byte budget.  A packed codec may therefore hold
    # more logical pages in the same pinned allocation; stats expose both sizes.
    capacity = align_up(self.page_bytes * self.num_pages, 8)
    self._arena = arena if arena is not None else HostExtentArena(capacity, label="kv-l2")
    self._dir = (
      directory
      if directory is not None
      else tier.create(
        capacity,
        0,
        host_bandwidth=host_bandwidth or _bandwidth_from_env("MINIINFER_HICACHE_BW_GBPS", 6.0),
        flash_bandwidth=flash_bandwidth or _bandwidth_from_env("MINIINFER_TIER_FLASH_BW_GBPS", 1.8),
      )
    )
    self._runs: dict[int, dict] = {}
    self._next_handle = 1
    self.offloads = 0
    self.restores = 0
    self.releases = 0
    self.refusals = 0
    #: 异步 D2H（对齐 SGLang L2Transfer）：None/未启用时 offload 就是同步拷贝（默认路径不变）
    self.transfers = transfers
    if transfers is not None and getattr(transfers, "lease_authority", None) is not None:
      self._arena.install_lease_authority(transfers.lease_authority)
    self.lease_deferred_releases = 0
    self.directory_deferred_releases = 0
    #: 在飞、尚未 commit 的 run：handle → ticket（目录里 state=writing，按定义不可命中）
    self._pending: dict[int, object] = {}
    self.deferred = 0
    self.commit_waits = 0
    if self.codec != "raw" and self.transfers_active():
      raise ValueError(
        "packed cold KV currently uses synchronous encode/decode; async needs a tracked codec event"
      )

  def transfers_active(self) -> bool:
    # Lease ownership is mandatory independently of async copy selection.
    return self.transfers is not None and (
      bool(getattr(self.transfers, "enabled", False))
      or getattr(self.transfers, "lease_authority", None) is not None
    )

  def pending_runs(self) -> int:
    return len(self._pending)

  def wait_run(self, handle: int) -> None:
    """等这个 run 的 D2H 落地（然后 commit 进目录）。"""
    ticket = self._pending.pop(int(handle), None)
    if ticket is None:
      return
    self.commit_waits += 1
    self.transfers.wait(ticket)
    run = self._runs.get(int(handle))
    if run is not None:
      object_id, generation = run["object"]
      if self._dir.object(object_id) is not None:
        self._dir.commit(object_id, generation)

  def poll(self) -> list[int]:
    """排水：返回本次**落地并已 commit** 的 handle（调用方据此释放设备页）。"""
    if not self._pending:
      return []
    landed = [
      handle
      for handle, ticket in self._pending.items()
      if ticket.done
      or (ticket.finish_event is not None and bool(ticket.finish_event.query()))
      or not self.transfers_active()
    ]
    for handle in landed:
      self.wait_run(handle)
    return landed

  # ------------------------------------------------------------------ 容量
  def free_pages(self) -> int:
    return self._arena.free_bytes() // self.stored_page_bytes

  def has_room(self, n_pages: int) -> bool:
    return self._arena.largest_free_run() >= int(n_pages) * self.stored_page_bytes

  def bytes_per_page(self) -> int:
    return self.stored_page_bytes

  def _encode_page(self, source: torch.Tensor, destination: torch.Tensor) -> None:
    rows = source.reshape(self._page_rows, self._head_dim)
    packed, scale, cols = packed_codec.encode_rows(
      rows, self.bits, group=self.quant_group, symmetric=True, scale_dtype=torch.float16
    )
    if cols != self._padded_dim:
      raise RuntimeError("cold KV codec geometry drift")
    code = packed.reshape(-1).view(torch.uint8)
    scale_bytes = scale.contiguous().reshape(-1).view(torch.uint8)
    if code.numel() + scale_bytes.numel() != destination.numel():
      raise RuntimeError("cold KV encoded byte count differs from reserved extent")
    destination[: code.numel()].copy_(code)
    destination[code.numel() :].copy_(scale_bytes)

  def _decode_page(self, source: torch.Tensor, destination: torch.Tensor) -> None:
    per_row = packed_codec.bytes_for_codes(self._padded_dim, self.bits)
    code_bytes = self._page_rows * per_row
    groups = self._padded_dim // self.quant_group
    packed = source[:code_bytes].reshape(self._page_rows, per_row)
    scale = source[code_bytes:].view(torch.float16).reshape(self._page_rows, groups)
    rows = packed_codec.decode_rows(
      packed,
      scale,
      self.bits,
      self._padded_dim,
      self._head_dim,
      dtype=destination.dtype,
    )
    destination.copy_(rows.reshape_as(destination))

  # ------------------------------------------------------------------ 搬出
  def offload(self, pages, key_chain: list[int], tokens: int = 0) -> int | None:
    """把 ``pages`` 里的每一页拷进 arena，并在目录里登记成**一个**对象。

    ``key_chain`` 是这些页的页哈希链（长度 = len(pages)）；对象的内容键取链尾 —— 一个
    run 的身份就是「到最后一页为止的前缀」。容量不够（或碎片化到没有单段）时返回 None：
    宁可不换出，也不要搬一半。
    """
    pages = [int(page) for page in pages]
    if not pages:
      return None
    if len(key_chain) < len(pages):
      raise ValueError("key_chain 长度必须覆盖所有页")
    want = self.stored_page_bytes * len(pages)
    extent = self._arena.allocate(want)
    if extent is None:
      self.refusals += 1
      return None

    view = self._arena.view(extent)
    copies = []
    offset = 0
    for page in pages:
      src = self.storage.page_envelope(page)
      flat = src.detach().reshape(-1).view(torch.uint8)
      nbytes = flat.numel()
      if nbytes != self.page_bytes:
        raise RuntimeError(f"页 {page} 的 envelope 是 {nbytes} 字节，期望 {self.page_bytes}")
      if self.codec != "raw":
        self._encode_page(src.detach(), view[offset : offset + self.stored_page_bytes])
      elif not self.transfers_active():
        view[offset : offset + nbytes].copy_(flat)
      else:
        copies.append((flat, view[offset : offset + nbytes]))
      offset += self.stored_page_bytes

    content_key = int(key_chain[len(pages) - 1]) & 0xFFFFFFFFFFFFFFFF
    object_id, generation = self._admit(
      content_key, len(pages), tokens, want, commit=not self.transfers_active()
    )
    handle = self._next_handle
    self._next_handle += 1
    self._runs[handle] = {
      "extent": extent,
      "pages": pages,
      "keys": [int(key) for key in key_chain[: len(pages)]],
      "object": (object_id, generation),
      "tokens": int(tokens),
    }
    if self.transfers_active():
      # D2H 先等前向流栅栏（这一页可能刚被 store_kv_cache 写过），页一直由调用方持有，
      # 直到 poll() 报落地 —— 这正是撤掉「overlap 下不许开 KV 层」那条禁令的前提。
      try:
        ticket = self.transfers.submit_d2h(copies, fence=self.transfers.fence(), tag="kv-offload")
      except Exception:
        self._runs.pop(handle, None)
        self._arena.release(extent)
        if self._dir.object(object_id) is not None:
          self._dir.abort(object_id, generation)
        raise
      if ticket.done:
        self._dir.commit(object_id, generation)
      else:
        self._pending[handle] = ticket
        self.deferred += 1
    self.offloads += 1
    return handle

  def _quant_spec(self):
    if self.codec == "int8":
      return tier.QUANT_INT8, True
    if self.codec == "int4":
      return tier.QUANT_INT4, True
    return tier.QUANT_FP16, False

  def _admit(
    self, content_key: int, n_pages: int, tokens: int, nbytes: int, commit: bool = True
  ) -> tuple[int, int]:
    """登记对象；同键已存在就先摘掉旧的（内容寻址 ⇒ 字节等价）。"""
    quant, has_scale = self._quant_spec()
    try:
      object_id, _backend, _offset = self._dir.admit(
        content_key, tier.KIND_KV, int(tokens) or int(n_pages), nbytes, quant, has_scale
      )
    except ValueError as error:
      if "already in the directory" not in str(error):
        raise
      stale = self._dir.id_for_key(content_key)
      generation = 0
      if stale is not None:
        entry = self._dir.object(stale)
        generation = int(entry[4]) if entry else 0
        try:
          self._dir.remove(stale, generation)
        except ValueError:
          return (int(stale), generation)
      object_id, _backend, _offset = self._dir.admit(
        content_key, tier.KIND_KV, int(tokens) or int(n_pages), nbytes, quant, has_scale
      )
    if commit:
      self._dir.commit(object_id, 0)
    return (object_id, 0)

  # ------------------------------------------------------------------ 搬回
  def restore(self, handle: int, dst_pages) -> None:
    """把对象拷进**新分配**的页（页数必须与搬出时一致）。"""
    run = self._runs.get(int(handle))
    if run is None:
      raise ValueError(f"unknown KV run handle {handle}")
    self.wait_run(int(handle))  # 还在飞就先等落地：读 arena 之前字节必须齐
    dst_pages = [int(page) for page in dst_pages]
    if len(dst_pages) != len(run["pages"]):
      raise ValueError(f"恢复需要 {len(run['pages'])} 页，给了 {len(dst_pages)} 页")
    src = self._arena.view(run["extent"])
    offset = 0
    copies = []
    for page in dst_pages:
      dst = self.storage.page_envelope(page)
      flat = dst.detach().reshape(-1).view(torch.uint8)
      nbytes = flat.numel()
      if self.codec == "raw":
        copies.append((src[offset : offset + nbytes], flat))
      else:
        self._decode_page(src[offset : offset + self.stored_page_bytes], dst)
      offset += self.stored_page_bytes
    if (
      self.codec == "raw"
      and self.transfers is not None
      and getattr(self.transfers, "lease_authority", None) is not None
    ):
      ticket = self.transfers.submit_h2d(copies, fence=self.transfers.fence(), tag="kv-restore")
      self.transfers.wait(ticket)
    else:
      for source, target in copies:
        target.copy_(source)
    self.restores += 1

  def release(self, handle: int) -> None:
    """摘掉一个 run：归还 arena 字节与目录条目（设备页由调用方自己管）。"""
    handle = int(handle)
    if handle in self._pending:
      # 字节还在飞就往回还 arena：那块 extent 会被下一个 run 复用，写进去的是两家数据。
      self.wait_run(handle)
    run = self._runs.get(handle)
    if run is None:
      return
    if not self._arena.reusable(run["extent"]):
      self.lease_deferred_releases += 1
      return
    object_id, generation = run["object"]
    if self._dir.object(object_id) is not None:
      try:
        self._dir.remove(object_id, generation)
      except ValueError as error:
        if "pinned" not in str(error):
          raise
        # 目录还被读者 pin 着：先撤销可见性才算「已释放」，字节留到真正归零。
        # 反过来（先还字节再摘目录）会把 extent 交给下一个 run，而目录还在把
        # 旧对象报成命中 —— 那是两种数据写进同一段字节。
        self.directory_deferred_releases += 1
        return
    # Unpublish first. If physical release fails, retain the run so cleanup can
    # retry; lookups above no longer see the directory as serving it.
    self._arena.release(run["extent"])
    self._runs.pop(handle)
    self.releases += 1

  # ------------------------------------------------------------------ 命中
  def batch_exists(self, key_chain: list[int]) -> int:
    """从 ``key_chain[0]`` 起**连续**存在的页数（HiCache 的语义）。

    目录里每个 run 记的是**链尾**键（一个 run 的身份），但「这一页在不在 tier 里」要按
    run 覆盖的页键集合判定 —— 否则中间那几页会被误判为缺失，前缀命中就断在第一个键上。
    """
    if not key_chain:
      return 0
    present: set[int] = set()
    for handle, run in self._runs.items():
      if handle in self._pending or not self._serving(run):
        continue  # D2H 还没落地或者目录已停用：都按 writing 处理，不得命中
      present.update(int(key) for key in run["keys"])
    matched = 0
    for index, key in enumerate(key_chain):
      if int(key) not in present:
        break
      matched = index + 1
    return matched

  def lookup(self, key_chain: list[int]) -> int | None:
    """按链尾键找 handle（整段命中时返回它）。"""
    if not key_chain:
      return None
    for handle, run in self._runs.items():
      if handle in self._pending or not self._serving(run):
        continue  # 还在飞或目录已停用：等 `poll()`/`restore()` 落地后再算命中
      if run["keys"] and run["keys"][-1] == int(key_chain[-1]):
        return handle
    return None

  def _serving(self, run) -> bool:
    """目录必须仍然把这份内容报成 `serving`，且代际一致。"""
    identity, generation = run["object"]
    entry = self._dir.object(identity)
    return entry is not None and entry[3] == "serving" and entry[4] == generation

  def stats(self) -> dict:
    return {
      "runs": len(self._runs),
      "offloads": self.offloads,
      "restores": self.restores,
      "releases": self.releases,
      "lease_deferred_releases": self.lease_deferred_releases,
      "directory_deferred_releases": self.directory_deferred_releases,
      "refusals": self.refusals,
      "bytes_per_page": self.stored_page_bytes,
      "raw_bytes_per_page": self.page_bytes,
      "stored_bytes_per_page": self.stored_page_bytes,
      "codec": self.codec,
      "free_pages": self.free_pages(),
      "capacity_pages": self._arena.capacity_bytes // self.stored_page_bytes,
      "arena_fragmentation": self._arena.fragmentation(),
      # 异步 D2H：在飞/已提交/命中等待（页由 manager 押着，落地才 free）
      "async_transfer": bool(getattr(self.transfers, "enabled", False)),
      "pending_runs": self.pending_runs(),
      "deferred": self.deferred,
      "commit_waits": self.commit_waits,
    }


__all__ = ["KvRunTier", "kv_tier_available"]
