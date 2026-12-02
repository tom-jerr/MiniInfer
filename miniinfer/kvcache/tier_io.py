"""L3（NVMe / 文件）extent 存储：自描述记录 + crc + 扫描重建（方案 P3 的存储半边）。

设计约束（见 `docs/KV外置_tier_manager_方案与执行计划.md` §2.4）：

* **自描述头**：每条记录带 magic/version/kind/quant/page_size/model_tag/token 区间/页哈希链/字节数，
  所以目录可以只读头重建（不需要再跑一遍模型）。
* **撕裂尾**：崩溃/断电可能留下半条记录；`scan_rebuild` 用「crc 通过」判定最后一条好记录，
  并把 segment 截断到那个偏移（宁可丢尾巴，也不要让目录索引到坏数据）。
* **内容键**：`key` 是页哈希链（同一前缀在同一模型上稳定），不是页 ID —— 页 ID 会被复用。
* 本模块**不决定**写不写（那是 tier 目录/策略的事），只负责「写下去、读回来、重启能认出来」。

落盘布局（每个 segment 一个文件，顺序追加）::

    [header 64B][page_hashes n_pages*8B][crc32 4B][payload nbytes]  ... 重复
"""

from __future__ import annotations

import os
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch

MAGIC = b"MINIKV01"
VERSION = 1

#: 固定头，64 字节（8 字节对齐）：magic, version, kind, quant, page_size, reserved,
#: model_tag, token_first, token_len, n_pages, nbytes, key, segment_seq
_HEADER = struct.Struct("<8sHBBHHQQIIQQQ")
_CRC = struct.Struct("<I")
_HASH = struct.Struct("<Q")

KIND_KV_RUN = 0
KIND_STATE_SNAP = 1

QUANT_FP16 = 0
QUANT_BF16 = 1
QUANT_INT8 = 2
QUANT_INT4 = 3
QUANT_FP32 = 4

#: `_HEADER.unpack` 的字段名（扫描时按位置取用，避免手写一长串解包）。
_HEADER_FIELDS = (
  "magic",
  "version",
  "kind",
  "quant",
  "page_size",
  "reserved",
  "model_tag",
  "token_first",
  "token_len",
  "n_pages",
  "nbytes",
  "key",
  "segment_seq",
)


@dataclass(frozen=True)
class TierRecord:
  """一条记录的元数据（payload 之外的字段）。"""

  key: int
  kind: int
  quant: int
  page_size: int
  model_tag: int
  token_first: int
  token_len: int
  nbytes: int
  page_hashes: tuple[int, ...] = ()
  segment_seq: int = 0


class HostExtentArena:
  """Pinned host byte arena with byte-granular first-fit allocation.

  Why not "a list of equally sized pinned buffers": a state snapshot and a KV page
  envelope are different sizes, and a run of KV pages is `k × envelope`. A byte arena
  lets one buffer hold both, so the host tier has **one** capacity authority instead of
  one per object class (the plan's P1).

  * allocation is first-fit over a sorted free list, aligned to ``align`` bytes;
  * release merges with the neighbouring free runs (coalescing), so a
    snapshot/run-sized hole comes back as one piece;
  * every extent gets a monotonically increasing ``extent_id`` — a stale handle is
    detectable instead of silently aliasing a new occupant;
  * ``allocate`` returns ``None`` when no *single run* fits, which is an honest "full"
    even when ``free_bytes`` looks large (fragmentation is reported, not hidden).
  """

  def __init__(
    self,
    capacity_bytes: int,
    *,
    align: int = 8,
    pin: bool = True,
    device: str | None = None,
    label: str = "tier",
  ) -> None:
    if capacity_bytes <= 0:
      raise ValueError("HostExtentArena needs a positive capacity")
    if align <= 0 or align & (align - 1):
      raise ValueError(f"align must be a power of two, got {align}")
    self.capacity_bytes = int(capacity_bytes)
    self.align = int(align)
    if device is not None:
      self._buffer = torch.empty(self.capacity_bytes, dtype=torch.uint8, device=device)
    else:
      self._buffer = torch.empty(self.capacity_bytes, dtype=torch.uint8, pin_memory=pin)
    self.label = label
    self.lease_authority = None
    #: 空闲区（按 offset 升序），初始是一整段
    self._free: list[tuple[int, int]] = [(0, self.capacity_bytes)]
    #: extent_id -> (offset, nbytes)，用于校验句柄
    self._live: dict[int, tuple[int, int]] = {}
    self._next_extent = 1
    self.stats = {"allocations": 0, "releases": 0, "coalesces": 0, "misses": 0}

  # ------------------------------------------------------------------ info
  def install_lease_authority(self, authority):
    if self.lease_authority is not None and self.lease_authority is not authority:
      raise ValueError("host arena already has a different physical lease authority")
    self.lease_authority = authority

  @property
  def buffer(self) -> torch.Tensor:
    return self._buffer

  def used_bytes(self) -> int:
    return self.capacity_bytes - self.free_bytes()

  def free_bytes(self) -> int:
    return sum(nbytes for _offset, nbytes in self._free)

  def largest_free_run(self) -> int:
    return max((nbytes for _offset, nbytes in self._free), default=0)

  def extent_bounds(self, extent: Extent) -> tuple[int, int]:
    bounds = self._live.get(extent.extent_id)
    if bounds is None:
      raise ValueError(f"unknown or released extent {extent.extent_id}")
    if bounds != (extent.offset, extent.nbytes):
      raise ValueError(f"extent {extent.extent_id} handle is stale")
    return bounds

  def fragmentation(self) -> float:
    """空闲字节里「拿不出来」的比例（0 = 一整块，接近 1 = 全是碎片）。"""
    free = self.free_bytes()
    if free <= 0:
      return 0.0
    return 1.0 - self.largest_free_run() / free

  # --------------------------------------------------------------- allocate
  def allocate(self, nbytes: int) -> Extent | None:
    """Reserve ``nbytes``; returns the extent or ``None`` when no run fits."""
    if nbytes <= 0:
      raise ValueError("allocate needs a positive size")
    want = align_up(int(nbytes), self.align)
    for index, (offset, run_bytes) in enumerate(self._free):
      if run_bytes >= want:
        if self.lease_authority is not None and not self.lease_authority.reusable([self._buffer[offset:offset + want]]):
          continue
        self._free.pop(index)
        if run_bytes > want:
          self._free.insert(index, (offset + want, run_bytes - want))
        extent = Extent(offset=offset, nbytes=want, extent_id=self._next_extent)
        self._next_extent += 1
        self._live[extent.extent_id] = (offset, want)
        self.stats["allocations"] += 1
        return extent
    self.stats["misses"] += 1
    return None

  def resize_in_place(self, extent: Extent, nbytes: int) -> Extent:
    """就地缩小一个 extent（压缩后把尾部字节还给空闲表），返回新句柄。

    只支持缩小：压缩是「同一段内存里重排成更短的布局」，所以不需要第二份缓冲
    （1 槽的 arena 也能压）。
    """
    offset, size = self.extent_bounds(extent)
    if not self.reusable(extent):
      raise ValueError("pinned host extent has a physical copy lease")
    want = align_up(int(nbytes), self.align)
    if want > size:
      raise ValueError(f"resize_in_place 只能缩小：{want} > {size}")
    del self._live[extent.extent_id]
    if size > want:
      self._free.append((offset + want, size - want))
      self._merge_free()
    new = Extent(offset=offset, nbytes=want, extent_id=self._next_extent)
    self._next_extent += 1
    self._live[new.extent_id] = (offset, want)
    self.stats["releases"] += 1 if size > want else 0
    return new

  def _merge_free(self) -> None:
    """把空闲表里相邻的段合并（释放/缩容后调用）。"""
    self._free.sort()
    merged: list[tuple[int, int]] = []
    for run_offset, run_bytes in self._free:
      if merged and merged[-1][0] + merged[-1][1] == run_offset:
        merged[-1] = (merged[-1][0], merged[-1][1] + run_bytes)
        self.stats["coalesces"] += 1
      else:
        merged.append((run_offset, run_bytes))
    self._free = merged

  def release(self, extent: Extent) -> int:
    """Give the extent back; returns the total bytes freed by the merge."""
    offset, nbytes = self.extent_bounds(extent)
    if not self.reusable(extent):
      raise ValueError("pinned host extent has a physical copy lease")
    del self._live[extent.extent_id]
    self._free.append((offset, nbytes))
    self._merge_free()
    self.stats["releases"] += 1
    return nbytes

  def reusable(self, extent: Extent) -> bool:
    return self.lease_authority is None or self.lease_authority.reusable([self.view(extent)])

  # ------------------------------------------------------------------- view
  def view(
    self, extent: Extent, offset: int = 0, nbytes: int | None = None
  ) -> torch.Tensor:
    """A writable view into the extent (byte range)."""
    base, size = self.extent_bounds(extent)
    length = size - offset if nbytes is None else int(nbytes)
    if offset < 0 or length < 0 or offset + length > size:
      raise ValueError(
        f"extent {extent.extent_id} 越界：offset={offset} nbytes={length} size={size}"
      )
    return self._buffer[base + offset : base + offset + length]

  def __repr__(self) -> str:  # pragma: no cover - 诊断用
    return (
      f"HostExtentArena(label={self.label!r}, capacity={self.capacity_bytes}, "
      f"used={self.used_bytes()}, runs={len(self._free)}, "
      f"frag={self.fragmentation():.2f})"
    )


def align_up(value: int, align: int) -> int:
  """向上对齐到 ``align`` 的整数倍（``align`` 必须是 2 的幂）。"""
  return (value + align - 1) & ~(align - 1)


class TokenBucket:
  """按字节限速的令牌桶（方案 P3 的 ``TierQoS``）。

  端侧换出/回填和前台请求抢同一条总线，所以传输必须有预算：调用方先 ``take(nbytes)``，
  拿不到就让路（本轮先放弃这次搬运/换出），而不是把前台挤到 jank。``clock`` 可注入，
  测试因此是确定性的。
  """

  def __init__(
    self,
    bytes_per_s: float,
    burst_bytes: float | None = None,
    *,
    clock=None,
  ) -> None:
    if bytes_per_s <= 0:
      raise ValueError("TokenBucket 需要正的字节速率")
    self.bytes_per_s = float(bytes_per_s)
    self.burst_bytes = float(burst_bytes if burst_bytes is not None else bytes_per_s)
    self._clock = clock or time.monotonic
    self._last = self._clock()
    self._tokens = self.burst_bytes
    self.granted = 0
    self.denied = 0

  def _refill(self) -> None:
    now = self._clock()
    elapsed = max(now - self._last, 0.0)
    self._last = now
    self._tokens = min(self.burst_bytes, self._tokens + elapsed * self.bytes_per_s)

  @property
  def tokens(self) -> float:
    self._refill()
    return self._tokens

  def take(self, nbytes: int) -> bool:
    """请求 ``nbytes`` 的预算；拿到返回 True（并扣掉），否则 False（不扣）。"""
    if nbytes <= 0:
      return True
    self._refill()
    if self._tokens >= nbytes:
      self._tokens -= nbytes
      self.granted += 1
      return True
    self.denied += 1
    return False


@dataclass(frozen=True)
class Extent:
  """A reserved byte range inside a [`HostExtentArena`]."""

  offset: int
  nbytes: int
  extent_id: int = 0


@dataclass(frozen=True)
class ExtentRef:
  """记录在某个 segment 里的位置（flash 侧；host 侧用 [`Extent`]）。"""

  segment: str
  offset: int
  nbytes: int
  generation: int = 0


@dataclass
class FlashStats:
  records: int = 0
  bytes_written: int = 0
  objects: int = 0
  rebuilt: int = 0
  dropped_tail_bytes: int = 0
  crc_errors: int = 0
  overwrites: int = 0


def encode_record(
  meta: TierRecord, payload: bytes, *, seq: int = 0, crc: int | None = None
) -> bytes:
  """把 (元数据, payload) 编码成一条完整记录（头 + 页哈希 + crc + payload）。"""
  if len(payload) != meta.nbytes:
    raise ValueError(f"payload 长度 {len(payload)} != nbytes {meta.nbytes}")
  hashes = b"".join(_HASH.pack(h) for h in meta.page_hashes)
  header = _HEADER.pack(
    MAGIC,
    VERSION,
    meta.kind,
    meta.quant,
    meta.page_size,
    0,
    meta.model_tag,
    meta.token_first,
    meta.token_len,
    len(meta.page_hashes),
    meta.nbytes,
    meta.key,
    seq,
  )
  checksum = zlib.crc32(header + hashes + payload) if crc is None else crc
  return header + hashes + _CRC.pack(checksum) + payload


def decode_record(buf: bytes, *, verify: bool = True) -> tuple[TierRecord, bytes, int]:
  """解出一条记录：返回 ``(meta, payload, consumed_bytes)``。

  ``verify=True`` 时校验 magic/version/crc；任何不一致都抛 `ValueError`（调用方按
  「尾巴坏了」处理，而不是当成有效记录）。
  """
  if len(buf) < _HEADER.size:
    raise ValueError("short header")
  fields = dict(zip(_HEADER_FIELDS, _HEADER.unpack_from(buf, 0), strict=True))
  if fields["magic"] != MAGIC:
    raise ValueError(f"bad magic {fields['magic']!r}")
  if fields["version"] != VERSION:
    raise ValueError(f"bad version {fields['version']}")
  n_pages = fields["n_pages"]
  nbytes = fields["nbytes"]
  hashes_at = _HEADER.size
  crc_at = hashes_at + n_pages * _HASH.size
  payload_at = crc_at + _CRC.size
  total = payload_at + nbytes
  if len(buf) < total:
    raise ValueError(f"short record: need {total}, have {len(buf)}")
  page_hashes = tuple(_HASH.unpack_from(buf, hashes_at + i * _HASH.size)[0] for i in range(n_pages))
  payload = bytes(buf[payload_at:total])
  if verify:
    stored_crc = _CRC.unpack_from(buf, crc_at)[0]
    actual = zlib.crc32(buf[:crc_at] + payload)
    if stored_crc != actual:
      raise ValueError(f"crc mismatch: stored {stored_crc}, computed {actual}")
  meta = TierRecord(
    key=fields["key"],
    kind=fields["kind"],
    quant=fields["quant"],
    page_size=fields["page_size"],
    model_tag=fields["model_tag"],
    token_first=fields["token_first"],
    token_len=fields["token_len"],
    nbytes=nbytes,
    page_hashes=page_hashes,
    segment_seq=fields["segment_seq"],
  )
  return meta, payload, total


class FlashExtentStore:
  """顺序追加的 segment 集合 + 按 key 的目录（可重启重建）。"""

  def __init__(
    self,
    root: str | os.PathLike,
    *,
    segment_bytes: int = 256 << 20,
    fsync: str = "batch",
  ) -> None:
    if fsync not in ("off", "batch", "always"):
      raise ValueError(f"未知 fsync 策略 {fsync!r}（可选 off/batch/always）")
    self.root = Path(root)
    self.root.mkdir(parents=True, exist_ok=True)
    self.segment_bytes = int(segment_bytes)
    self.fsync = fsync
    self.index: dict[int, ExtentRef] = {}
    self.stats = FlashStats()
    self._seq = 0
    self._fd: int | None = None
    self._offset = 0
    self._dirty = False

  # ------------------------------------------------------------- segments
  def _segment_path(self, seq: int) -> Path:
    return self.root / f"segment_{seq:04d}.bin"

  def _open_for_append(self) -> int:
    if self._fd is not None:
      return self._fd
    seq = self._seq
    while self._segment_path(seq).exists():
      seq += 1
    self._seq = seq
    path = self._segment_path(seq)
    self._fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
    self._offset = os.path.getsize(path)
    return self._fd

  def _rotate_if_full(self, upcoming: int) -> None:
    if self._offset and self._offset + upcoming > self.segment_bytes:
      self.flush()
      if self._fd is not None:
        os.close(self._fd)
        self._fd = None
      self._seq += 1
      self._offset = 0

  def flush(self) -> None:
    if self._fd is not None and self._dirty:
      os.fdatasync(self._fd)
      self._dirty = False

  def close(self) -> None:
    self.flush()
    if self._fd is not None:
      os.close(self._fd)
      self._fd = None

  # ------------------------------------------------------------- writing
  def append(self, meta: TierRecord, payload: bytes) -> ExtentRef:
    """追加一条记录；返回它的位置。写完即可被 `read(ref)` 读回。"""
    blob = encode_record(meta, payload)
    self._rotate_if_full(len(blob))
    fd = self._open_for_append()
    written = os.write(fd, blob)
    if written != len(blob):
      raise OSError(f"short write: {written} != {len(blob)}")
    ref = ExtentRef(
      segment=self._segment_path(self._seq).name, offset=self._offset, nbytes=len(blob)
    )
    self._offset += len(blob)
    self._dirty = True
    if self.fsync == "always":
      self.flush()

    if meta.key in self.index:
      # 同 key 重写：旧记录留在文件里（append-only），目录改指向新位置。
      self.stats.overwrites += 1
    else:
      self.stats.objects += 1
    self.index[meta.key] = ref
    self.stats.records += 1
    self.stats.bytes_written += len(blob)
    return ref

  # ------------------------------------------------------------- reading
  def read(self, ref: ExtentRef) -> tuple[TierRecord, bytes]:
    path = self.root / ref.segment
    with path.open("rb") as handle:
      handle.seek(ref.offset)
      buf = handle.read(ref.nbytes)
    meta, payload, _ = decode_record(buf, verify=True)
    return meta, payload

  def contains(self, key: int) -> bool:
    return key in self.index

  def batch_exists(self, keys: list[int]) -> int:
    """HiCache 语义：从 ``keys[0]`` 起**连续**存在的记录数（遇到第一个缺口就停）。

    前缀命中不能跳过缺页：中间少一条，后面的就不能算可用。
    """
    count = 0
    for key in keys:
      if key not in self.index:
        break
      count += 1
    return count

  def remove(self, key: int) -> bool:
    return self.index.pop(key, None) is not None

  # ------------------------------------------------------------- rebuild
  def scan_rebuild(self) -> dict[int, ExtentRef]:
    """扫描所有 segment，重建目录；把撕裂/坏 crc 的尾巴截断。

    crc 覆盖头 + 页哈希 + payload，所以坏记录不会进目录；截断保证下次 append 从干净位置开始。
    """
    self.flush()
    index: dict[int, ExtentRef] = {}
    objects = 0
    dropped = 0
    crc_errors = 0
    seqs = sorted(int(p.stem.split("_")[1]) for p in self.root.glob("segment_*.bin"))
    for seq in seqs:
      path = self._segment_path(seq)
      size = os.path.getsize(path)
      with path.open("rb") as handle:
        offset = 0
        good_end = 0
        while offset < size:
          handle.seek(offset)
          head = handle.read(_HEADER.size)
          if len(head) < _HEADER.size:
            break
          fields = dict(zip(_HEADER_FIELDS, _HEADER.unpack(head), strict=True))
          if fields["magic"] != MAGIC or fields["version"] != VERSION:
            break
          total = (
            _HEADER.size + fields["n_pages"] * _HASH.size + _CRC.size + fields["nbytes"]
          )
          if offset + total > size:
            break
          handle.seek(offset)
          buf = handle.read(total)
          try:
            meta, _payload, _ = decode_record(buf, verify=True)
          except ValueError:
            crc_errors += 1
            break
          index[meta.key] = ExtentRef(
            segment=path.name,
            offset=offset,
            nbytes=total,
            generation=fields["segment_seq"],
          )
          objects += 1
          offset += total
          good_end = offset
      if good_end < size:
        dropped += size - good_end
        with path.open("r+b") as truncate_handle:
          truncate_handle.truncate(good_end)
    self.index = index
    self.stats.objects = objects
    self.stats.rebuilt = objects
    self.stats.dropped_tail_bytes = dropped
    self.stats.crc_errors = crc_errors
    self.stats.records = objects
    self._seq = (max(seqs) + 1) if seqs else 0
    self._fd = None
    self._offset = 0
    return index

  # ------------------------------------------------------------- info
  def total_bytes(self) -> int:
    return sum(p.stat().st_size for p in self.root.glob("segment_*.bin"))

  def __enter__(self) -> FlashExtentStore:
    return self

  def __exit__(self, *exc) -> None:
    self.close()


__all__ = [
  "KIND_KV_RUN",
  "KIND_STATE_SNAP",
  "MAGIC",
  "QUANT_BF16",
  "QUANT_FP16",
  "QUANT_FP32",
  "QUANT_INT4",
  "QUANT_INT8",
  "VERSION",
  "Extent",
  "ExtentRef",
  "FlashExtentStore",
  "FlashStats",
  "HostExtentArena",
  "TierRecord",
  "TokenBucket",
  "align_up",
  "decode_record",
  "encode_record",
]
