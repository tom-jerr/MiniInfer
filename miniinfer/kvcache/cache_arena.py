"""TokenSpeed-style unified byte CacheArena with LCM parent-block strided views.

Architecture:
  1. Logical layer (`CacheGroupSpec`):
     - `history` + `full_history`   -> C++ `AttnKind.Full` (Full KV / MLA)
     - `history` + `sliding_window` -> C++ `AttnKind.SlidingWindow` (SWA, with optional `replayable`)
     - `state`   + `full_history`   -> C++ `AttnKind.MambaState` (GDN/Mamba recurrent + conv checkpoints)
  2. Physical layer (`CacheMemoryPlan` + `CacheArena`):
     - Computes `lcm_block_bytes = lcm(group_block_bytes)` and `slots_per_parent = lcm // group_bytes`.
     - Allocates ONE contiguous GPU `torch.zeros(total_bytes, dtype=torch.uint8)`.
     - Exposes every layer's `(k, v)` or `(conv, recurrent)` as zero-copy strided views onto that buffer,
       matching C++ `Coordinator` block id encoding:
         `id = (lcm_block_id - 1) * slots_per_parent + slot + 1` (id=0 sits in sentinel parent 0).
     - `zero_blocks(group_idx, fresh_block_ids)` zeroes newly bound slots before group reuse.
  3. Execution binding (`bind_cache_groups`):
     - Binds each attention layer to its `group_id` / `group_index` and checks SWA visibility <= retention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import triton
import triton.language as tl

from miniinfer.utils import get_logger

logger = get_logger(__name__)

Retention = Literal["full_history", "sliding_window"]
Family = Literal["history", "state"]

_ALIGN_BYTES = 256


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
  return ((n + align - 1) // align) * align


@dataclass(frozen=True)
class CacheGroupSpec:
  """Declarative logical + physical geometry for one cache group."""

  group_id: str
  family: Family
  retention: Retention
  layer_ids: tuple[int, ...]
  # History-family fields (Full KV / SWA)
  rows_per_page: int | None = None
  entry_stride_tokens: int = 1
  sliding_window_tokens: int | None = None
  replayable: bool = False
  num_kv_heads: int = 0
  head_dim: int = 0
  kv_dtype: torch.dtype = torch.float16
  # State-family fields (Mamba / GDN / KDA checkpoints)
  checkpoint_granularity: int | None = None
  num_value_heads: int = 0
  key_head_dim: int = 0
  value_head_dim: int = 0
  conv_dim: int = 0
  conv_kernel: int = 0
  recurrent_dtype: torch.dtype = torch.float32
  conv_dtype: torch.dtype = torch.bfloat16

  def __post_init__(self) -> None:
    if not self.layer_ids:
      raise ValueError(f"CacheGroupSpec({self.group_id!r}): layer_ids must be non-empty")
    if self.family == "state":
      if self.checkpoint_granularity is None or self.checkpoint_granularity <= 0:
        raise ValueError(f"state group {self.group_id!r} requires checkpoint_granularity > 0")
      if self.rows_per_page is not None:
        raise ValueError(f"state group {self.group_id!r} cannot set rows_per_page")
      if self.retention != "full_history":
        raise ValueError(f"state group {self.group_id!r} must use retention='full_history'")
    elif self.family == "history":
      if self.rows_per_page is None or self.rows_per_page <= 0:
        raise ValueError(f"history group {self.group_id!r} requires rows_per_page > 0")
      if self.checkpoint_granularity is not None:
        raise ValueError(f"history group {self.group_id!r} cannot set checkpoint_granularity")
      if self.retention == "sliding_window":
        if self.sliding_window_tokens is None or self.sliding_window_tokens <= 0:
          raise ValueError(
            f"sliding_window group {self.group_id!r} requires sliding_window_tokens > 0"
          )
    else:
      raise ValueError(f"Unknown family: {self.family!r}")

  @property
  def block_granularity(self) -> int:
    if self.family == "state":
      assert self.checkpoint_granularity is not None
      return int(self.checkpoint_granularity)
    assert self.rows_per_page is not None
    return int(self.rows_per_page) * int(self.entry_stride_tokens)

  @property
  def page_size(self) -> int:
    if self.family != "history" or self.rows_per_page is None:
      raise ValueError(f"group {self.group_id!r} has no page_size (family={self.family})")
    return int(self.rows_per_page)

  def block_bytes(self) -> int:
    """Byte size of one block of this group across all its layers (256B-aligned)."""
    n_layers = len(self.layer_ids)
    if self.family == "history":
      assert self.rows_per_page is not None
      per_plane = self.rows_per_page * self.num_kv_heads * self.head_dim * self.kv_dtype.itemsize
      return _align_up(n_layers * 2 * per_plane)
    rec_bytes = (
      self.num_value_heads * self.key_head_dim * self.value_head_dim * self.recurrent_dtype.itemsize
    )
    conv_bytes = self.conv_dim * self.conv_kernel * self.conv_dtype.itemsize
    return _align_up(n_layers * (_align_up(rec_bytes, 16) + _align_up(conv_bytes, 16)))


@dataclass(frozen=True)
class GroupMemoryLayout:
  group_index: int
  spec: CacheGroupSpec
  slot_bytes: int
  slots_per_parent: int
  num_slots: (
    int  # total addressable ids including sentinel 0 (= num_lcm_blocks * slots_per_parent + 1)
  )
  base_offset_bytes: int  # = lcm_block_bytes - slot_bytes


@dataclass(frozen=True)
class CacheMemoryPlan:
  """LCM parent-block memory layout shared by every CacheGroupSpec."""

  groups: tuple[GroupMemoryLayout, ...]
  lcm_block_bytes: int
  num_lcm_blocks: int
  total_bytes: int

  @classmethod
  def from_specs(cls, specs: Sequence[CacheGroupSpec], arena_bytes: int) -> "CacheMemoryPlan":
    if not specs:
      raise ValueError("CacheMemoryPlan requires at least one CacheGroupSpec")
    block_sizes = [s.block_bytes() for s in specs]
    lcm_bytes = math.lcm(*block_sizes)
    # Reserve parent 0 as sentinel; usable parents are 1..num_lcm_blocks.
    total_parents = int(arena_bytes) // lcm_bytes
    if total_parents < 2:
      raise ValueError(
        f"arena_bytes={arena_bytes} too small for lcm_block_bytes={lcm_bytes} (need >= 2 parents)"
      )
    num_lcm_blocks = total_parents - 1
    groups: list[GroupMemoryLayout] = []
    for idx, (spec, b_bytes) in enumerate(zip(specs, block_sizes)):
      packing = lcm_bytes // b_bytes
      groups.append(
        GroupMemoryLayout(
          group_index=idx,
          spec=spec,
          slot_bytes=b_bytes,
          slots_per_parent=packing,
          num_slots=num_lcm_blocks * packing + 1,
          base_offset_bytes=lcm_bytes - b_bytes,
        )
      )
    return cls(
      groups=tuple(groups),
      lcm_block_bytes=lcm_bytes,
      num_lcm_blocks=num_lcm_blocks,
      total_bytes=(num_lcm_blocks + 1) * lcm_bytes,
    )

  def to_scheduler_group_configs(self, native_mod: Any) -> list[Any]:
    out = []
    for g in self.groups:
      cfg = native_mod.CacheGroupConfig()
      if g.spec.family == "state":
        cfg.kind = native_mod.AttnKind.MambaState
      elif g.spec.retention == "sliding_window":
        cfg.kind = native_mod.AttnKind.SlidingWindow
        cfg.sliding_window_tokens = int(g.spec.sliding_window_tokens or 0)
        cfg.replayable = bool(g.spec.replayable)
      else:
        cfg.kind = native_mod.AttnKind.Full
      cfg.block_granularity = g.spec.block_granularity
      cfg.slots_per_parent = g.slots_per_parent
      out.append(cfg)
    return out


# ---------------- Triton kernels for strided arena store & zero ----------------


@triton.jit
def _store_kv_arena_kernel(
  k_src_ptr,
  v_src_ptr,
  k_dst_ptr,
  v_dst_ptr,
  loc_ptr,
  src_row_stride,
  page_stride_elems,
  row_elems: tl.constexpr,
  page_size: tl.constexpr,
  BLOCK_SIZE: tl.constexpr,
):
  tok_idx = tl.program_id(0)
  loc = tl.load(loc_ptr + tok_idx)
  page_id = loc // page_size
  in_page = loc - page_id * page_size
  dst_base = page_id * page_stride_elems + in_page * row_elems
  src_base = tok_idx * src_row_stride

  offs = tl.arange(0, BLOCK_SIZE)
  mask = offs < row_elems
  k_vals = tl.load(k_src_ptr + src_base + offs, mask=mask)
  v_vals = tl.load(v_src_ptr + src_base + offs, mask=mask)
  tl.store(k_dst_ptr + dst_base + offs, k_vals, mask=mask)
  tl.store(v_dst_ptr + dst_base + offs, v_vals, mask=mask)


@triton.jit
def _zero_arena_slots_kernel(
  buf_ptr,
  slot_ids_ptr,
  base_offset: tl.constexpr,
  slot_bytes: tl.constexpr,
  BLOCK_BYTES: tl.constexpr,
):
  slot_idx = tl.program_id(0)
  chunk_idx = tl.program_id(1)
  sid = tl.load(slot_ids_ptr + slot_idx).to(tl.int64)
  start = base_offset + sid * slot_bytes + chunk_idx * BLOCK_BYTES
  offs = tl.arange(0, BLOCK_BYTES)
  mask = (chunk_idx * BLOCK_BYTES + offs) < slot_bytes
  tl.store(buf_ptr + start + offs, tl.zeros((BLOCK_BYTES,), dtype=tl.uint8), mask=mask)


class CacheArena:
  """Single contiguous `uint8` GPU buffer exposing per-group strided views."""

  def __init__(self, plan: CacheMemoryPlan, device: str = "cuda") -> None:
    self.plan = plan
    self.device = torch.device(device)
    self.buffer = torch.zeros(plan.total_bytes, dtype=torch.uint8, device=self.device)

    self._kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    self._state_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    self._history_group_by_layer: dict[int, tuple[int, str]] = {}
    self._state_group_by_layer: dict[int, tuple[int, str]] = {}
    self._group_by_id: dict[str, GroupMemoryLayout] = {g.spec.group_id: g for g in plan.groups}

    for g in plan.groups:
      self._build_group_views(g)

    # Compatibility fields for FlashInferBackend / CudaGraphRunner (CacheArena is the sole KV+State store).
    hist_groups = [g for g in plan.groups if g.spec.family == "history"]
    self.storage = self
    self.page_size = hist_groups[0].spec.page_size if hist_groups else 16
    self.kv_dtype = hist_groups[0].spec.kv_dtype if hist_groups else torch.float16
    self.dtype = self.kv_dtype
    self.kv_scale = 1.0
    self.int8_kv = False
    self.num_layers = len(self._kv_by_layer)
    self.size = hist_groups[0].spec.page_size * (hist_groups[0].num_slots - 1) if hist_groups else 0

  def _build_group_views(self, g: GroupMemoryLayout) -> None:
    spec = g.spec
    if spec.family == "history":
      assert spec.rows_per_page is not None
      itemsize = spec.kv_dtype.itemsize
      if g.slot_bytes % itemsize != 0 or g.base_offset_bytes % itemsize != 0:
        raise ValueError(f"Group {spec.group_id!r} offsets not aligned to {spec.kv_dtype}")
      typed = self.buffer.view(spec.kv_dtype)
      slot_stride_elems = g.slot_bytes // itemsize
      row_elems = spec.num_kv_heads * spec.head_dim
      plane_elems = spec.rows_per_page * row_elems
      base_elems = g.base_offset_bytes // itemsize
      shape = (g.num_slots, spec.rows_per_page, spec.num_kv_heads, spec.head_dim)
      stride = (slot_stride_elems, row_elems, spec.head_dim, 1)

      for local_idx, layer_id in enumerate(spec.layer_ids):
        k_off = base_elems + (2 * local_idx) * plane_elems
        v_off = base_elems + (2 * local_idx + 1) * plane_elems
        k_view = torch.as_strided(typed, shape, stride, k_off)
        v_view = torch.as_strided(typed, shape, stride, v_off)
        self._kv_by_layer[layer_id] = (k_view, v_view)
        self._history_group_by_layer[layer_id] = (g.group_index, spec.group_id)
    else:
      rec_item = spec.recurrent_dtype.itemsize
      conv_item = spec.conv_dtype.itemsize
      typed_rec = self.buffer.view(spec.recurrent_dtype)
      typed_conv = self.buffer.view(spec.conv_dtype)
      rec_plane_bytes = _align_up(
        spec.num_value_heads * spec.key_head_dim * spec.value_head_dim * rec_item, 16
      )
      conv_plane_bytes = _align_up(spec.conv_dim * spec.conv_kernel * conv_item, 16)
      layer_span_bytes = rec_plane_bytes + conv_plane_bytes

      rec_shape = (g.num_slots, spec.num_value_heads, spec.key_head_dim, spec.value_head_dim)
      rec_stride = (
        g.slot_bytes // rec_item,
        spec.key_head_dim * spec.value_head_dim,
        spec.value_head_dim,
        1,
      )
      conv_shape = (g.num_slots, spec.conv_dim, spec.conv_kernel)
      conv_stride = (g.slot_bytes // conv_item, spec.conv_kernel, 1)

      for local_idx, layer_id in enumerate(spec.layer_ids):
        layer_off = g.base_offset_bytes + local_idx * layer_span_bytes
        rec_view = torch.as_strided(typed_rec, rec_shape, rec_stride, layer_off // rec_item)
        conv_view = torch.as_strided(
          typed_conv, conv_shape, conv_stride, (layer_off + rec_plane_bytes) // conv_item
        )
        self._state_by_layer[layer_id] = (conv_view, rec_view)
        self._state_group_by_layer[layer_id] = (g.group_index, spec.group_id)

  def history_group_by_layer(self) -> dict[int, tuple[int, str]]:
    return dict(self._history_group_by_layer)

  def state_group_by_layer(self) -> dict[int, tuple[int, str]]:
    return dict(self._state_group_by_layer)

  def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    return self._kv_by_layer[layer_id]

  def get_state_buffers(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns `(conv_view, recurrent_view)` for a state-family layer."""
    return self._state_by_layer[layer_id]

  def set_kv_buffer(
    self,
    layer_id: int,
    loc: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    *,
    loc_is_physical: bool = False,
  ) -> None:
    k_dst, v_dst = self._kv_by_layer[layer_id]
    n_tokens = int(loc.numel())
    if n_tokens == 0:
      return
    page_size = int(k_dst.shape[1])
    if k_dst.is_cuda:
      k_src = cache_k.contiguous().view(n_tokens, -1)
      v_src = cache_v.contiguous().view(n_tokens, -1)
      row_elems = int(k_src.shape[1])
      block_size = triton.next_power_of_2(row_elems)
      _store_kv_arena_kernel[(n_tokens,)](
        k_src,
        v_src,
        k_dst,
        v_dst,
        loc,
        k_src.stride(0),
        k_dst.stride(0),
        row_elems=row_elems,
        page_size=page_size,
        BLOCK_SIZE=block_size,
      )
    else:
      page_ids = loc // page_size
      in_page = loc % page_size
      k_dst[page_ids, in_page] = cache_k
      v_dst[page_ids, in_page] = cache_v

  def zero_blocks(self, group_index: int, fresh_block_ids: Sequence[int] | torch.Tensor) -> None:
    """Zeroes newly allocated slot ranges for `group_index` before reuse across groups."""
    if isinstance(fresh_block_ids, torch.Tensor):
      n = int(fresh_block_ids.numel())
      if n == 0:
        return
      ids_t = fresh_block_ids.to(device=self.device, dtype=torch.int32, non_blocking=True)
    else:
      if not fresh_block_ids:
        return
      ids_t = torch.as_tensor(fresh_block_ids, dtype=torch.int32).to(
        device=self.device, non_blocking=True
      )
      n = int(ids_t.numel())

    g = self.plan.groups[group_index]
    if self.device.type == "cuda":
      block_bytes = 4096
      n_chunks = (g.slot_bytes + block_bytes - 1) // block_bytes
      _zero_arena_slots_kernel[(n, n_chunks)](
        self.buffer,
        ids_t,
        base_offset=g.base_offset_bytes,
        slot_bytes=g.slot_bytes,
        BLOCK_BYTES=block_bytes,
      )
    else:
      for sid in ids_t.tolist():
        start = g.base_offset_bytes + int(sid) * g.slot_bytes
        self.buffer[start : start + g.slot_bytes].zero_()

  def translate_locs(self, locs: torch.Tensor) -> torch.Tensor:
    return locs

  def clear(self) -> None:
    self.buffer.zero_()

  def get_kv_scales(self, layer_id: int):
    return None, None


def bind_cache_groups(model: Any, arena: CacheArena) -> int:
  """Bind every `AttentionImpl` in `model` to its planned cache group and validate SWA windows."""
  from miniinfer.layers.attention import AttentionImpl

  hist_by_layer = arena.history_group_by_layer()
  specs_by_id = {g.spec.group_id: g.spec for g in arena.plan.groups}
  bound = 0
  for name, module in model.named_modules():
    if not isinstance(module, AttentionImpl):
      continue
    entry = hist_by_layer.get(module.layer_id)
    if entry is None:
      raise ValueError(
        f"{type(model).__name__}: attention layer {name!r} (layer_id={module.layer_id}) "
        f"has no history cache group in CacheArena (planned: {sorted(hist_by_layer)})"
      )
    group_idx, group_id = entry
    spec = specs_by_id[group_id]
    if spec.retention == "sliding_window":
      window_left = int(getattr(module, "sliding_window_size", -1))
      retained = int(spec.sliding_window_tokens or 0)
      if window_left < 0:
        raise ValueError(
          f"{type(model).__name__}: full-visibility layer {name!r} cannot bind to "
          f"sliding_window group {group_id!r} (retained={retained})"
        )
      if window_left + 1 > retained:
        raise ValueError(
          f"{type(model).__name__}: layer {name!r} sliding_window_size={window_left} "
          f"exceeds group {group_id!r} sliding_window_tokens={retained}"
        )
    module.bind_cache_group(group_id, group_idx)
    bound += 1
  return bound
