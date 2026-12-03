import os
from enum import Enum
from typing import List, Optional

import numpy as np
import torch
import triton
import triton.language as tl

from kernels import store_kv_cache
from kernels.ops import quantize_kv_int8, store_kv_cache_int8
from miniinfer.utils import get_logger

from .interface import IKVCacheStorage, IRequestPool, ITokenAllocator

logger = get_logger(__name__)
GB = 1024 * 1024 * 1024


def next_power_of_2(n: int):
  return 1 << (n - 1).bit_length() if n > 0 else 1


class MHAKVCacheStorage(IKVCacheStorage):
  def __init__(
    self,
    size: int,
    page_size: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: str,
    kv_dtype: torch.dtype | None = None,
    kv_scale: float = 1.0,
    kv_views: list | None = None,
  ):
    self.size = size
    self.page_size = page_size
    self.num_layers = num_layers
    self.device = device
    # 存储 dtype 可以与模型 dtype 不同：fp8（e4m3）时写入前做 `k / scale` 量化，
    # attention 侧由 flashinfer 的 k_scale/v_scale 反量化（见 flashinfer_backend）。
    self.kv_dtype = kv_dtype if kv_dtype is not None else dtype
    self.kv_scale = float(kv_scale)
    #: int8 KV：K/V 存 int8，另配 fp32 [slots, kv_heads] 的 absmax scale 平面（store 内核写）。
    #: flashinfer 的 per-tensor k_scale/v_scale 与它语义不同，所以 attention 走 MiniInfer
    #: 自己的 `attention_kv_int8(_extend)`（见 attention_backend/int8_backend.py）。
    self.int8_kv = self.kv_dtype == torch.int8
    #: 虚拟页号 -> 物理页号（None = 恒等映射，零开销；统一池页搬迁时才建）
    self.page_map: torch.Tensor | None = None
    if (
      self.kv_dtype.itemsize != 2
      and os.environ.get("MINIINFER_KV_LAYOUT", "page_major").strip().lower() == "page_major"
    ):
      # 量化 KV 的 store 未做 stride 化（int8 还多一张 scale 平面）⇒ 退回层主序。
      logger.info("量化 KV(%s) 不支持页主序，本次使用 layer_major 布局", self.kv_dtype)
    if self.kv_dtype.itemsize == 1 and (num_heads * head_dim) % 16 != 0:
      # flashinfer 的 paged KV 按 16 字节向量化读，行字节数不整除会读越界。
      raise ValueError(
        f"量化 KV（{self.kv_dtype}）要求每行字节数是 16 的倍数："
        f"num_heads({num_heads}) * head_dim({head_dim}) = {num_heads * head_dim} 字节"
      )

    # 分配 K, V buffer
    # Shape: [max_tokens + 1, num_heads, head_dim]  (位置0保留)
    if kv_views is not None:
      # 统一池：K/V 张量是那条 `uint8` 缓冲区低端区域的视图（本类不再自己分配）
      if len(kv_views) != num_layers:
        raise ValueError(f"kv_views 层数 {len(kv_views)} != num_layers {num_layers}")
      self.k_buffer = [pair[0] for pair in kv_views]
      self.v_buffer = [pair[1] for pair in kv_views]
      row_elems = num_heads * head_dim
      stride0 = 2 * num_layers * row_elems
      if self.k_buffer[0].stride(0) == stride0 and self.kv_dtype.itemsize == 2:
        # Unified views share a compact span too. Preserve a flat envelope
        # view so tier copies and placement do not fall back to per-layer IO.
        first = self.k_buffer[0]
        self._flat = torch.as_strided(first, (first.shape[0] * stride0,), (1,))
      if self.int8_kv:
        raise ValueError(
          "统一池的 KV 视图没有 int8 的 scale 平面：int8 KV 必须用独立池"
          "（LLMEngine._init_unified_hybrid_pool 会自动回落）"
        )
    elif self.int8_kv:
      # int8 KV：K/V 存 int8，每个 (slot, kv_head) 行另配一个 fp32 absmax scale
      # （store 内核写入时算）。scale=0 的空行反量化成 0（不会成 NaN），zeros 初始化安全。
      rows = size + self.page_size
      self.k_buffer = [
        torch.zeros((rows, num_heads, head_dim), dtype=torch.int8, device=device)
        for _ in range(num_layers)
      ]
      self.v_buffer = [
        torch.zeros((rows, num_heads, head_dim), dtype=torch.int8, device=device)
        for _ in range(num_layers)
      ]
      self.k_scales = [
        torch.zeros((rows, num_heads), dtype=torch.float32, device=device)
        for _ in range(num_layers)
      ]
      self.v_scales = [
        torch.zeros((rows, num_heads), dtype=torch.float32, device=device)
        for _ in range(num_layers)
      ]
    elif (
      os.environ.get("MINIINFER_KV_LAYOUT", "page_major").strip().lower() == "page_major"
      and self.kv_dtype.itemsize == 2
    ):
      # 页主序：一个 token 的 2L 行连续（层在 token 内交织），页 = ps*2L*row 紧凑 envelope。
      # 与统一池同布局（`UnifiedMemoryPool.kv_page_major_views`），store 内核按张量 stride 寻址。
      rows = size + self.page_size
      row_elems = num_heads * head_dim
      stride0 = 2 * num_layers * row_elems
      self._flat = torch.zeros(rows * stride0, dtype=self.kv_dtype, device=device)
      self.k_buffer = [
        torch.as_strided(
          self._flat, (rows, num_heads, head_dim), (stride0, head_dim, 1), l * row_elems
        )
        for l in range(num_layers)
      ]
      self.v_buffer = [
        torch.as_strided(
          self._flat,
          (rows, num_heads, head_dim),
          (stride0, head_dim, 1),
          (l + num_layers) * row_elems,
        )
        for l in range(num_layers)
      ]
    else:
      self.k_buffer = [
        torch.zeros(
          (size + self.page_size, num_heads, head_dim), dtype=self.kv_dtype, device=device
        )
        for _ in range(num_layers)
      ]
      self.v_buffer = [
        torch.zeros(
          (size + self.page_size, num_heads, head_dim), dtype=self.kv_dtype, device=device
        )
        for _ in range(num_layers)
      ]

  def get_kv_buffer(self, layer_id: int):
    return self.k_buffer[layer_id], self.v_buffer[layer_id]

  def get_kv_scales(self, layer_id: int):
    """int8 KV 的 per-(slot, kv_head) fp32 absmax scale；非 int8 存储返回 None。"""
    if not self.int8_kv:
      return None
    return self.k_scales[layer_id], self.v_scales[layer_id]

  # ---- 虚拟 → 物理页映射（统一池的页搬迁用；默认恒等，零开销）--------------
  def set_page_map(self, page_map: torch.Tensor) -> None:
    """设置 虚拟页号 → 物理页号 的映射（一维 int64；长度 = 页容量）。

    上层（radix/请求）只持有虚拟页号：**注意力 block table 与 KV 写入位置都要先翻译**，
    否则物理搬迁之后会读到别的页（"把虚拟 ID 当物理 ID" 的经典坑）。
    """
    self.page_map = page_map.to(torch.int64)
    # 反向表：物理页 -> 持有它的虚拟页。搬迁要"换锁"（把目标物理页的原所有者换到源页），
    # 否则释放再重发那个虚拟页时会与别的页共享同一物理页 —— 静默数据损坏。
    inv = torch.zeros_like(self.page_map)
    inv[self.page_map] = torch.arange(
      self.page_map.numel(), device=self.page_map.device, dtype=self.page_map.dtype
    )
    self.page_map_inv = inv

  # ---- 页组换出（P2）：页主序下整页是一条紧凑 envelope ----------------------
  def page_is_compact(self) -> bool:
    """页主序时一个 token 的 2L 行连续 ⇒ 一整页在字节上连续、可整体搬迁。"""
    if getattr(self, "_flat", None) is None:
      return False
    row_elems = self.k_buffer[0].shape[1] * self.k_buffer[0].shape[2]
    return self.k_buffer[0].stride(0) == 2 * self.num_layers * row_elems

  def page_envelope_bytes(self) -> int:
    """一页的字节数（``page_size · 2L · row_bytes``）；页主序专属。"""
    if not self.page_is_compact():
      raise RuntimeError("量化 KV / 层主序布局下没有紧凑的页 envelope")
    row_elems = self.k_buffer[0].stride(0)
    return self.page_size * row_elems * self.k_buffer[0].element_size()

  def page_envelope(self, page: int) -> torch.Tensor:
    """第 ``page`` 页的紧凑字节区间（可整体 D2H/H2D）；页主序专属，越界直接报错。"""
    if not self.page_is_compact():
      raise RuntimeError("量化 KV / 层主序布局下没有紧凑的页 envelope")
    elems = self.page_size * self.k_buffer[0].stride(0)
    start = int(page) * elems
    if page < 0 or start + elems > self._flat.numel():
      raise ValueError(
        f"页 {page} 越界（可用页数 {self._flat.numel() // elems - 1}，page 0 是哨兵）"
      )
    return self._flat[start : start + elems]

  def translate_pages(self, pages: torch.Tensor) -> torch.Tensor:
    """把虚拟页号翻译成物理页号；没有映射表时是恒等（返回原张量，零拷贝）。"""
    if self.page_map is None:
      return pages
    safe = pages.long().clamp(min=0)
    mapped = self.page_map[safe].to(pages.dtype)
    return torch.where(pages < 0, pages, mapped)

  def translate_locs(self, locs: torch.Tensor) -> torch.Tensor:
    """把「虚拟 token 位置」翻译成物理位置（页号翻译 + 页内偏移保持）。

    负值是 padding/null 标记（token pool 的未写入行、flashinfer null block），必须原样
    保留：`-1 // page_size` 会算成 -1、`-1 % page_size` 会算成 page_size-1，直接翻译会
    把 padding 变成合法位置 —— 注意力就不 mask 它了。
    """
    if self.page_map is None:
      return locs
    safe = locs.long().clamp(min=0)
    mapped = (self.page_map[safe // self.page_size] * self.page_size + safe % self.page_size).to(
      locs.dtype
    )
    return torch.where(locs < 0, locs, mapped)

  def migrate_pages(self, virtual_pages: torch.Tensor, dst_physical: torch.Tensor) -> None:
    """把给定的**虚拟页**搬到指定的**物理页**：整页复制 K/V，然后更新映射。

    源物理地址由 ``page_map`` 推出（不要假设虚拟=物理：页可能已被搬过多次）。
    调用方必须保证：① 目标物理页空闲；② 源页在设备上已不再被**前向**使用
    （逻辑空闲 ≠ 设备完成）；③ 搬迁与 attention 读在同一 stream 上串行。
    跨流 / overlap 场景必须先加 fence（forward 的完成事件）。
    """
    if self.page_map is None:
      raise RuntimeError("migrate_pages 需要先 set_page_map（否则虚拟=物理，搬了会更乱）")
    virtual = virtual_pages.to(torch.int64)
    src = self.page_map[virtual].clone()
    dst = dst_physical.to(torch.int64)
    rows = torch.arange(self.page_size, device=self.device)
    for layer in range(self.num_layers):
      for cache in (self.k_buffer[layer], self.v_buffer[layer]):
        cache[dst[:, None] * self.page_size + rows] = cache[src[:, None] * self.page_size + rows]
    # 映射保持为置换：目标物理页原来的所有者（必是空闲虚拟页）换到源物理页上
    prev_owner = self.page_map_inv[dst].clone()
    self.page_map[virtual] = dst
    self.page_map_inv[dst] = virtual
    self.page_map[prev_owner] = src
    self.page_map_inv[src] = prev_owner

  def set_kv_buffer(
    self,
    layer_id: int,
    loc: torch.Tensor,
    cache_k: torch.Tensor,
    cache_v: torch.Tensor,
    *,
    loc_is_physical: bool = False,
  ):
    if self.page_map is not None and not loc_is_physical:
      loc = self.translate_locs(loc)
    if self.int8_kv:
      if self.k_buffer[layer_id].is_cuda:
        store_kv_cache_int8(
          self.k_buffer[layer_id],
          self.k_scales[layer_id],
          self.v_buffer[layer_id],
          self.v_scales[layer_id],
          loc,
          cache_k,
          cache_v,
        )
      else:
        # CPU 兜底（单测）：与 CUDA 内核同一口径的 torch 参考实现。
        qk, k_scale = quantize_kv_int8(cache_k)
        qv, v_scale = quantize_kv_int8(cache_v)
        self.k_buffer[layer_id][loc] = qk
        self.k_scales[layer_id][loc] = k_scale
        self.v_buffer[layer_id][loc] = qv
        self.v_scales[layer_id][loc] = v_scale
      return
    if cache_k.dtype != self.kv_dtype:
      # 量化写入：存 `k / scale`（flashinfer 读时乘回），scale=1 时退化成一次 cast。
      if self.kv_scale != 1.0:
        cache_k = cache_k / self.kv_scale
        cache_v = cache_v / self.kv_scale
      cache_k = cache_k.to(self.kv_dtype)
      cache_v = cache_v.to(self.kv_dtype)
    if self.k_buffer[layer_id].is_cuda:
      store_kv_cache(
        self.k_buffer[layer_id],
        self.v_buffer[layer_id],
        loc,
        cache_k,
        cache_v,
      )
    else:
      self.k_buffer[layer_id][loc] = cache_k
      self.v_buffer[layer_id][loc] = cache_v

  def get_kv_size_bytes(self) -> int:
    """获取 KV cache 占用的字节数"""
    total_bytes = 0
    for k, v in zip(self.k_buffer, self.v_buffer):
      total_bytes += k.numel() * k.element_size()
      total_bytes += v.numel() * v.element_size()
    if self.int8_kv:
      for k_scale, v_scale in zip(self.k_scales, self.v_scales):
        total_bytes += k_scale.numel() * k_scale.element_size()
        total_bytes += v_scale.numel() * v_scale.element_size()
    return total_bytes


class TokenAllocator(ITokenAllocator):
  def __init__(self, size: int, device: str):
    self.size = size
    self.device = device
    # 位置 0 保留，从 1 开始
    self.free_slots = torch.arange(1, size + 1, dtype=torch.int64, device=device)

  def alloc(self, num_tokens: int) -> Optional[torch.Tensor]:
    if num_tokens > len(self.free_slots):
      return None
    allocated = self.free_slots[:num_tokens]
    self.free_slots = self.free_slots[num_tokens:]
    return allocated

  def free(self, indices: torch.Tensor):
    if indices.numel() > 0:
      self.free_slots = torch.cat([self.free_slots, indices])

  def available_size(self) -> int:
    return len(self.free_slots)

  def alloc_pages_extend(
    self,
    prefix_lens: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
    extend_num_tokens: int,
  ) -> Optional[torch.Tensor]:
    raise NotImplementedError()

  def alloc_pages_decode(
    self,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
  ) -> Optional[torch.Tensor]:
    raise NotImplementedError()


@triton.jit
def alloc_extend_kernel(
  pre_lens_ptr,
  seq_lens_ptr,
  last_loc_ptr,
  free_page_ptr,
  out_indices,
  bs_upper: tl.constexpr,
  page_size: tl.constexpr,
  max_num_extend_tokens: tl.constexpr,
):
  pid = tl.program_id(0)

  load_offset = tl.arange(0, bs_upper)
  seq_lens = tl.load(seq_lens_ptr + load_offset, mask=load_offset <= pid)
  pre_lens = tl.load(pre_lens_ptr + load_offset, mask=load_offset <= pid)
  extend_lens = seq_lens - pre_lens

  seq_len = tl.load(seq_lens_ptr + pid)
  pre_len = tl.load(pre_lens_ptr + pid)
  extend_len = seq_len - pre_len

  sum_extend_lens = tl.sum(extend_lens)
  output_start_loc = sum_extend_lens - extend_len

  num_pages_after = (seq_lens + page_size - 1) // page_size
  num_pages_before = (pre_lens + page_size - 1) // page_size
  num_new_pages = num_pages_after - num_pages_before

  num_page_start_loc_self = (seq_len + page_size - 1) // page_size - (
    pre_len + page_size - 1
  ) // page_size
  sum_num_new_pages = tl.sum(num_new_pages)
  new_page_start_loc = sum_num_new_pages - num_page_start_loc_self

  # Part 1: fill the old partial page
  last_loc = tl.load(last_loc_ptr + pid)
  num_part1 = min(seq_len, (pre_len + page_size - 1) // page_size * page_size) - pre_len
  offset_one_page = tl.arange(0, page_size)
  tl.store(
    out_indices + output_start_loc + offset_one_page,
    last_loc + 1 + offset_one_page,
    mask=offset_one_page < num_part1,
  )
  if pre_len + num_part1 == seq_len:
    return

  # Part 2: fill the new full pages
  num_part2 = seq_len // page_size * page_size - (pre_len + page_size - 1) // page_size * page_size

  offset_many_page = tl.arange(0, max_num_extend_tokens)
  page_start = tl.load(
    free_page_ptr + new_page_start_loc + offset_many_page // page_size,
    mask=offset_many_page < num_part2,
  )
  tl.store(
    out_indices + output_start_loc + num_part1 + offset_many_page,
    page_start * page_size + offset_many_page % page_size,
    mask=offset_many_page < num_part2,
  )
  if pre_len + num_part1 + num_part2 == seq_len:
    return

  # Part 3: fill the new partial page
  num_part3 = seq_len - seq_len // page_size * page_size
  start_loc = tl.load(free_page_ptr + new_page_start_loc + num_page_start_loc_self - 1)
  tl.store(
    out_indices + output_start_loc + num_part1 + num_part2 + offset_one_page,
    start_loc * page_size + offset_one_page,
    mask=offset_one_page < num_part3,
  )


@triton.jit
def alloc_decode_kernel(
  seq_lens_ptr,
  last_loc_ptr,
  free_page_ptr,
  out_indices,
  bs_upper: tl.constexpr,
  page_size: tl.constexpr,
):
  pid = tl.program_id(0)

  load_offset = tl.arange(0, bs_upper)
  # The length handed in is the number of tokens already resident, so the token
  # being scheduled sits at that position and opens a new page exactly when the
  # resident length is a page multiple. Lanes beyond `pid` must look like "no
  # candidate", or they would each contribute a page to the prefix sum below.
  pre_lens = tl.load(seq_lens_ptr + load_offset, mask=load_offset <= pid, other=0)
  seq_lens = tl.where(load_offset <= pid, pre_lens + 1, 0)

  pre_len = tl.load(seq_lens_ptr + pid)
  seq_len = pre_len + 1

  num_pages_after = (seq_lens + page_size - 1) // page_size
  num_pages_before = (pre_lens + page_size - 1) // page_size
  num_new_pages = num_pages_after - num_pages_before

  num_page_start_loc_self = (seq_len + page_size - 1) // page_size - (
    pre_len + page_size - 1
  ) // page_size
  sum_num_new_pages = tl.sum(num_new_pages)
  new_page_start_loc = sum_num_new_pages - num_page_start_loc_self

  if num_page_start_loc_self == 0:
    last_loc = tl.load(last_loc_ptr + pid)
    tl.store(out_indices + pid, last_loc + 1)
  else:
    page = tl.load(free_page_ptr + new_page_start_loc)
    tl.store(out_indices + pid, page * page_size)


def get_num_new_pages(
  seq_lens: torch.Tensor,
  page_size: int,
  prefix_lens: Optional[torch.Tensor] = None,
  decode: bool = False,
) -> torch.Tensor:
  """
  Get the number of new pages for the given prefix and sequence lengths.
  We use cpu tensors to avoid blocking kernel launch.
  """
  cpu_device = torch.device("cpu")
  assert seq_lens.device == cpu_device

  if prefix_lens is None or decode:
    # NOTE: Special case for handling decode. `seq_lens` is the number of tokens
    # already resident (callers increment it after allocating), so the new token
    # starts a fresh page exactly when that resident length is a page multiple.
    assert decode
    return (seq_lens % page_size == 0).int().sum().item()

  assert prefix_lens.device == cpu_device
  num_pages_after = (seq_lens + page_size - 1) // page_size
  num_pages_before = (prefix_lens + page_size - 1) // page_size
  num_new_pages = num_pages_after - num_pages_before
  sum_num_new_pages = torch.sum(num_new_pages).to(torch.int64)
  return sum_num_new_pages.item()


class PagedTokenAllocator(ITokenAllocator):
  def __init__(self, size: int, page_size: int, device: str):
    self.size = size
    self.page_size = page_size
    self.device = device
    self.num_pages = size // page_size
    self.seen_max_num_extend_tokens_next_power_of_2 = 1
    # keep allocator in a usable default state
    self.debug_mode = False
    self.need_sort = False
    self.clear()

  def grow_capacity(self, new_tokens: int) -> int:
    """把新返还的容量加回可分配池（统一池把状态侧让出的字节转给 KV 时用）。

    只**追加**页号：已发出去的页号不变（请求手里、radix 节点里存的下标都还有效）。
    返回实际新增的 token 容量（按页向下取整）。
    """
    extra_pages = int(new_tokens) // self.page_size
    if extra_pages <= 0:
      return 0
    # 页号约定（见 clear()）：0 是哨兵，可用页号是 1..num_pages ⇒ 新页从 num_pages+1 开始，
    # 否则会重发当前最高页号、和已在 free_pages 里的那一页撞车（alloc_extend 的唯一性断言会炸）。
    new_free = torch.arange(
      self.num_pages + 1,
      self.num_pages + 1 + extra_pages,
      device=self.device,
      dtype=self.free_pages.dtype,
    )
    self.num_pages += extra_pages
    self.size += extra_pages * self.page_size
    self.free_pages = torch.cat([self.free_pages, new_free])
    return extra_pages * self.page_size

  def shrink_capacity(self, tokens: int) -> int:
    """Hand the *highest* page ids back (the reverse of [`grow_capacity`]).

    Only unallocated pages can go: the caller drains them first (the unified pool
    gives that byte range to the checkpoint region, whose slots are anchored at
    the buffer's right end). The free list is not sorted — released page ids are
    appended — so this checks that the whole top range really is free and refuses
    otherwise (an honest "no" beats shrinking through a live page).

    Returns the tokens actually removed.
    """
    pages = int(tokens) // self.page_size
    if pages <= 0 or pages >= self.num_pages:
      return 0
    bottom = self.num_pages - pages + 1
    free = self.free_pages
    keep = free < bottom
    removed = int(free.numel() - keep.sum().item())
    if removed != pages:
      return 0
    self.free_pages = free[keep]
    self.num_pages = bottom - 1
    self.size -= pages * self.page_size
    return pages * self.page_size

  def alloc(self, need_size: int):
    # page-aligned allocation, returning contiguous indices of pages
    assert need_size % self.page_size == 0, "The allocation size should be page-aligned"

    num_pages = need_size // self.page_size
    if num_pages > len(self.free_pages):
      return None

    out_pages = self.free_pages[:num_pages]
    self.free_pages = self.free_pages[num_pages:]

    out_indices = (
      out_pages[:, None] * self.page_size + torch.arange(self.page_size, device=self.device)
    ).reshape(-1)

    return out_indices

  def alloc_extend(
    self,
    prefix_lens: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
    extend_num_tokens: int,
  ):
    if self.debug_mode:
      assert torch.all((last_loc + 1) % self.page_size == prefix_lens % self.page_size)

    # 先检查是否有足够的 free pages，避免 kernel 从无效位置读取
    num_new_pages = get_num_new_pages(
      seq_lens=seq_lens_cpu,
      page_size=self.page_size,
      prefix_lens=prefix_lens_cpu,
    )
    if num_new_pages > len(self.free_pages):
      return None

    self.seen_max_num_extend_tokens_next_power_of_2 = max(
      self.seen_max_num_extend_tokens_next_power_of_2,
      next_power_of_2(extend_num_tokens),
    )

    bs = len(prefix_lens)
    out_indices = torch.empty((extend_num_tokens,), dtype=torch.int64, device=self.device)

    alloc_extend_kernel[(bs,)](
      prefix_lens,
      seq_lens,
      last_loc,
      self.free_pages,
      out_indices,
      next_power_of_2(bs),
      self.page_size,
      self.seen_max_num_extend_tokens_next_power_of_2,
    )

    assert len(torch.unique(out_indices)) == len(out_indices)

    # print("num_new_pages:", num_new_pages)
    # print("out_indices:", out_indices)

    self.free_pages = self.free_pages[num_new_pages:]
    return out_indices

  def alloc_decode(
    self,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
  ):
    if self.debug_mode:
      assert torch.all((last_loc + 2) % self.page_size == seq_lens % self.page_size)

    bs = len(seq_lens)
    if self.need_sort and bs > len(self.free_pages):
      self.merge_and_sort_free()

    # 检查是否有足够的页 - 必须在内核执行之前检查
    num_new_pages = get_num_new_pages(
      seq_lens=seq_lens_cpu,
      page_size=self.page_size,
      decode=True,
    )
    if num_new_pages > len(self.free_pages):
      return None

    out_indices = torch.empty((bs,), dtype=torch.int64, device=self.device)
    alloc_decode_kernel[(bs,)](
      seq_lens,
      last_loc,
      self.free_pages,
      out_indices,
      next_power_of_2(bs),
      self.page_size,
    )

    if self.debug_mode:
      assert len(torch.unique(out_indices)) == len(out_indices)

    self.free_pages = self.free_pages[num_new_pages:]
    return out_indices

  def free(self, free_index: torch.Tensor):
    if free_index.numel() == 0:
      return

    if self.is_not_in_free_group:
      free_page_indices = torch.unique(free_index // self.page_size)
      # Page 0 is a reserved/padded slot and must never enter free pages.
      valid_mask = (free_page_indices >= 1) & (free_page_indices <= self.num_pages)
      if self.debug_mode and not bool(torch.all(valid_mask)):
        invalid = free_page_indices[~valid_mask]
        logger.warning("Dropping invalid free page ids: %s", invalid.detach().cpu().tolist())
      free_page_indices = free_page_indices[valid_mask]
      if free_page_indices.numel() == 0:
        return
      self.free_pages = torch.cat((free_page_indices, self.free_pages))
      # 去重：防止 radix tree split 节点时同一个 page 被多个节点持有
      self.free_pages = torch.unique(self.free_pages)
    else:
      self.free_group.append(free_index)

    if self.debug_mode:
      assert len(torch.unique(self.free_pages)) == len(self.free_pages)
      assert torch.all(self.free_pages >= 1) and torch.all(self.free_pages <= self.num_pages)
      assert len(self.free_pages) <= self.num_pages

  def begin_free_group(self):
    """Batch `free()` calls to amortize dedup/concat overhead."""
    self.is_not_in_free_group = False

  def end_free_group(self):
    """Flush any batched frees and return allocator to normal mode."""
    self.flush_free_group()
    self.is_not_in_free_group = True

  def flush_free_group(self):
    """Materialize `free_group` into `free_pages` once."""
    if not self.free_group:
      return

    free_index = torch.cat(self.free_group)
    self.free_group = []
    if free_index.numel() == 0:
      return

    free_page_indices = torch.unique(free_index // self.page_size)
    # Page 0 is a reserved/padded slot and must never enter free pages.
    valid_mask = (free_page_indices >= 1) & (free_page_indices <= self.num_pages)
    if self.debug_mode and not bool(torch.all(valid_mask)):
      invalid = free_page_indices[~valid_mask]
      logger.warning("Dropping invalid free page ids: %s", invalid.detach().cpu().tolist())
    free_page_indices = free_page_indices[valid_mask]
    if free_page_indices.numel() == 0:
      return

    # Merge into allocator free list with one dedup pass.
    self.free_pages = torch.unique(torch.cat((free_page_indices, self.free_pages)))

    if self.debug_mode:
      assert len(torch.unique(self.free_pages)) == len(self.free_pages)
      assert torch.all(self.free_pages >= 1) and torch.all(self.free_pages <= self.num_pages)
      assert len(self.free_pages) <= self.num_pages

  def clear(self):
    # The padded slot 0 is used for writing dummy outputs from padded tokens.
    self.free_pages = torch.arange(1, self.num_pages + 1, dtype=torch.int64, device=self.device)
    self.is_not_in_free_group = True
    self.free_group = []

  # ======= ITokenAllocator compatibility helpers =======
  def alloc_pages_extend(
    self,
    prefix_lens: torch.Tensor,
    prefix_lens_cpu: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
    extend_num_tokens: int,
  ) -> Optional[torch.Tensor]:
    return self.alloc_extend(
      prefix_lens,
      prefix_lens_cpu,
      seq_lens,
      seq_lens_cpu,
      last_loc,
      extend_num_tokens,
    )

  def alloc_pages_decode(
    self,
    seq_lens: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
    last_loc: torch.Tensor,
  ) -> Optional[torch.Tensor]:
    return self.alloc_decode(seq_lens, seq_lens_cpu, last_loc)

  def available_size(self) -> int:
    # Only count allocatable pages currently present in `free_pages`.
    # NOTE: `free_group` is not used by alloc paths in current implementation.
    free_pages = len(self.free_pages)
    return free_pages * self.page_size


class RequestPool(IRequestPool):
  """

  Args:
      max_requests: max running batch size
      max_context_len: from model config, max context length
  """

  def __init__(self, max_requests: int, max_context_len: int, device: str):
    self.max_requests = max_requests
    self.max_context_len = max_context_len
    self.device = device

    # req_to_token[req_idx, token_pos] = kv_loc
    self.req_to_token = torch.zeros(
      (max_requests, max_context_len), dtype=torch.int32, device=device
    )
    self.free_slots = list(range(max_requests))

  def req_to_token_pool(self):
    return self.req_to_token

  def alloc(self, num_reqs: int) -> Optional[List[int]]:
    if num_reqs > len(self.free_slots):
      return None
    allocated = self.free_slots[:num_reqs]
    self.free_slots = self.free_slots[num_reqs:]
    return allocated

  def free(self, indices: List[int]):
    self.free_slots.extend(indices)

  # TODO(lzy): use cuda kernel to accelerate
  def write(self, req_idx: int, token_range: slice, kv_indices: torch.Tensor):
    self.req_to_token[req_idx, token_range] = kv_indices.to(torch.int32)

  def read(self, req_idx: int, token_range: slice) -> torch.Tensor:
    return self.req_to_token[req_idx, token_range].to(torch.int64)
