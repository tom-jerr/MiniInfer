"""Physical KV tensors for the Rust scheduler; no Python page/request policy."""

from __future__ import annotations

import torch

from .memory_pool import MHAKVCacheStorage


class PhysicalKVStorage:
  """Storage and execution hooks, with identities owned by Rust.

  ``size`` is the usable token capacity at the unified byte boundary. Tensor
  span can be larger; only the Rust physical frontier makes it allocatable.
  A native batch supplies its page table explicitly, so this owner needs no
  token allocator, radix index, request table or pinned metadata buffers.
  """

  def __init__(
    self,
    *,
    size: int,
    max_context_len: int,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
    page_size: int = 256,
    state_pool=None,
    kv_cache_dtype: torch.dtype | None = None,
    kv_cache_scale: float = 1.0,
    kv_views: list | None = None,
  ):
    self.size = size
    self.max_context_len = max_context_len
    self.page_size = page_size
    self.dtype = dtype
    self.kv_dtype = dtype if kv_cache_dtype is None else kv_cache_dtype
    self.kv_scale = float(kv_cache_scale)
    self.device = device
    self.state_pool = state_pool
    self.reclaim_hook = None
    self.shrink_query = self.shrink_hook = None
    self.storage = MHAKVCacheStorage(
      size=size,
      page_size=page_size,
      num_layers=num_layers,
      num_heads=num_heads,
      head_dim=head_dim,
      dtype=dtype,
      device=device,
      kv_dtype=self.kv_dtype,
      kv_scale=self.kv_scale,
      kv_views=kv_views,
    )

  def set_reclaim_hook(self, hook) -> None:
    self.reclaim_hook = hook

  def set_shrink_query(self, query) -> None:
    self.shrink_query = query

  def set_shrink_hook(self, hook) -> None:
    self.shrink_hook = hook

  def get_page_table(self, forward_batch, seq_len):
    raise RuntimeError("Rust forward requires its explicit native_block_table")

  def get_kv_buffer(self, layer_id):
    return self.storage.get_kv_buffer(layer_id)

  def get_kv_scales(self, layer_id):
    scales = self.storage.get_kv_scales(layer_id)
    return (None, None) if scales is None else scales

  def set_kv_buffer(self, layer_id, loc, cache_k, cache_v, *, loc_is_physical=False):
    self.storage.set_kv_buffer(
      layer_id,
      loc,
      cache_k,
      cache_v,
      loc_is_physical=loc_is_physical,
    )
