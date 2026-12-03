import os
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

from kernels.triton.rotary_embedding import apply_rotary_embedding as _apply_rotary_embedding_triton


def _cuda_rope():
  """CuTe RoPE op from the TVM-FFI kernel library, or ``None`` when unavailable.

  ``MINIINFER_DISABLE_CUDA_ROPE=1`` forces the triton/torch fallback, which is
  how the two implementations are A/B compared.
  """
  global _CUDA_ROPE
  if os.environ.get("MINIINFER_DISABLE_CUDA_ROPE"):
    return None
  if _CUDA_ROPE is None:
    try:
      from kernels import is_available, rope

      _CUDA_ROPE = rope if is_available() else False
    except Exception:  # pragma: no cover - kernels are optional
      _CUDA_ROPE = False
  return _CUDA_ROPE or None


_CUDA_ROPE = None


class RotaryEmbedding(nn.Module):
  def __init__(
    self,
    head_size: int,
    rotary_dim: int,
    max_position_embeddings: int,
    base: int,
    is_neox_style: bool = True,
    dtype: torch.dtype = torch.float16,
  ):
    super().__init__()
    self.head_size = head_size
    self.rotary_dim = rotary_dim
    self.max_position_embeddings = max_position_embeddings
    self.base = base
    self.is_neox_style = is_neox_style
    self.dtype = dtype
    cache = self._compute_cos_sin_cache()
    self.cos_sin_cache: torch.Tensor
    self.register_buffer("cos_sin_cache", cache, persistent=False)
    self._apply_rotary_emb_wrapped = _apply_rotary_emb

  def _compute_inv_freq(self, base: Union[int, float]) -> torch.Tensor:
    inv_freq = 1.0 / (
      base
      ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float, device="cpu") / self.rotary_dim)
    )
    return inv_freq

  def _compute_cos_sin_cache(self) -> torch.Tensor:
    """Compute the cos and sin cache."""
    inv_freq = self._compute_inv_freq(self.base)
    t = torch.arange(self.max_position_embeddings, dtype=torch.float, device="cpu")

    freqs = torch.einsum("i,j -> ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    cache = torch.cat((cos, sin), dim=-1)
    return cache

  def forward(
    self,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    offsets: Optional[torch.Tensor] = None,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to query and key.
    Args:
        positions: [num_tokens], flatten batch and seq_len
        query: [num_tokens, num_heads, head_size]
        key: [num_tokens, num_heads, head_size]
        offsets: Optional tensor to offset positions (for caching)
    """
    if offsets is not None:
      positions = positions + offsets
    positions = positions.flatten()
    num_tokens = positions.shape[0]
    query_shape = query.shape
    key_shape = key.shape

    # 优先走 TVM-FFI 的 CuTe 融合 kernel（kernels/csrc/ops/rope.cu）：
    # 整个旋转（含 cos/sin 查表）一次 launch，且按 (dtype, head_dim, style, 索引
    # 类型) 选择模板实例。它就地修改 q/k，因此要求两者连续、且 cache 同 dtype。
    cuda_rope = _cuda_rope()
    if (
      cuda_rope is not None
      and query.is_cuda
      and query.is_contiguous()
      and key.is_contiguous()
      and self.cos_sin_cache.device == query.device
      and self.cos_sin_cache.dtype == query.dtype
      and key.dtype == query.dtype
    ):
      cuda_rope(
        query.view(num_tokens, -1, self.head_size),
        key.view(num_tokens, -1, self.head_size),
        self.cos_sin_cache,
        positions,
        self.rotary_dim,
        self.is_neox_style,
      )
      return query.view(query_shape), key.view(key_shape)

    # 回退：triton 融合 kernel（全维度旋转）或纯 torch 实现
    positions_device = positions.device
    if self.cos_sin_cache.device != positions_device:
      # Move positions to cache's device for indexing, then move result back
      positions_cpu = positions.cpu()
      cos_sin = self.cos_sin_cache.index_select(0, positions_cpu).to(positions_device)
    else:
      cos_sin = self.cos_sin_cache.index_select(0, positions)
    cos, sin = cos_sin.chunk(2, dim=-1)
    query_shape = query.shape
    key_shape = key.shape

    if (
      self.rotary_dim == self.head_size
      and query.is_cuda
      and cos.dtype == query.dtype
      and sin.dtype == query.dtype
    ):
      # 融合路径：整个旋转一次 kernel（`kernels/triton/rotary_embedding.py` 里
      # 现成的实现，之前只被 import 没有被调用）。torch 版本每层要跑
      # ~10 个小 kernel，decode 时这些 kernel 的启动/依赖间隙是实打实的开销。
      cos_batched = cos.unsqueeze(0)
      sin_batched = sin.unsqueeze(0)
      interleaved = not self.is_neox_style
      query = _apply_rotary_embedding_triton(
        query.view(num_tokens, -1, self.head_size), cos_batched, sin_batched, interleaved
      ).reshape(query_shape)
      key = _apply_rotary_embedding_triton(
        key.view(num_tokens, -1, self.head_size), cos_batched, sin_batched, interleaved
      ).reshape(key_shape)
      return query, key

    query = query.view(num_tokens, -1, self.head_size)
    # maybe some model just apply rotary to part of the head dim
    query_rot = query[..., : self.rotary_dim]
    query_rot = self._apply_rotary_emb_wrapped(query_rot, cos, sin, self.is_neox_style)
    if self.rotary_dim < self.head_size:
      query = torch.cat((query_rot, query[..., self.rotary_dim :]), dim=-1).reshape(query_shape)
    else:
      # 全维度旋转（Qwen3 等）：pass 段为空，torch.cat 只会白打一个 kernel。
      query = query_rot.reshape(query_shape)

    key = key.view(num_tokens, -1, self.head_size)
    key_rot = key[..., : self.rotary_dim]
    key_rot = self._apply_rotary_emb_wrapped(key_rot, cos, sin, self.is_neox_style)
    if self.rotary_dim < self.head_size:
      key = torch.cat((key_rot, key[..., self.rotary_dim :]), dim=-1).reshape(key_shape)
    else:
      key = key_rot.reshape(key_shape)
    return query, key


def _apply_rotary_emb(
  x: torch.Tensor,
  cos: torch.Tensor,
  sin: torch.Tensor,
  is_neox_style: bool,
) -> torch.Tensor:
  """
  Args:
      x: [num_tokens, num_heads, head_size]
      cos: [num_tokens, head_size // 2]
      sin: [num_tokens, head_size // 2]
      is_neox_style: Whether to use the Neox-style or GPT-J-style rotary
          positional embeddings.
  """
  cos = cos.unsqueeze(-2).to(x.dtype)
  sin = sin.unsqueeze(-2).to(x.dtype)
  if is_neox_style:
    x1, x2 = torch.chunk(x, 2, dim=-1)
  else:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
  o1 = x1 * cos - x2 * sin
  o2 = x2 * cos + x1 * sin
  if is_neox_style:
    return torch.cat((o1, o2), dim=-1)
  else:
    return torch.stack((o1, o2), dim=-1).flatten(-2)
