"""Thin PyTorch-facing wrappers around the framework-neutral TVM-FFI module."""

import torch

from ._ffi import is_available, load_kernels


def store_kv_cache(
  key_cache: torch.Tensor,
  value_cache: torch.Tensor,
  indices: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
) -> None:
  """Scatter K/V rows into valid physical cache slots on the current CUDA stream."""
  load_kernels().store_kv_cache(key_cache, value_cache, indices, key, value)


def vector_add(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
  """Add two CUDA tensors using the TVM-FFI example kernel."""
  output = torch.empty_like(lhs)
  load_kernels().vector_add(output, lhs, rhs)
  return output


__all__ = ["is_available", "store_kv_cache", "vector_add"]
