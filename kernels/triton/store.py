"""Compatibility import for the CUDA implementation of KV cache storage."""

from kernels import store_kv_cache

__all__ = ["store_kv_cache"]
