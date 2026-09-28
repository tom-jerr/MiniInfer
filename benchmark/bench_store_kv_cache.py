"""Compare CUDA and Triton KV-cache stores at Qwen3-0.6B shapes."""

import argparse
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from kernels import store_kv_cache

NUM_KV_HEADS = 8
HEAD_DIM = 128
DEFAULT_TOKEN_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


@triton.jit
def _store_kv_cache_triton(
  key,
  value,
  key_cache,
  value_cache,
  indices,
  key_stride,
  value_stride,
  key_cache_stride,
  value_cache_stride,
  row_elements: tl.constexpr,
  block_elements: tl.constexpr,
):
  token = tl.program_id(0)
  offsets = tl.arange(0, block_elements)
  mask = offsets < row_elements
  target = tl.load(indices + token)
  key_value = tl.load(key + token * key_stride + offsets, mask=mask)
  value_value = tl.load(value + token * value_stride + offsets, mask=mask)
  tl.store(key_cache + target * key_cache_stride + offsets, key_value, mask=mask)
  tl.store(value_cache + target * value_cache_stride + offsets, value_value, mask=mask)


def store_kv_cache_triton(
  key_cache: torch.Tensor,
  value_cache: torch.Tensor,
  indices: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
) -> None:
  """Original one-program-per-token Triton strategy, generalized to 3D KV tensors."""
  num_tokens = key.shape[0]
  row_elements = key.numel() // num_tokens
  _store_kv_cache_triton[(num_tokens,)](
    key,
    value,
    key_cache,
    value_cache,
    indices,
    key.stride(0),
    value.stride(0),
    key_cache.stride(0),
    value_cache.stride(0),
    row_elements=row_elements,
    block_elements=triton.next_power_of_2(row_elements),
    num_warps=4,
  )


@dataclass(frozen=True)
class Result:
  tokens: int
  cuda_us: float
  triton_us: float
  cuda_gbps: float

  @property
  def speedup(self) -> float:
    return self.triton_us / self.cuda_us


def _bench(fn, warmup_ms: int, rep_ms: int) -> float:
  return (
    triton.testing.do_bench(
      fn,
      warmup=warmup_ms,
      rep=rep_ms,
      return_mode="median",
    )
    * 1000.0
  )


def run_case(tokens: int, capacity: int, warmup_ms: int, rep_ms: int) -> Result:
  shape = (tokens, NUM_KV_HEADS, HEAD_DIM)
  indices = torch.randperm(capacity, device="cuda", dtype=torch.int64)[:tokens].to(torch.int32)
  key = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
  # Qwen3 applies RoPE to K into a compact output, while V remains a split view of QKV.
  qkv = torch.randn((tokens, (16 + 8 + 8) * HEAD_DIM), device="cuda", dtype=torch.bfloat16)
  value = qkv[:, -(NUM_KV_HEADS * HEAD_DIM) :].view(shape)
  key_cache = torch.empty((capacity, NUM_KV_HEADS, HEAD_DIM), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.empty_like(key_cache)

  store_kv_cache(key_cache, value_cache, indices, key, value)
  torch.cuda.synchronize()
  torch.testing.assert_close(key_cache[indices.long()], key)
  torch.testing.assert_close(value_cache[indices.long()], value)
  store_kv_cache_triton(key_cache, value_cache, indices, key, value)
  torch.cuda.synchronize()
  torch.testing.assert_close(key_cache[indices.long()], key)
  torch.testing.assert_close(value_cache[indices.long()], value)

  cuda_us = _bench(
    lambda: store_kv_cache(key_cache, value_cache, indices, key, value),
    warmup_ms,
    rep_ms,
  )
  triton_us = _bench(
    lambda: store_kv_cache_triton(key_cache, value_cache, indices, key, value),
    warmup_ms,
    rep_ms,
  )
  # Read K/V once and write K/V once.
  transferred_bytes = 4 * key.numel() * key.element_size()
  cuda_gbps = transferred_bytes / (cuda_us * 1e-6) / 1e9
  return Result(tokens, cuda_us, triton_us, cuda_gbps)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--tokens", nargs="+", type=int, default=DEFAULT_TOKEN_COUNTS)
  parser.add_argument("--capacity", type=int, default=8192)
  parser.add_argument("--warmup-ms", type=int, default=100)
  parser.add_argument("--rep-ms", type=int, default=500)
  args = parser.parse_args()

  if not torch.cuda.is_available():
    raise RuntimeError("A CUDA GPU is required")
  if max(args.tokens) > args.capacity:
    raise ValueError("capacity must be at least the largest token count")

  print(f"GPU: {torch.cuda.get_device_name()}")
  print("Qwen3-0.6B KV: dtype=bfloat16, heads=8, head_dim=128, strided V split-view")
  print(" tokens | CUDA (us) | Triton (us) | speedup | CUDA GB/s")
  print("--------+-----------+-------------+---------+----------")
  for tokens in args.tokens:
    result = run_case(tokens, args.capacity, args.warmup_ms, args.rep_ms)
    print(
      f"{result.tokens:7d} | {result.cuda_us:9.2f} | {result.triton_us:11.2f} | "
      f"{result.speedup:7.2f}x | {result.cuda_gbps:8.1f}"
    )


if __name__ == "__main__":
  main()
