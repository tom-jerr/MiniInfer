"""Profile cold-cache Qwen3-0.6B KV stores with PyTorch/CUPTI."""

import argparse

import torch
import triton
from bench_store_kv_cache import (
  HEAD_DIM,
  NUM_KV_HEADS,
  store_kv_cache,
  store_kv_cache_triton,
)
from torch.profiler import ProfilerActivity, profile


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--tokens", type=int, default=4096)
  parser.add_argument("--iterations", type=int, default=20)
  parser.add_argument("--implementation", choices=("cuda", "triton"), default="cuda")
  parser.add_argument("--index-pattern", choices=("random", "contiguous"), default="random")
  parser.add_argument("--theoretical-gbps", type=float, default=256.0)
  args = parser.parse_args()

  shape = (args.tokens, NUM_KV_HEADS, HEAD_DIM)
  capacity = max(8192, args.tokens)
  if args.index_pattern == "random":
    indices = torch.randperm(capacity, device="cuda")[: args.tokens].to(torch.int32)
  else:
    indices = torch.arange(args.tokens, device="cuda", dtype=torch.int32)
  key = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
  qkv = torch.randn((args.tokens, (16 + 8 + 8) * HEAD_DIM), device="cuda", dtype=torch.bfloat16)
  value = qkv[:, -(NUM_KV_HEADS * HEAD_DIM) :].view(shape)
  key_cache = torch.empty((capacity, NUM_KV_HEADS, HEAD_DIM), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.empty_like(key_cache)
  fn = store_kv_cache if args.implementation == "cuda" else store_kv_cache_triton

  flush_buffer = triton.runtime.driver.active.get_empty_cache_for_benchmark()
  for _ in range(5):
    triton.runtime.driver.active.clear_cache(flush_buffer)
    fn(key_cache, value_cache, indices, key, value)
  torch.cuda.synchronize()

  with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(args.iterations):
      triton.runtime.driver.active.clear_cache(flush_buffer)
      fn(key_cache, value_cache, indices, key, value)
    torch.cuda.synchronize()

  name_fragment = (
    "StoreKVCacheVectorizedKernel" if args.implementation == "cuda" else "store_kv_cache_triton"
  )
  kernel_events = [event for event in prof.key_averages() if name_fragment in event.key]
  if not kernel_events:
    raise RuntimeError(f"Profiler did not capture a kernel containing {name_fragment!r}")
  kernel = max(kernel_events, key=lambda event: event.self_device_time_total)
  latency_us = kernel.self_device_time_total / kernel.count
  transferred_bytes = 4 * key.numel() * key.element_size()
  achieved_gbps = transferred_bytes / (latency_us * 1e-6) / 1e9
  print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=8))
  print(
    f"{args.implementation}/{args.index_pattern}: {latency_us:.2f} us, "
    f"{achieved_gbps:.1f} GB/s logical, "
    f"{achieved_gbps / args.theoretical_gbps:.1%} of {args.theoretical_gbps:.1f} GB/s"
  )


if __name__ == "__main__":
  main()
