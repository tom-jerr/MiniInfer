"""Microbenchmark: int8 KV cache (store + paged decode attention) vs fp16 KV.

Answers the two questions that decide whether int8 KV is worth wiring in:

* how much KV bandwidth the narrower cache actually saves (the only selling
  point of int8 KV), and
* where that saving stops paying for itself (kernel time at small batches is
  launch-bound, not bandwidth-bound).

The int8 attention and its fp16 control kernel share one tiling / cp.async
pipeline, so the delta is the width of the K/V stream.  ``--flashinfer`` adds
the production decode kernel as an external reference point when it is
installed.

    python benchmark/bench_kv_int8.py --batch 1 16 --seq-len 512 2048 8192
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kernels import ops, store_kv_cache  # noqa: E402

#: AD107 (RTX 4060 Laptop): 128-bit GDDR6 at 17 Gbps.
NOMINAL_BANDWIDTH_GBPS = 272.0
PAGE_SIZE = 16
KV_HEADS = 8
Q_HEADS = 16
HEAD_DIM = 128


def time_us(fn, warmup=20, iters=100):
  """Mean microseconds per call on the current stream."""
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
  start.record()
  for _ in range(iters):
    fn()
  end.record()
  torch.cuda.synchronize()
  return start.elapsed_time(end) * 1000.0 / iters


def device_bandwidth_gbps(size_mb=256):
  """Triangular bandwidth of a large device copy: the contended-GPU yardstick."""
  src = torch.empty(size_mb * 1024 * 1024, dtype=torch.uint8, device="cuda")
  dst = torch.empty_like(src)
  us = time_us(lambda: dst.copy_(src), warmup=5, iters=20)
  return 2.0 * src.numel() / (us * 1e-6) / 1e9


def timed_gbps(fn, bytes_moved, iters=100, reps=3):
  """(microseconds, GB/s, percent-of-probe) taking the best of `reps` runs."""
  best = min(time_us(fn, iters=iters) for _ in range(reps))
  probe = device_bandwidth_gbps()
  bandwidth = bytes_moved / (best * 1e-6) / 1e9
  return best, bandwidth, 100.0 * bandwidth / probe


def build_paged_case(requests, seq_len, device="cuda"):
  """Dense K/V, a scrambled page table and the gathered rows, as in the tests."""
  torch.manual_seed(0)
  pages_per_request = -(-seq_len // PAGE_SIZE)
  total_pages = pages_per_request * requests
  pool = torch.randperm(total_pages, device=device, dtype=torch.int32) + 1
  table = pool.reshape(requests, pages_per_request).contiguous()
  lens = torch.full((requests,), seq_len, device=device, dtype=torch.int32)

  tokens = requests * seq_len
  key = torch.randn(tokens, KV_HEADS, HEAD_DIM, device=device, dtype=torch.float16)
  value = torch.randn_like(key)
  request_of = torch.arange(requests, device=device, dtype=torch.int64).repeat_interleave(seq_len)
  token_of = torch.arange(seq_len, device=device, dtype=torch.int64).repeat(requests)
  page = table[request_of, token_of // PAGE_SIZE].long()
  slots = page * PAGE_SIZE + (token_of % PAGE_SIZE)
  indices = slots.to(torch.int32)

  slots_total = (total_pages + 8) * PAGE_SIZE
  q = torch.randn(requests, Q_HEADS, HEAD_DIM, device=device, dtype=torch.float16)
  return q, key, value, table, lens, indices, slots_total


def bench_store(tokens):
  heads, head_dim = KV_HEADS, HEAD_DIM
  capacity = max(4096, tokens + PAGE_SIZE)
  indices = (torch.randperm(capacity, device="cuda")[:tokens] + PAGE_SIZE).to(torch.int32)
  key = torch.randn(tokens, heads, head_dim, device="cuda", dtype=torch.float16)
  value = torch.randn_like(key)
  k_cache = torch.empty(capacity + PAGE_SIZE, heads, head_dim, device="cuda", dtype=torch.int8)
  v_cache = torch.empty_like(k_cache)
  k_scales = torch.empty(capacity + PAGE_SIZE, heads, device="cuda", dtype=torch.float32)
  v_scales = torch.empty_like(k_scales)
  k16 = torch.empty(capacity + PAGE_SIZE, heads, head_dim, device="cuda", dtype=torch.float16)
  v16 = torch.empty_like(k16)

  elements = tokens * heads * head_dim
  # read fp16 K+V, write int8 K+V, plus the two fp32 scale planes
  int8_bytes = 2 * elements * 2 + 2 * elements + 2 * tokens * heads * 4
  fp16_bytes = 2 * elements * 2 + 2 * elements * 2
  int8_us, int8_gbps, int8_pct = timed_gbps(
    lambda: ops.store_kv_cache_int8(k_cache, k_scales, v_cache, v_scales, indices, key, value),
    int8_bytes)
  fp16_us, fp16_gbps, fp16_pct = timed_gbps(
    lambda: store_kv_cache(k16, v16, indices, key, value), fp16_bytes)
  print(f"| {tokens} | {int8_us:8.2f} | {int8_gbps:7.1f} | {int8_pct:5.0f}% | "
        f"{fp16_us:8.2f} | {fp16_gbps:7.1f} | {fp16_pct:5.0f}% | {fp16_us / int8_us:5.2f}x |")


def bench_attention(requests, seq_len, flashinfer_wrapper=None):
  q, key, value, table, lens, indices, slots_total = build_paged_case(requests, seq_len)
  kv_heads, head_dim = KV_HEADS, HEAD_DIM
  k_cache = torch.empty(slots_total, kv_heads, head_dim, device="cuda", dtype=torch.int8)
  v_cache = torch.empty_like(k_cache)
  k_scales = torch.empty(slots_total, kv_heads, device="cuda", dtype=torch.float32)
  v_scales = torch.empty_like(k_scales)
  ops.store_kv_cache_int8(k_cache, k_scales, v_cache, v_scales, indices, key, value)
  k16 = torch.empty(slots_total, kv_heads, head_dim, device="cuda", dtype=torch.float16)
  v16 = torch.empty_like(k16)
  k16[indices.long()] = key
  v16[indices.long()] = value

  rows = requests * seq_len
  payload = rows * kv_heads * head_dim
  int8_bytes = payload * 2 + rows * kv_heads * 8  # int8 K+V plus two fp32 scale planes
  fp16_bytes = payload * 4                        # fp16 K+V

  int8_us, int8_gbps, int8_pct = timed_gbps(
    lambda: ops.attention_kv_int8(q, k_cache, v_cache, k_scales, v_scales, table, lens,
                                  page_size=PAGE_SIZE), int8_bytes)
  fp16_us, fp16_gbps, fp16_pct = timed_gbps(
    lambda: ops.attention_kv_f16(q, k16, v16, table, lens, page_size=PAGE_SIZE), fp16_bytes)

  fi_us, fi_err = None, ""
  if flashinfer_wrapper is not None:
    try:
      compact = run_flashinfer(flashinfer_wrapper, requests, seq_len, key, value, lens)
      fi_us = time_us(lambda: flashinfer_wrapper.run(q, compact))
      fi_err = f" ({fp16_us / fi_us:4.2f}x fp16)" if fi_us else ""
    except Exception as exc:  # pragma: no cover - external API drift
      fi_err = f" ({type(exc).__name__})"

  fi_text = f" {fi_us:8.2f} |" if fi_us is not None else f" {'n/a':>8}{fi_err} |"
  print(f"| {requests:3d} | {seq_len:5d} | {int8_us:8.2f} | {int8_gbps:7.1f} | {int8_pct:6.0f}% | "
        f"{fp16_us:8.2f} | {fp16_gbps:7.1f} | {fp16_pct:6.0f}% | {fp16_us / int8_us:5.2f}x |"
        f"{fi_text}")


def make_flashinfer():
  try:
    from flashinfer.decode import BatchDecodeWithPagedKVCacheWrapper
  except Exception:
    return None
  workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
  return BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD")


def run_flashinfer(wrapper, requests, seq_len, key, value, lens):
  """fp16 flashinfer decode over the same K/V (its own compact paged layout)."""
  pages = -(-seq_len // PAGE_SIZE)
  compact = torch.zeros(requests * pages, 2, PAGE_SIZE, KV_HEADS, HEAD_DIM, device="cuda",
                        dtype=torch.float16)
  rows = key.reshape(requests, seq_len, KV_HEADS, HEAD_DIM)
  vals = value.reshape(requests, seq_len, KV_HEADS, HEAD_DIM)
  for b in range(requests):
    block = compact[b * pages:(b + 1) * pages]
    valid = seq_len - (pages - 1) * PAGE_SIZE
    block[: pages - 1, 0] = rows[b, : (pages - 1) * PAGE_SIZE].reshape(-1, PAGE_SIZE, KV_HEADS,
                                                                      HEAD_DIM)
    block[: pages - 1, 1] = vals[b, : (pages - 1) * PAGE_SIZE].reshape(-1, PAGE_SIZE, KV_HEADS,
                                                                      HEAD_DIM)
    block[pages - 1, 0, :valid] = rows[b, (pages - 1) * PAGE_SIZE:]
    block[pages - 1, 1, :valid] = vals[b, (pages - 1) * PAGE_SIZE:]
  indptr = (torch.arange(requests + 1, device="cuda", dtype=torch.int32) * pages)
  indices = torch.arange(requests * pages, device="cuda", dtype=torch.int32)
  last_len = torch.full((requests,), seq_len - (pages - 1) * PAGE_SIZE, device="cuda",
                        dtype=torch.int32)
  wrapper.plan(indptr, indices, last_len, Q_HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE,
               q_data_type=torch.float16, data_type=torch.float16)
  return compact


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--batch", type=int, nargs="+", default=[1, 16])
  parser.add_argument("--seq-len", type=int, nargs="+", default=[512, 2048, 8192])
  parser.add_argument("--tokens", type=int, nargs="+", default=[2048, 8192, 32768])
  parser.add_argument("--flashinfer", action="store_true",
                      help="also time flashinfer's fp16 decode kernel when available")
  args = parser.parse_args()

  name = torch.cuda.get_device_name(0)
  copy_gbps = device_bandwidth_gbps()
  print(f"# int8 KV cache microbenchmark — {name}")
  print(f"\nDevice copy bandwidth right now: {copy_gbps:.0f} GB/s "
        f"(nominal {NOMINAL_BANDWIDTH_GBPS:.0f} GB/s). Other GPU work may be running.\n")

  print(f"## store_kv_cache_int8 vs store_kv_cache (fp16), kv_heads={KV_HEADS}, "
        f"head_dim={HEAD_DIM}\n")
  print("| tokens | int8 µs | int8 GB/s | %probe | fp16 µs | fp16 GB/s | %probe | speedup |")
  print("| --- | --- | --- | --- | --- | --- | --- | --- |")
  for tokens in args.tokens:
    bench_store(tokens)

  flashinfer_wrapper = make_flashinfer() if args.flashinfer else None
  print(f"\n## paged decode attention, q_heads={Q_HEADS}, kv_heads={KV_HEADS}, "
        f"head_dim={HEAD_DIM}, page_size={PAGE_SIZE}\n")
  header = ("| batch | seq | int8 µs | int8 GB/s | %probe | fp16 µs | fp16 GB/s | %probe |"
            " speedup |")
  if flashinfer_wrapper is not None:
    header += " flashinfer µs |"
  print(header)
  print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
        + (" --- |" if flashinfer_wrapper else ""))
  for requests in args.batch:
    for seq_len in args.seq_len:
      bench_attention(requests, seq_len, flashinfer_wrapper)


if __name__ == "__main__":
  main()
