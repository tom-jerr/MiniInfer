"""Microbenchmark every op in the TVM-FFI kernel library against the baseline it
replaces, and report *when* the CuTe kernel actually pays off.

Three ops are covered, each measured twice: eager (launch overhead visible, what
a prefill step sees) and inside a captured CUDA graph (what a decode step sees,
where launch overhead is amortised):

  * ``rope``   - CuTe fused rotation vs the engine's torch fallback
                 (`RotaryEmbedding.forward` with the CUDA path disabled).
  * ``store``  - CuTe `store_kv_cache` vs `index_copy_` on the paged KV cache.
  * ``gemm``   - CuTe GEMV / CUTLASS collective vs cuBLAS at the model shapes.

  python benchmark/bench_cuda_ops.py                    # all ops, Qwen3-0.6B shapes
  python benchmark/bench_cuda_ops.py --op rope --tokens 1 16 256 3520
  python benchmark/bench_cuda_ops.py --op gemm --rows 1 16 512 3520
"""

import argparse

import torch

from kernels import ops

# Qwen3-0.6B: hidden 1024, 16 q heads / 8 kv heads, head_dim 128, intermediate 3072.
MODEL_GEMMS = {
  "qkv_proj": (4096, 1024),
  "o_proj": (1024, 2048),
  "gate_up_proj": (6144, 1024),
  "down_proj": (1024, 3072),
  "lm_head": (151936, 1024),
}
DEFAULT_TOKENS = (1, 16, 256, 3520)
DEFAULT_ROWS = (1, 16, 65, 128, 512, 3520)


def bench(fn, iters: int, warmup: int) -> float:
  """Median microseconds per call, eager."""
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  times = []
  for _ in range(iters):
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    times.append(start.elapsed_time(end) * 1000.0)
  times.sort()
  return times[len(times) // 2]


def bench_graph(fn, iters: int, warmup: int) -> float | None:
  """Microseconds per call with ``fn`` captured in a CUDA graph (None if unsafe)."""
  try:
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
      fn()
    for _ in range(warmup):
      graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
      graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0
  except RuntimeError as error:  # capture-unsafe op or unsupported allocation
    print(f"      (graph capture unavailable: {type(error).__name__})")
    return None


def report(label: str, ours_us: float, base_us: float, extra: str = "") -> None:
  speedup = base_us / ours_us if ours_us > 0 else 0.0
  verdict = "ours" if speedup > 1.05 else ("baseline" if speedup < 0.95 else "tie")
  print(
    f"  {label:<30} ours {ours_us:9.2f} us  base {base_us:9.2f} us  {speedup:5.2f}x"
    f"  {verdict:<8} {extra}"
  )


# ---------------------------------------------------------------------------
# rope
# ---------------------------------------------------------------------------


def bench_rope(args) -> None:
  from miniinfer.layers import position_encoding as pe

  print("\n== rope: CuTe fused op vs the torch fallback of RotaryEmbedding.forward ==")
  for dtype in (torch.float16, torch.bfloat16):
    for head_dim in (64, 128, 256):
      for tokens in args.tokens:
        module = pe.RotaryEmbedding(
          head_size=head_dim, rotary_dim=head_dim, max_position_embeddings=4096, base=1e6
        ).to("cuda", dtype)
        cache = module.cos_sin_cache
        positions = torch.randint(0, 4096, (tokens,), device="cuda", dtype=torch.int64)
        q = torch.randn(tokens, 16, head_dim, device="cuda", dtype=dtype)
        k = torch.randn_like(q)
        q_ref, k_ref = q.clone(), k.clone()

        def ours(q=q, k=k, cache=cache, positions=positions, head_dim=head_dim) -> None:
          ops.rope(q, k, cache, positions, head_dim, True)

        with torch.no_grad():
          original = pe._cuda_rope
          pe._cuda_rope = lambda: None  # force the engine's torch fallback
          try:

            def baseline(module=module, positions=positions, q_ref=q_ref, k_ref=k_ref) -> None:
              module.forward(positions, q_ref, k_ref)
          finally:
            pe._cuda_rope = original

          ours_us = bench(ours, args.iters, args.warmup)
          base_us = bench(baseline, args.iters, args.warmup)
          # Bit-exactness against the fallback: both must write the same halves.
          ours()
          baseline()
          exact = torch.equal(q, q_ref) and torch.equal(k, k_ref)

        graph_ours = bench_graph(ours, args.iters, args.warmup)
        graph_base = bench_graph(baseline, args.iters, args.warmup)
        note = f"exact={exact}, eager {base_us / ours_us:.1f}x"
        if graph_ours is not None and graph_base is not None:
          note += f", in-graph {graph_base / graph_ours:.1f}x"
        report(f"{str(dtype).split('.')[-1]} d={head_dim} tok={tokens}", ours_us, base_us, note)


# ---------------------------------------------------------------------------
# store_kv_cache
# ---------------------------------------------------------------------------


def bench_store(args) -> None:
  print("\n== store_kv_cache: CuTe paged scatter vs index_copy_ ==")
  for dtype in (torch.float16, torch.bfloat16):
    for heads, head_dim in ((8, 128), (8, 256), (16, 128)):
      for tokens in args.tokens:
        capacity = max(tokens * 4, 4096)
        indices = torch.randperm(capacity - 1, device="cuda")[:tokens].to(torch.int32) + 1
        key = torch.randn(tokens, heads, head_dim, device="cuda", dtype=dtype)
        value = torch.randn_like(key)
        k_cache = torch.zeros(capacity, heads, head_dim, device="cuda", dtype=dtype)
        v_cache = torch.zeros_like(k_cache)
        k_ref, v_ref = k_cache.clone(), v_cache.clone()

        def ours(k_cache=k_cache, v_cache=v_cache, indices=indices, key=key, value=value) -> None:
          ops.store_kv_cache(k_cache, v_cache, indices, key, value)

        def baseline(k_ref=k_ref, v_ref=v_ref, indices=indices, key=key, value=value) -> None:
          k_ref[indices.long()] = key
          v_ref[indices.long()] = value

        ours_us = bench(ours, args.iters, args.warmup)
        base_us = bench(baseline, args.iters, args.warmup)
        ours()
        baseline()
        exact = torch.equal(k_cache, k_ref) and torch.equal(v_cache, v_ref)
        moved = tokens * heads * head_dim * 2 * 2 / 1e6  # bytes, K and V
        report(
          f"{str(dtype).split('.')[-1]} {heads}x{head_dim} tok={tokens}",
          ours_us,
          base_us,
          f"{moved / ours_us * 1e3:5.0f} vs {moved / base_us * 1e3:5.0f} GB/s  exact={exact}",
        )


# ---------------------------------------------------------------------------
# gemm
# ---------------------------------------------------------------------------


def bench_gemm(args) -> None:
  print("\n== gemm: CuTe GEMV (small M) / CUTLASS collective (large M) vs cuBLAS ==")
  for dtype in (torch.float16, torch.bfloat16):
    for rows in args.rows:
      results = []
      for name, (n, k) in MODEL_GEMMS.items():
        x = torch.randn(rows, k, device="cuda", dtype=dtype)
        weight = torch.randn(n, k, device="cuda", dtype=dtype) * 0.02
        flops = 2.0 * rows * n * k

        def ours(a=x, b=weight) -> torch.Tensor:
          return ops.gemm(a, b)

        def baseline(a=x, b=weight) -> torch.Tensor:
          return a @ b.t()

        ours_us = bench(ours, args.iters, args.warmup)
        base_us = bench(baseline, args.iters, args.warmup)
        results.append((name, ours_us, base_us, flops))
      wins = sum(1 for _, ours_us, base_us, _ in results if ours_us < base_us)
      graph = bench_graph(lambda a=x, b=weight: ops.gemm(a, b), args.iters, args.warmup)
      print(
        f"  {str(dtype).split('.')[-1]} M={rows:<5} ours wins {wins}/{len(results)}"
        + (f"  (in-graph {graph:.2f} us)" if graph is not None else "")
      )
      for name, ours_us, base_us, flops in results:
        report(
          f"    {name}",
          ours_us,
          base_us,
          f"{flops / (ours_us * 1e-6) / 1e12:5.2f} vs {flops / (base_us * 1e-6) / 1e12:5.2f}"
          " TFLOP/s",
        )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--op", choices=("rope", "store", "gemm", "all"), default="all")
  parser.add_argument("--tokens", type=int, nargs="+", default=list(DEFAULT_TOKENS))
  parser.add_argument("--rows", type=int, nargs="+", default=list(DEFAULT_ROWS))
  parser.add_argument("--iters", type=int, default=30)
  parser.add_argument("--warmup", type=int, default=8)
  args = parser.parse_args()

  if not torch.cuda.is_available() or not ops.is_available():
    raise SystemExit("CUDA and the compiled MiniInfer kernels are required")
  torch.manual_seed(0)
  print(f"gpu={torch.cuda.get_device_name(0)}  iters={args.iters}")

  if args.op in ("rope", "all"):
    bench_rope(args)
  if args.op in ("store", "all"):
    bench_store(args)
  if args.op in ("gemm", "all"):
    bench_gemm(args)


if __name__ == "__main__":
  main()
