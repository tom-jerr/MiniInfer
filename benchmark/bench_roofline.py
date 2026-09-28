"""Measure an empirical FP16 compute and device-memory roof on the current GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import torch


def _measure_ms(fn, warmup: int, iterations: int, repeats: int = 5) -> float:
  for _ in range(warmup):
    fn()
  torch.cuda.synchronize()
  samples = []
  for _ in range(repeats):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
      fn()
    end.record()
    end.synchronize()
    samples.append(start.elapsed_time(end) / iterations)
  return median(samples)


def _gemm(m: int, n: int, k: int, iterations: int) -> dict[str, float | list[int]]:
  a = torch.randn((m, k), dtype=torch.float16, device="cuda")
  b = torch.randn((k, n), dtype=torch.float16, device="cuda")
  out = torch.empty((m, n), dtype=torch.float16, device="cuda")
  elapsed_ms = _measure_ms(lambda: torch.mm(a, b, out=out), 5, iterations)
  tflops = 2.0 * m * n * k / (elapsed_ms * 1e9)
  return {"shape_mnk": [m, n, k], "milliseconds": elapsed_ms, "tflops": tflops}


def _copy(mebibytes: int, iterations: int) -> dict[str, float]:
  count = mebibytes * 1024 * 1024 // torch.float16.itemsize
  source = torch.empty(count, dtype=torch.float16, device="cuda").normal_()
  target = torch.empty_like(source)
  elapsed_ms = _measure_ms(lambda: target.copy_(source), 10, iterations)
  # A device-to-device copy reads and writes every byte.
  moved_bytes = 2 * count * source.element_size()
  bandwidth = moved_bytes / (elapsed_ms * 1e6)
  return {"buffer_mib": mebibytes, "milliseconds": elapsed_ms, "bandwidth_gb_s": bandwidth}


def _qwen3_decode_gemm_roof(batch: int, iterations: int) -> dict[str, object]:
  shapes = {
    "qkv_proj": (batch, 4096, 1024),
    "o_proj": (batch, 1024, 2048),
    "gate_up_proj": (batch, 6144, 1024),
    "down_proj": (batch, 1024, 3072),
    "lm_head": (batch, 151936, 1024),
  }
  components = {name: _gemm(*shape, iterations) for name, shape in shapes.items()}

  # Repeating one small projection can unrealistically retain its weights in
  # L2. Allocate distinct weights for all 28 layers and time the full sequence
  # to reproduce decode's one-pass HBM access pattern.
  layer_shapes = [(1024, 4096), (2048, 1024), (1024, 6144), (3072, 1024)]
  weights = [
    [torch.empty(k, n, dtype=torch.float16, device="cuda").normal_() for k, n in layer_shapes]
    for _ in range(28)
  ]
  activations = [
    [torch.empty(batch, k, dtype=torch.float16, device="cuda").normal_() for k, _ in layer_shapes]
    for _ in range(28)
  ]
  outputs = [
    [torch.empty(batch, n, dtype=torch.float16, device="cuda") for _, n in layer_shapes]
    for _ in range(28)
  ]
  lm_weight = torch.empty(1024, 151936, dtype=torch.float16, device="cuda").normal_()
  lm_input = torch.empty(batch, 1024, dtype=torch.float16, device="cuda").normal_()
  lm_output = torch.empty(batch, 151936, dtype=torch.float16, device="cuda")

  def full_step() -> None:
    for layer_inputs, layer_weights, layer_outputs in zip(activations, weights, outputs):
      for value, weight, output in zip(layer_inputs, layer_weights, layer_outputs):
        torch.mm(value, weight, out=output)
    torch.mm(lm_input, lm_weight, out=lm_output)

  step_ms = _measure_ms(full_step, warmup=3, iterations=1, repeats=7)
  return {
    "batch": batch,
    "single_projection_microbenchmarks": components,
    "isolated_gemm_step_ms": step_ms,
    "isolated_gemm_tokens_s": batch * 1000 / step_ms,
  }


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--copy-mib", type=int, default=256)
  parser.add_argument("--iterations", type=int, default=20)
  parser.add_argument("--decode-batch", type=int, default=16)
  parser.add_argument("--json", type=Path)
  args = parser.parse_args()

  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required")
  props = torch.cuda.get_device_properties(0)
  result = {
    "device": props.name,
    "compute_capability": list(torch.cuda.get_device_capability(0)),
    "sm_count": props.multi_processor_count,
    "total_memory_gib": props.total_memory / 2**30,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "gemm_square": _gemm(8192, 8192, 8192, max(3, args.iterations // 4)),
    # Qwen3-0.6B prefill-like fused gate/up projection at 8k packed tokens.
    "gemm_model_shape": _gemm(8192, 6144, 1024, args.iterations),
    "qwen3_0_6b_decode_gemm_roof": _qwen3_decode_gemm_roof(
      args.decode_batch, max(50, args.iterations)
    ),
    "device_copy": _copy(args.copy_mib, args.iterations),
  }
  print(json.dumps(result, indent=2))
  if args.json:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
  main()
