"""Profile MiniInfer prefill/decode with torch-profiler and NVTX phase ranges.

Examples:
  python benchmark/profile_miniinfer.py --phase both --mode graph
  nsys profile --trace=cuda,nvtx,osrt --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o /tmp/miniinfer \
    python benchmark/profile_miniinfer.py --phase decode --no-torch-profiler \
      --cuda-profiler-api
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from random import Random

import torch
from torch.profiler import ProfilerActivity, profile

from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils.profiler_utils import stage
from miniinfer.utils.sampling_params import SamplingParams


def _prompts(num_seqs: int, input_len: int, rng: Random) -> list[list[int]]:
  return [[rng.randint(0, 10000) for _ in range(input_len)] for _ in range(num_seqs)]


def _trace_path(base: Path, phase: str, multiple_phases: bool) -> Path:
  if not multiple_phases:
    return base
  suffix = base.suffix or ".json"
  return base.with_name(f"{base.stem}_{phase}{suffix}")


def _run_case(
  engine: LLMEngine,
  phase_name: str,
  prompts: list[list[int]],
  output_len: int,
  temperature: float,
  trace_path: Path,
  use_torch_profiler: bool,
  use_cuda_profiler_api: bool,
) -> None:
  params = [
    SamplingParams(temperature=temperature, ignore_eos=True, max_tokens=output_len)
    for _ in prompts
  ]
  profiler_context = (
    profile(
      activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
      record_shapes=False,
      with_stack=False,
      profile_memory=False,
    )
    if use_torch_profiler
    else None
  )

  torch.cuda.synchronize()
  if use_cuda_profiler_api:
    torch.cuda.cudart().cudaProfilerStart()
  try:
    with stage(f"profile::{phase_name}"):
      t0 = time.perf_counter()
      if profiler_context is None:
        engine.generate(prompts=prompts, sampling_params=params, use_tqdm=False)
      else:
        with profiler_context:
          engine.generate(prompts=prompts, sampling_params=params, use_tqdm=False)
      torch.cuda.synchronize()
      elapsed = time.perf_counter() - t0
  finally:
    if use_cuda_profiler_api:
      torch.cuda.cudart().cudaProfilerStop()

  input_tokens = sum(len(prompt) for prompt in prompts)
  output_tokens = len(prompts) * output_len
  measured_tokens = input_tokens if phase_name == "prefill" else output_tokens
  print(
    f"[{phase_name}] {measured_tokens} measured tokens in {elapsed:.4f}s = "
    f"{measured_tokens / elapsed:.1f} tok/s "
    f"(input={input_tokens}, output={output_tokens})"
  )

  if profiler_context is not None:
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    profiler_context.export_chrome_trace(str(trace_path))
    print(f"trace: {trace_path}")
    averages = profiler_context.key_averages()
    print("\n===== top CUDA kernels / annotated stages (self CUDA time) =====")
    print(averages.table(sort_by="self_cuda_time_total", row_limit=30))
    print("\n===== top CPU ops / annotated stages (self CPU time) =====")
    print(averages.table(sort_by="self_cpu_time_total", row_limit=30))


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--model", default="/home/lzy/models/Qwen3-0.6B")
  parser.add_argument("--phase", choices=("prefill", "decode", "both"), default="both")
  parser.add_argument("--mode", choices=("graph", "eager"), default="graph")
  parser.add_argument("--num-seqs", type=int, default=16)
  parser.add_argument("--input-len", type=int, default=512)
  parser.add_argument("--decode-tokens", type=int, default=128)
  parser.add_argument("--temperature", type=float, default=0.6)
  parser.add_argument("--max-model-len", type=int, default=4096)
  parser.add_argument("--page-size", type=int, default=256)
  parser.add_argument("--trace", type=Path, default=Path("/tmp/miniinfer_trace.json"))
  parser.add_argument(
    "--torch-profiler", action=argparse.BooleanOptionalAction, default=True
  )
  parser.add_argument("--cuda-profiler-api", action="store_true")
  parser.add_argument(
    "--prefill-cg",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Enable the breakable prefill CUDA graph runner.",
  )
  parser.add_argument(
    "--prefill-cg-buckets",
    help="Comma-separated capture buckets; defaults to only this benchmark's packed size.",
  )
  args = parser.parse_args()

  os.environ["MINIINFER_PROFILE_STAGES"] = "1"
  os.environ["MINIINFER_NVTX"] = "1"
  os.environ["MINIINFER_PREFILL_CG"] = "1" if args.prefill_cg else "0"
  if args.prefill_cg:
    if args.prefill_cg_buckets:
      os.environ["MINIINFER_PREFILL_CG_BUCKETS"] = args.prefill_cg_buckets
    else:
      packed_tokens = args.num_seqs * args.input_len
      benchmark_bucket = 1 << (packed_tokens - 1).bit_length()
      os.environ["MINIINFER_PREFILL_CG_BUCKETS"] = str(benchmark_bucket)

  rng = Random(0)
  engine = LLMEngine(
    model=args.model,
    use_multiprocess=False,
    max_num_seqs=args.num_seqs,
    max_model_len=args.max_model_len,
    attention_backend="flash_attn",
    page_size=args.page_size,
    enforce_eager=args.mode == "eager",
  )
  engine.start()
  try:
    engine.generate(
      prompts=[[1, 2, 3, 4]],
      # Exercise the same sampling route before profiling so lazy FlashInfer
      # module loading/JIT is not misreported as steady-state model latency.
      sampling_params=SamplingParams(
        temperature=args.temperature,
        ignore_eos=True,
        max_tokens=4,
      ),
      use_tqdm=False,
    )

    phases = ("prefill", "decode") if args.phase == "both" else (args.phase,)
    for phase_name in phases:
      output_len = 1 if phase_name == "prefill" else args.decode_tokens
      _run_case(
        engine=engine,
        phase_name=phase_name,
        prompts=_prompts(args.num_seqs, args.input_len, rng),
        output_len=output_len,
        temperature=args.temperature,
        trace_path=_trace_path(args.trace, phase_name, len(phases) > 1),
        use_torch_profiler=args.torch_profiler,
        use_cuda_profiler_api=args.cuda_profiler_api,
      )
  finally:
    engine.stop()


if __name__ == "__main__":
  main()
