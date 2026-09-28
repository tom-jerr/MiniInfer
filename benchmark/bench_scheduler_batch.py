"""Compare Python Scheduler.schedule with native C++ batch planning.

No model forward is run. Python uses the real GPU KVCacheManager; native runs
both metadata-only and physical-buffer-bound paths. Each timed batch admits
the same requests and KV frontier. See docs/C++_Scheduler_组Batch基准.md.

Example:
  .venv/bin/python benchmark/bench_scheduler_batch.py --phase all --requests 32 --context 128
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from miniinfer.kvcache.kv_cache_manager import KVCacheManager
from miniinfer.scheduler.native import NativeSchedulerResources, SchedulerCore, is_available
from miniinfer.scheduler.scheduler import Scheduler
from miniinfer.scheduler.scheduler_batch import Req, ScheduledBatch
from miniinfer.utils.sampling_params import SamplingParams


@dataclass(frozen=True)
class Case:
  phase: str
  requests: int
  context: int
  page_tokens: int
  capacity_pages: int

  @property
  def max_extend(self) -> int:
    return self.requests * self.context + self.page_tokens * 2

  @property
  def input_tokens(self) -> int:
    return self.requests if self.phase != "cold" else self.requests * self.context

  def prompt(self, rid: int) -> list[int]:
    if self.phase == "warm":
      return list(range(self.context)) + [1_000_000 + rid]
    return list(range(self.context - 1)) + [1_000_000 + rid]

  def signature(self) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    prefix = self.context if self.phase in ("warm", "decode") else 0
    extend = 1 if self.phase in ("warm", "decode") else self.context
    return (self.requests, (prefix,) * self.requests, (extend,) * self.requests)


def make_case(phase: str, requests: int, context: int, page_tokens: int) -> Case:
  pages_per_request = math.ceil((context + 1) / page_tokens)
  if phase == "warm":
    required = context // page_tokens + requests
  else:
    required = requests * pages_per_request
  return Case(phase, requests, context, page_tokens, required + max(32, requests // 4))


def describe(samples: list[float], warmup: int) -> str:
  measured = sorted(samples[warmup:])
  p95 = measured[math.ceil(len(measured) * 0.95) - 1]
  return f"median={statistics.median(measured):.3f} ms p95={p95:.3f} ms"


def median_ms(samples: list[float], warmup: int) -> float:
  return statistics.median(samples[warmup:])


def python_signature(batch: ScheduledBatch, case: Case):
  if case.phase == "decode":
    lengths = tuple(int(x) for x in batch.seq_lens_cpu.tolist())
    return len(batch.reqs), tuple(length - 1 for length in lengths), (1,) * len(lengths)
  return len(batch.reqs), tuple(batch.prefix_lens), tuple(batch.extend_lens)


def make_python_scheduler(case: Case):
  config = SimpleNamespace(
    max_num_seqs=case.requests,
    max_extend_len=case.max_extend,
    page_size=case.page_tokens,
    gpu_memory_utilization=0.9,
    enable_chunked_prefill=False,
    chunked_prefill_size=case.max_extend,
  )
  manager = KVCacheManager(
    size=case.capacity_pages * case.page_tokens,
    max_requests=case.requests,
    max_context_len=case.context + 1,
    num_layers=1,
    num_heads=1,
    head_dim=8,
    dtype=torch.float16,
    device="cuda",
    enable_prefix_cache=True,
    page_size=case.page_tokens,
    max_extend_tokens=case.max_extend,
  )
  scheduler = Scheduler(config, SimpleNamespace(eos_token_id=0), manager)
  return scheduler, manager


def reset_python(scheduler: Scheduler) -> None:
  scheduler.waiting_queue = []
  scheduler.running_batch = ScheduledBatch(reqs=[], device=torch.device("cuda"))
  scheduler.chunking_reqs = []
  scheduler.cur_batch = None
  scheduler.last_batch = None


def python_seed_warm_cache(scheduler: Scheduler, manager: KVCacheManager, case: Case) -> None:
  seed = Req(list(range(case.context)), SamplingParams(max_tokens=1, ignore_eos=True))
  scheduler.add(seed)
  batch = scheduler.schedule(torch.device("cuda"))
  if batch is None or len(batch.reqs) != 1:
    raise RuntimeError("Python warm-prefix seed was not admitted")
  torch.cuda.synchronize()
  manager.release_request(seed, is_insert=True)
  torch.cuda.synchronize()
  reset_python(scheduler)


def python_once(scheduler: Scheduler, manager: KVCacheManager, case: Case) -> tuple[float, float]:
  requests = [Req(case.prompt(rid), SamplingParams(max_tokens=2, ignore_eos=True))
              for rid in range(1, case.requests + 1)]
  if case.phase == "decode":
    # Populate the same decode frontier one request at a time. A single
    # requests*context prefill makes the existing Triton allocator specialize
    # on that enormous token count and can spend minutes compiling outside the
    # measured region. The timed decode batch still contains every request.
    for request in requests:
      scheduler.add(request)
      setup = scheduler.schedule(torch.device("cuda"))
      if setup is None or setup.reqs != [request]:
        raise RuntimeError("Python decode setup prefill did not admit a request")
    torch.cuda.synchronize()
    for request in requests:
      request.append_output_token(100)
  else:
    for request in requests:
      scheduler.add(request)

  torch.cuda.synchronize()
  start = time.perf_counter_ns()
  batch = scheduler.schedule(torch.device("cuda"))
  host_end = time.perf_counter_ns()
  torch.cuda.synchronize()
  ready_end = time.perf_counter_ns()
  if batch is None or python_signature(batch, case) != case.signature():
    raise RuntimeError(
      f"Python batch differs from intended workload: "
      f"{None if batch is None else python_signature(batch, case)} != {case.signature()}"
    )
  for request in requests:
    manager.release_request(request, is_insert=False)
  torch.cuda.synchronize()
  reset_python(scheduler)
  return (host_end - start) / 1_000_000, (ready_end - start) / 1_000_000


def cpp_config(case: Case, workers: int) -> dict:
  return {
    "model_id": "batch-benchmark",
    "tokenizer_id": "batch-benchmark",
    "page_tokens": case.page_tokens,
    "total_pages": case.capacity_pages + 1,
    "reserved_pages": 1,
    "max_requests": case.requests,
    "max_future_slots": 4,
    "max_plan_records": 8,
    "max_finished_records": 0,
    "num_layers": 1,
    "num_kv_heads": 1,
    "head_dim": 8,
    "dtype_bytes": 2,
    "prefix_probe_workers": workers,
  }


def make_cpp_resources(case: Case) -> NativeSchedulerResources:
  slots = (case.capacity_pages + 1) * case.page_tokens
  storage = SimpleNamespace(
    page_size=case.page_tokens,
    k_buffer=[torch.empty((slots, 1, 8), dtype=torch.float16, device="cuda")],
    v_buffer=[torch.empty((slots, 1, 8), dtype=torch.float16, device="cuda")],
  )
  table = torch.zeros((case.requests, case.context + 1), dtype=torch.int32, device="cuda")
  futures = torch.empty(5, dtype=torch.int64, device="cuda")
  return NativeSchedulerResources(storage, table, futures)


def populate_cpp(core: SchedulerCore, case: Case) -> None:
  if case.phase == "warm":
    core.enqueue(case.requests + 1, list(range(case.context)), max_new_tokens=1,
                 context_limit=case.context)
    seed = core.step([7], [1], max_batch_tokens=case.context,
                     max_batch_seqs=1, max_prefill_tokens=case.context)
    if seed.batch_size != 1:
      raise RuntimeError("native warm-prefix seed was not admitted")
  for rid in range(1, case.requests + 1):
    core.enqueue(rid, case.prompt(rid), max_new_tokens=2,
                 context_limit=case.context + 1)
  if case.phase == "decode":
    setup = core.step([100] * case.requests, [1] * case.requests,
                      max_batch_tokens=case.requests * case.context,
                      max_batch_seqs=case.requests,
                      max_prefill_tokens=case.requests * case.context)
    if setup.batch_size != case.requests:
      raise RuntimeError("native decode setup prefill did not admit the full batch")


def cpp_once(core: SchedulerCore, case: Case, resources: NativeSchedulerResources | None):
  start = time.perf_counter_ns()
  plan = core.plan(max_batch_tokens=case.input_tokens, max_batch_seqs=case.requests,
                   max_prefill_tokens=case.input_tokens)
  plan_end = time.perf_counter_ns()
  packet = plan.packet
  packet_end = time.perf_counter_ns()
  if resources is not None:
    event = resources.materialize_page_table(packet, core.config())
    if event is not None:
      event.synchronize()
  ready_end = time.perf_counter_ns()
  signature = (plan.size, tuple(packet["prefix_lens"]), tuple(packet["extend_lens"]))
  if signature != case.signature():
    raise RuntimeError(f"native batch differs from intended workload: {signature} != {case.signature()}")
  plan.abort()
  return ((plan_end - start) / 1_000_000,
          (packet_end - start) / 1_000_000,
          (ready_end - start) / 1_000_000)


def run_case(case: Case, workers: int, warmup: int, repetitions: int) -> None:
  print(f"\n[{case.phase}] requests={case.requests} context={case.context} "
        f"page_tokens={case.page_tokens} capacity_pages={case.capacity_pages}")
  scheduler, manager = make_python_scheduler(case)
  if case.phase == "warm":
    python_seed_warm_cache(scheduler, manager, case)
  python_samples = [python_once(scheduler, manager, case)
                    for _ in range(warmup + repetitions)]
  print("Python schedule() host: ", describe([s[0] for s in python_samples], warmup))
  print("Python schedule() ready:", describe([s[1] for s in python_samples], warmup))

  config = cpp_config(case, workers)
  with SchedulerCore(config) as core:
    populate_cpp(core, case)
    probes_before = core.stats()["parallel_probe_batches"]
    pure_samples = [cpp_once(core, case, None) for _ in range(warmup + repetitions)]
    core.check_invariants()
    print("C++ plan() only:       ", describe([s[0] for s in pure_samples], warmup))
    print("C++ plan() + packet:   ", describe([s[1] for s in pure_samples], warmup))
    print("C++ timed probe batches:", core.stats()["parallel_probe_batches"] - probes_before)

  resources = make_cpp_resources(case)
  with SchedulerCore(config, resources=resources) as core:
    populate_cpp(core, case)
    bound_samples = [cpp_once(core, case, resources) for _ in range(warmup + repetitions)]
    core.check_invariants()
    print("C++ bound plan():      ", describe([s[0] for s in bound_samples], warmup))
    print("C++ bound + packet:    ", describe([s[1] for s in bound_samples], warmup))
    print("C++ bound + GPU table: ", describe([s[2] for s in bound_samples], warmup))
  cpu_ratio = median_ms([s[0] for s in python_samples], warmup) / \
      median_ms([s[0] for s in pure_samples], warmup)
  table_ratio = median_ms([s[1] for s in python_samples], warmup) / \
      median_ms([s[2] for s in bound_samples], warmup)
  print(f"Python host / C++ plan: {cpu_ratio:.2f}x; "
        f"Python ready / C++ bound+GPU-table: {table_ratio:.2f}x")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--phase", choices=("cold", "warm", "decode", "all"), default="all")
  parser.add_argument("--requests", type=int, default=32)
  parser.add_argument("--context", type=int, default=128)
  parser.add_argument("--page-tokens", type=int, default=16)
  parser.add_argument("--cpp-workers", type=int, default=0,
                      help="0 = auto, 1 = serial, 2..32 = worker limit")
  parser.add_argument("--warmup", type=int, default=2)
  parser.add_argument("--repetitions", type=int, default=10)
  args = parser.parse_args()
  if not torch.cuda.is_available():
    parser.error("this comparison requires CUDA for the current Python KVCacheManager")
  if not is_available():
    parser.error("native scheduler is unavailable; build it with python csrc/scheduler/build.py")
  if args.requests < 1 or args.context < 1 or args.page_tokens < 1 or args.repetitions < 1 or \
      args.warmup < 0 or args.cpp_workers < 0:
    parser.error("requests, context, page-tokens and repetitions must be positive")
  if args.context % args.page_tokens:
    parser.error("context must be divisible by page-tokens for warm/decode parity")
  torch.set_num_threads(1)
  phases = ("cold", "warm", "decode") if args.phase == "all" else (args.phase,)
  for phase in phases:
    run_case(make_case(phase, args.requests, args.context, args.page_tokens),
             args.cpp_workers, args.warmup, args.repetitions)


if __name__ == "__main__":
  main()
