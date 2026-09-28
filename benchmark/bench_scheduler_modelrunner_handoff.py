"""Compare Python and depth-1 native scheduler work up to ModelRunner.forward.

Both sides prepare a ForwardBatch with valid GPU KV page metadata.  The model
forward itself is deliberately excluded; no speedup is inferred from a native
plan alone.  Workload setup, result processing, and resource release are outside
the timed interval.  The native path uses the tensor packet ring, not boxed FFI.

Example:
  .venv/bin/python benchmark/bench_scheduler_modelrunner_handoff.py --phase all
"""

from __future__ import annotations

import argparse
import math
import statistics
import time

import torch

try:
  from benchmark.bench_scheduler_batch import (
    Case, cpp_config, describe, make_case, make_cpp_resources,
    make_python_scheduler, populate_cpp, python_seed_warm_cache,
    python_signature, reset_python,
  )
except ModuleNotFoundError as exc:
  if exc.name != "benchmark":
    raise
  # Direct execution puts benchmark/ rather than the repository root on sys.path.
  from bench_scheduler_batch import (  # type: ignore[no-redef]
    Case, cpp_config, describe, make_case, make_cpp_resources,
    make_python_scheduler, populate_cpp, python_seed_warm_cache,
    python_signature, reset_python,
  )
from miniinfer.scheduler.model_runner_bridge import forward_batch_from_native_packet
from miniinfer.scheduler.native import SchedulerCore, is_available
from miniinfer.scheduler.packet_ring import NativePacketRing
from miniinfer.scheduler.scheduler_batch import ForwardBatch, ForwardMode, Req
from miniinfer.utils.sampling_params import SamplingParams


_ATTENTION_BACKEND = object()  # identical pointer assignment on both handoff paths


def _signature(batch: ForwardBatch, case: Case) -> tuple[int, int, int]:
  mode = ForwardMode.DECODE if case.phase == "decode" else ForwardMode.EXTEND
  if batch.forward_mode != mode:
    raise RuntimeError(f"wrong forward mode: {batch.forward_mode} != {mode}")
  if batch.batch_size != case.requests or batch.input_ids.numel() != case.input_tokens:
    raise RuntimeError("wrong request count or input token count at ModelRunner handoff")
  if batch.positions.numel() != case.input_tokens or \
      batch.out_cache_loc.numel() != case.input_tokens or \
      batch.sampling_temperatures.numel() != case.requests or \
      batch.seq_lens_int32.numel() != case.requests:
    raise RuntimeError("incomplete ModelRunner forward metadata")
  if mode.is_extend() and (batch.extend_seq_lens.numel() != case.requests or
                           batch.last_token_indices.numel() != case.requests):
    raise RuntimeError("incomplete prefill ModelRunner sampling metadata")
  return batch.batch_size, batch.input_ids.numel(), batch.max_seq_len


def python_once(scheduler, manager, case: Case) -> tuple[float, float, float]:
  requests = [Req(case.prompt(rid), SamplingParams(max_tokens=2, ignore_eos=True))
              for rid in range(1, case.requests + 1)]
  if case.phase == "decode":
    for request in requests:
      scheduler.add(request)
      setup = scheduler.schedule(torch.device("cuda"))
      if setup is None or setup.reqs != [request]:
        raise RuntimeError("Python decode setup failed")
    torch.cuda.synchronize()
    for request in requests:
      request.append_output_token(100)
  else:
    for request in requests:
      scheduler.add(request)

  torch.cuda.synchronize()
  start = time.perf_counter_ns()
  batch = scheduler.schedule(torch.device("cuda"))
  planned = time.perf_counter_ns()
  if batch is None or python_signature(batch, case) != case.signature():
    raise RuntimeError("Python scheduler admitted a different batch")
  forward_batch = ForwardBatch.init_new(batch, _ATTENTION_BACKEND)
  handed = time.perf_counter_ns()
  torch.cuda.synchronize()
  ready = time.perf_counter_ns()
  _signature(forward_batch, case)
  for request in requests:
    manager.release_request(request, is_insert=False)
  torch.cuda.synchronize()
  reset_python(scheduler)
  return ((planned - start) / 1_000_000,
          (handed - start) / 1_000_000,
          (ready - start) / 1_000_000)


def native_once(core: SchedulerCore, resources, ring: NativePacketRing,
                transfer_stream: torch.cuda.Stream, schedule_stream: torch.cuda.Stream,
                case: Case, table_path: str) -> tuple[float, float, float, float]:
  torch.cuda.synchronize()
  start = time.perf_counter_ns()
  plan = core.plan(max_batch_tokens=case.input_tokens,
                   max_batch_seqs=case.requests,
                   max_prefill_tokens=case.input_tokens)
  planned = time.perf_counter_ns()
  if plan.size != case.requests:
    raise RuntimeError(f"native scheduler admitted {plan.size} of {case.requests}")
  plan.verify()
  with plan.pack(ring) as lease:
    packed = time.perf_counter_ns()
    device_packet = lease.upload(stream=transfer_stream)
    with torch.cuda.stream(schedule_stream):
      # The legacy path rebuilds a token-width table.  The direct path gives
      # ModelRunner's attention backend the packet's page IDs directly.
      if table_path == "legacy":
        resources.materialize_packed_page_table(
          lease, device_packet, core.config(), validated=True)
      forward_batch = forward_batch_from_native_packet(
        lease, device_packet, attn_backend=_ATTENTION_BACKEND,
        direct_page_table=table_path == "direct")
      ready_event = torch.cuda.Event()
      ready_event.record(schedule_stream)
      # This benchmark has no model forward; metadata construction is its last
      # consumer.  Production must mark after forward and sampling launches.
      device_packet.mark_consumed(schedule_stream)
    handed = time.perf_counter_ns()
    ready_event.synchronize()
    ready = time.perf_counter_ns()
    _signature(forward_batch, case)
    if (forward_batch.native_block_table is None) != (table_path == "legacy"):
      raise RuntimeError("native attention page-table path did not match benchmark mode")
    expected = case.signature()
    actual = (forward_batch.batch_size,
              tuple(forward_batch.extend_prefix_lens_cpu or
                    (length - 1 for length in forward_batch.seq_lens_cpu.tolist())),
              tuple(forward_batch.extend_seq_lens_cpu or (1,) * case.requests))
    if actual != expected:
      raise RuntimeError(f"native batch differs from Python workload: {actual} != {expected}")
  plan.abort()
  return ((planned - start) / 1_000_000,
          (packed - start) / 1_000_000,
          (handed - start) / 1_000_000,
          (ready - start) / 1_000_000)


def _median(values: list[float]) -> float:
  return statistics.median(values)


def run_case(case: Case, warmup: int, repetitions: int, workers: int,
             table_path: str) -> None:
  print(f"\n[{case.phase}] requests={case.requests} context={case.context} "
        f"page_tokens={case.page_tokens}")
  scheduler, manager = make_python_scheduler(case)
  if case.phase == "warm":
    python_seed_warm_cache(scheduler, manager, case)
  python_samples = [python_once(scheduler, manager, case)
                    for _ in range(warmup + repetitions)]
  for index, label in enumerate(("Python schedule host", "Python handoff host",
                                 "Python handoff ready")):
    print(f"{label:24s} {describe([s[index] for s in python_samples], warmup)}")

  resources = make_cpp_resources(case)
  resources.direct_page_table = table_path == "direct"
  ring = NativePacketRing.from_limits(
    overlap_depth=1, max_batch_tokens=case.input_tokens,
    max_requests=case.requests, max_context_tokens=case.context + 1,
    page_tokens=case.page_tokens, reuse_device_buffers=True, device="cuda")
  transfer_stream = torch.cuda.Stream()
  schedule_stream = torch.cuda.Stream()
  with SchedulerCore(cpp_config(case, workers), resources=resources) as core:
    populate_cpp(core, case)
    native_samples = [native_once(core, resources, ring, transfer_stream,
                                  schedule_stream, case, table_path)
                      for _ in range(warmup + repetitions)]
    core.check_invariants()
  for index, label in enumerate(("C++ plan+preflight host", "C++ packed host",
                                 "C++ handoff host", "C++ handoff ready")):
    print(f"{label:24s} {describe([s[index] for s in native_samples], warmup)}")
  py_host = _median([s[1] for s in python_samples[warmup:]])
  py_ready = _median([s[2] for s in python_samples[warmup:]])
  cc_host = _median([s[2] for s in native_samples[warmup:]])
  cc_ready = _median([s[3] for s in native_samples[warmup:]])
  print(f"Python/C++ full handoff: host={py_host / cc_host:.2f}x "
        f"ready={py_ready / cc_ready:.2f}x (>1 means C++ faster)")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--phase", choices=("cold", "warm", "decode", "all"),
                      default="all")
  parser.add_argument("--requests", type=int, default=32)
  parser.add_argument("--context", type=int, default=128)
  parser.add_argument("--page-tokens", type=int, default=16)
  parser.add_argument("--warmup", type=int, default=2)
  parser.add_argument("--repetitions", type=int, default=10)
  parser.add_argument("--cpp-workers", type=int, default=0)
  parser.add_argument("--native-table-path", choices=("direct", "legacy"),
                      default="direct")
  args = parser.parse_args()
  if not torch.cuda.is_available() or not is_available():
    parser.error("CUDA and the built C++ scheduler are required")
  if min(args.requests, args.context, args.page_tokens, args.repetitions) < 1 or \
      args.warmup < 0 or args.cpp_workers < 0 or args.context % args.page_tokens:
    parser.error("invalid workload dimensions or repetition count")
  torch.set_num_threads(1)
  phases = ("cold", "warm", "decode") if args.phase == "all" else (args.phase,)
  for phase in phases:
    run_case(make_case(phase, args.requests, args.context, args.page_tokens),
             args.warmup, args.repetitions, args.cpp_workers,
             args.native_table_path)


if __name__ == "__main__":
  main()
