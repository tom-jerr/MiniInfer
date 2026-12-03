"""Paired eager sampler cost, including checked reduction and future scatter."""

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", required=True)
  parser.add_argument("--iterations", type=int, default=100)
  parser.add_argument("--pairs", type=int, default=10)
  args = parser.parse_args()
  import torch

  from miniinfer.layers.greedy_sampling import _native, checked_argmax, scatter_future

  torch.manual_seed(20261009)
  results = []
  for rows in [1, 4, 16]:
    for vocab in [4097, 151936]:
      logits = torch.randn((rows, vocab), device="cuda", dtype=torch.float16)
      slots = torch.arange(rows, device="cuda", dtype=torch.int64).flip(0)
      future = torch.empty(rows, dtype=torch.int64, device="cuda")

      def baseline():
        sampled = logits.argmax(-1)
        future.index_copy_(0, slots, sampled)
        return sampled

      def current():
        sampled = checked_argmax(logits)
        scatter_future(future, slots, sampled, vocab)
        return sampled

      assert torch.equal(baseline(), current())
      for _ in range(20):
        baseline()
        current()
      graphs = {}
      for name, fn in [("baseline", baseline), ("current", current)]:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
          for _ in range(args.iterations):
            fn()
        graphs[name] = graph
      pairs = []
      for trial in range(args.pairs):
        pair = {}
        order = ["baseline", "current"] if trial % 2 == 0 else ["current", "baseline"]
        for name in order:
          fn = baseline if name == "baseline" else current
          start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
          torch.cuda.synchronize()
          wall = time.perf_counter_ns()
          start.record()
          for _ in range(args.iterations):
            fn()
          end.record()
          end.synchronize()
          wall_us = (time.perf_counter_ns() - wall) / args.iterations / 1000
          stream_us = start.elapsed_time(end) * 1000 / args.iterations
          start.record()
          graphs[name].replay()
          end.record()
          end.synchronize()
          pair[name] = dict(
            wall_us=wall_us,
            eager_stream_us=stream_us,
            graph_device_us=start.elapsed_time(end) * 1000 / args.iterations,
          )
        pairs.append(pair)
      record = dict(
        rows=rows,
        vocab=vocab,
        pairs=pairs,
        medians={
          name: {
            metric: statistics.median(pair[name][metric] for pair in pairs)
            for metric in ["wall_us", "eager_stream_us", "graph_device_us"]
          }
          for name in ["baseline", "current"]
        },
      )
      results.append(record)
      print(json.dumps({key: record[key] for key in ["rows", "vocab", "medians"]}), flush=True)
  sources = [
    "miniinfer/layers/greedy_sampling.py",
    "miniinfer/layers/request_sampling.py",
    "miniinfer/engine/model_runner.py",
    "miniinfer/engine/rust_control_plane.py",
    "kernels/csrc/ops/greedy_sampling.cu",
    "kernels/lib/libminiinfer_kernels.so",
  ]
  evidence = dict(
    device=torch.cuda.get_device_name(),
    config=vars(args),
    results=results,
    backend="native" if _native() is not None else "triton",
    token_equality=True,
    current_sha256={
      name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources
    },
    scope="Valid logits: eager host wall/stream events include host enqueue gaps; captured-loop events isolate device cost. Neither is an end-to-end or fault-shutdown gate.",
  )
  Path(args.output).write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
  main()
