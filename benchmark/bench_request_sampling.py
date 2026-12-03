"""Measure request-local sampling cost separately from model inference.

The global-generator implementation is a latency reference; it cannot satisfy
request isolation. A per-row generator is the semantically legal cost reference.
These distributions are equal, but different RNG implementations need not emit
identical samples. This microbenchmark is not an end-to-end performance gate.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flashinfer.sampling as sampling
import numpy as np
import torch

from miniinfer.layers.request_sampling import sample_key, sample_requests


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", required=True)
  parser.add_argument("--vocab", type=int, default=151936)
  args = parser.parse_args()
  results = []
  for n in (1, 4, 16):
    logits = torch.randn(n, args.vocab, device="cuda")
    temps = torch.full((n,), 0.8, device="cuda")
    ps = torch.full((n,), 0.9, device="cuda")
    ks = torch.full((n,), 8, dtype=torch.int64, device="cuda")
    keys = torch.tensor(
      [sample_key(42 + i, 1, 1) for i in range(n)], dtype=torch.uint64, device="cuda"
    )
    generators = [torch.Generator(device="cuda").manual_seed(42 + i) for i in range(n)]
    for filtered in (False, True):

      def global_rng():
        probs = sampling.softmax(logits, temps)
        return (
          sampling.top_k_top_p_sampling_from_probs(probs, ks, ps)
          if filtered
          else sampling.sampling_from_probs(probs)
        )

      def per_request():
        probs = sampling.softmax(logits, temps)
        return torch.cat(
          [
            sampling.top_k_top_p_sampling_from_probs(
              probs[i : i + 1], ks[i : i + 1], ps[i : i + 1], generator=generators[i]
            )
            if filtered
            else sampling.sampling_from_probs(probs[i : i + 1], generator=generators[i])
            for i in range(n)
          ]
        )

      def native_keys():
        return sample_requests(
          logits, temps, ps, ks, keys, filtered=filtered, max_top_k=8 if filtered else None
        )

      methods = dict(
        global_rng=global_rng, per_request_generator=per_request, request_keys=native_keys
      )
      for fn in methods.values():
        for _ in range(20):
          fn()
      samples = {name: [] for name in methods}
      for repeat in range(6):
        order = list(methods) if repeat % 2 else list(reversed(methods))
        for name in order:
          torch.cuda.synchronize()
          start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
          wall = time.perf_counter_ns()
          start.record()
          for _ in range(100):
            methods[name]()
          end.record()
          end.synchronize()
          samples[name].append(
            dict(
              gpu_us=start.elapsed_time(end) * 10, wall_us=(time.perf_counter_ns() - wall) / 100000
            )
          )
      results.append(
        dict(
          rows=n,
          filtered=filtered,
          samples=samples,
          median={
            name: {
              metric: float(np.median([row[metric] for row in rows]))
              for metric in ("gpu_us", "wall_us")
            }
            for name, rows in samples.items()
          },
        )
      )
  report = dict(
    device=torch.cuda.get_device_name(),
    vocab=args.vocab,
    results=results,
    sampler_sha256=hashlib.sha256(
      Path("miniinfer/layers/request_sampling.py").read_bytes()
    ).hexdigest(),
    scope="Sampler-only cost references; different RNG traces; excludes model, driver upload/future clamp, and end-to-end correctness/performance gates.",
  )
  Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
  print(
    json.dumps(
      [dict(rows=row["rows"], filtered=row["filtered"], median=row["median"]) for row in results]
    )
  )


if __name__ == "__main__":
  main()
