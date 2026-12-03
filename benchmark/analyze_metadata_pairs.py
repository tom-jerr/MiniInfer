"""Hierarchical paired bootstrap for the metadata refactor's bounded workload."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("inputs", nargs="+")
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  runs = [json.loads(Path(path).read_text()) for path in args.inputs]
  if not all(run["token_equality"] for run in runs):
    raise ValueError("different output tokens invalidate the comparison")
  if len({run["tokens_sha256"] for run in runs}) != 1:
    raise ValueError("processes did not execute the same output trace")
  if any(run["current_sha256"] != runs[0]["current_sha256"] for run in runs):
    raise ValueError("current implementation changed between measured processes")
  if any(run["baseline_sha256"] != runs[0]["baseline_sha256"] for run in runs):
    raise ValueError("baseline changed between measured processes")
  keys = ["model", "requests", "prompt_len", "max_new", "depth", "graph", "warmup"]
  keys += [
    key for key in ["abi", "chunk", "cache", "baseline_runner_sample"] if key in runs[0]["config"]
  ]
  if any(any(run["config"][key] != runs[0]["config"][key] for key in keys) for run in runs):
    raise ValueError("workload configuration changed between processes")
  metrics = {}
  transforms = dict(
    wall_ms=lambda p: p["wall_ms"],
    ttft_ms=lambda p: np.mean(p["ttft_ms"]),
    tpot_ms=lambda p: np.mean(p["tpot_ms"]),
    tpot_p99_ms=lambda p: np.quantile(p["tpot_ms"], 0.99),
  )
  rng = np.random.default_rng(20261009)
  for name, statistic in transforms.items():
    values = [
      np.array(
        [[statistic(pair[side]) for side in ["baseline", "current"]] for pair in run["pairs"]]
      )
      for run in runs
    ]
    logs = [np.log(value[:, 1] / value[:, 0]) for value in values]
    mean = np.mean([value.mean() for value in logs])
    draws = []
    for _ in range(10000):
      process_ids = rng.integers(0, len(runs), len(runs))
      draws.append(
        np.mean([rng.choice(logs[i], len(logs[i]), replace=True).mean() for i in process_ids])
      )
    gains = (1 - np.exp(draws)) * 100
    lower, upper = np.quantile(gains, [0.025, 0.975])
    metrics[name] = dict(
      reduction_pct=float((1 - np.exp(mean)) * 100),
      ci95_reduction_pct=[float(lower), float(upper)],
      baseline_median_ms=float(np.median(np.concatenate([value[:, 0] for value in values]))),
      current_median_ms=float(np.median(np.concatenate([value[:, 1] for value in values]))),
      no_regression_within_3pct=bool(lower >= -3),
      benefit_above_3pct=bool(lower > 3),
    )
  enough = len(runs) >= 3 and all(len(run["pairs"]) >= 20 for run in runs)
  evidence = dict(
    scope=f"One dense fixed cold-prefix workload against ABI{runs[0]['config'].get('abi', 4)} baseline; not the five-workload/P7 gate.",
    inputs=args.inputs,
    independent_processes=len(runs),
    pairs=sum(len(run["pairs"]) for run in runs),
    config={key: runs[0]["config"][key] for key in keys},
    token_equality=True,
    statistics="paired log ratios; hierarchical bootstrap over processes then within-process pairs; seed 20261009, 10000 draws",
    metrics=metrics,
    sample_gate_complete=enough,
    workload_no_regression_gate=bool(
      enough and all(metric["no_regression_within_3pct"] for metric in metrics.values())
    ),
    workload_benefit_gate=bool(enough and metrics["wall_ms"]["benefit_above_3pct"]),
    full_goal_complete=False,
    limitation="TPOT p99 is the observed per-trace quantile over 31 token intervals per request; larger traffic traces are still required.",
  )
  Path(args.output).write_text(json.dumps(evidence, indent=2) + "\n")
  print(json.dumps(evidence["metrics"]))


if __name__ == "__main__":
  main()
