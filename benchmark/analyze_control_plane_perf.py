"""Paired public API evidence, with process/round clustering preserved."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--directory", default="results/chunked_refactor")
  parser.add_argument("--stem", required=True)
  parser.add_argument("--process-pairs", type=int, default=3)
  parser.add_argument("--source-manifest", required=True)
  parser.add_argument("--output", required=True)
  args = parser.parse_args()
  directory = Path(args.directory)
  paths, runs = [], []
  config = None
  for i in range(1, args.process_pairs + 1):
    run = {}
    for side in ("python", "rust"):
      path = directory / f"{args.stem}_{side}_run{i}.json"
      paths.append(path)
      run[side] = json.loads(path.read_text())
      meaningful = {
        key: value for key, value in run[side]["config"].items() if key not in ("backend", "output")
      }
      if config is None:
        config = meaningful
      if config != meaningful:
        raise ValueError("workload configuration changed between runs")
    if run["python"]["effective_pool"] != run["rust"]["effective_pool"]:
      raise ValueError("effective memory budgets differ")
    if len(run["python"]["records"]) != len(run["rust"]["records"]):
      raise ValueError("different amount of work")
    for a, b in zip(run["python"]["records"], run["rust"]["records"]):
      if a["round"] != b["round"] or a["tokens"] != b["tokens"]:
        raise ValueError("different token trace invalidates this comparison")
    runs.append(run)
  rng = np.random.default_rng(20261009)
  metrics = {}
  statistics = dict(
    wall_ms=lambda row: row["wall_s"] * 1000,
    ttft_ms=lambda row: np.mean(row["ttft_ms"]),
    tpot_ms=lambda row: np.mean(row["itl_ms"]),
    tpot_p99_ms=lambda row: np.quantile(row["itl_ms"], 0.99),
  )
  for name, statistic in statistics.items():
    values = [
      np.array(
        [
          [statistic(a), statistic(b)]
          for a, b in zip(run["python"]["records"], run["rust"]["records"])
        ]
      )
      for run in runs
    ]
    logs = [np.log(value[:, 1] / value[:, 0]) for value in values]
    draws = [
      np.mean(
        [
          rng.choice(logs[i], len(logs[i]), replace=True).mean()
          for i in rng.integers(0, len(runs), len(runs))
        ]
      )
      for _ in range(10000)
    ]
    ci = np.quantile((1 - np.exp(draws)) * 100, [0.025, 0.975]).tolist()
    metrics[name] = dict(
      reduction_pct=float((1 - np.exp(np.mean([row.mean() for row in logs]))) * 100),
      ci95_reduction_pct=ci,
      python_median_ms=float(np.median(np.concatenate([v[:, 0] for v in values]))),
      rust_median_ms=float(np.median(np.concatenate([v[:, 1] for v in values]))),
      no_regression_within_3pct=ci[0] >= -3,
      benefit_above_3pct=ci[0] > 3,
    )
  enough = len(runs) >= 3 and all(len(run["rust"]["records"]) >= 20 for run in runs)
  report = dict(
    scope="One configured public API workload; separate interleaved processes, paired prompt rounds. Not the full P7 workload matrix.",
    config=config,
    independent_process_pairs=len(runs),
    round_pairs=sum(len(run["rust"]["records"]) for run in runs),
    token_equality=True,
    effective_pool=runs[0]["rust"]["effective_pool"],
    metrics=metrics,
    statistics="Process-pair then round-pair hierarchical bootstrap; paired log ratios, 10000 draws, seed20261009.",
    sample_gate_complete=enough,
    workload_no_regression_gate=enough
    and all(row["no_regression_within_3pct"] for row in metrics.values()),
    full_goal_complete=False,
    source_manifest=args.source_manifest,
    inputs_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    limitation="Separate-process clock/thermal drift remains; TPOT p99 is an observed short-trace quantile, not a long serving-tail guarantee.",
  )
  Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
  print(json.dumps(metrics))


if __name__ == "__main__":
  main()
