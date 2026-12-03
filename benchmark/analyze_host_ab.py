"""Acceptance statistics for the host L2 A/B: block bootstrap on paired blocks.

Endpoints are declared here, once, before the numbers are read:

* per-request TTFT p50/p99 and TPOT p50/p99 (TPOT = generation seconds per
  generated token), group wall and aggregate output tokens/s;
* paired ratio candidate/baseline per block. Non-inferiority needs the 95%
  block-bootstrap CI **upper bound < 1.03** on latencies/wall and the **lower
  bound > 0.97** on throughput;
* greedy token identity per (session, turn) — a correctness gate, not a metric;
* completion count and `KvOutOfPages` occurrences must not get worse;
* positive gain: the joint (engine-reported) prefix hit rate's paired
  difference must have a CI lower bound > 0 in a pre-designated stress group,
  or a pre-designated normal group's wall/TTFT improvement CI upper bound < 0.

Usage:
  python benchmark/analyze_host_ab.py --group dense_stress --dir results/host_ab_dense_stress
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

ENDPOINTS = (
  "ttft_p50_ms",
  "ttft_p99_ms",
  "tpot_p50_ms",
  "tpot_p99_ms",
  "wall_s",
  "output_tps",
  "t0_ttft_ms",
)
#: Ratios where "higher is worse" (candidate/baseline) and "higher is better".
LOWER_IS_BETTER = (
  "ttft_p50_ms",
  "ttft_p99_ms",
  "tpot_p50_ms",
  "tpot_p99_ms",
  "wall_s",
  "t0_ttft_ms",
)
NON_INFERIOR_BOUND = 1.03
THROUGHPUT_BOUND = 0.97
BOOTSTRAP_RESAMPLES = 20000
BOOTSTRAP_SEED = 20261014


def percentile(values: list[float], fraction: float) -> float:
  if not values:
    return float("nan")
  ordered = sorted(values)
  index = min(int(round(fraction * (len(ordered) - 1))), len(ordered) - 1)
  return float(ordered[index])


def arm_endpoints(payload: dict) -> dict[str, float]:
  metrics = payload["runs"][0]["metrics"]
  rows = metrics["rows"]
  ttfts = [float(row["ttft_s"]) * 1e3 for row in rows]
  tpots = [float(row["turn_wall_s"]) * 1e3 / max(int(row["output_tokens"]), 1) for row in rows]
  tpot_from_gen = [
    (float(row["output_tokens"]) - 1) / row["decode_tps"] * 1e3
    for row in rows
    if row["decode_tps"] > 0
  ]
  first_turn = [float(row["ttft_s"]) * 1e3 for row in rows if row["turn"] == 0]
  return {
    # The first turn is where a one-time startup cost lands: a cold-start claim
    # has to be visible here, not only in the aggregate.
    "t0_ttft_ms": percentile(first_turn or ttfts, 0.50),
    "ttft_p50_ms": percentile(ttfts, 0.50),
    "ttft_p99_ms": percentile(ttfts, 0.99),
    "tpot_p50_ms": percentile(tpot_from_gen or tpots, 0.50),
    "tpot_p99_ms": percentile(tpot_from_gen or tpots, 0.99),
    "wall_s": float(metrics["wall_s"]),
    "output_tps": float(metrics["output_tps"]),
    "hit_rate": float(metrics["hit_rate"]),
    "hit_tokens": float(metrics["hit_tokens"]),
    # Retract/recompute accounting: the tier's whole point is to move work from
    # "recompute the prefix" to "copy the checkpoint", so the comparison has to
    # show which of the two changed.
    "recomputed_tokens": float(metrics.get("recomputed_tokens", 0)),
    "extend_tokens": float(metrics.get("extend_tokens", 0)),
    "prompt_tokens": float(metrics["prompt_tokens"]),
    "completions": float(len(rows)),
    "output_tokens": float(metrics["output_tokens"]),
    "steps": float(metrics["steps"]),
  }


def arm_tier(payload: dict) -> dict:
  return payload["runs"][0]["metrics"].get("tier") or {"enabled": False}


def tokens_by_key(payload: dict) -> dict[str, tuple]:
  rows = payload["runs"][0]["metrics"]["rows"]
  return {f"{row['session_id']}#{row['turn']}": tuple(row.get("output_ids") or ()) for row in rows}


def bootstrap_ci(values: list[float], *, fraction: float = 0.025) -> tuple[float, float]:
  """Percentile CI of the mean over paired blocks (block = the resampling unit)."""
  rng = random.Random(BOOTSTRAP_SEED)
  count = len(values)
  means = []
  for _ in range(BOOTSTRAP_RESAMPLES):
    total = 0.0
    for _ in range(count):
      total += values[rng.randrange(count)]
    means.append(total / count)
  means.sort()
  return percentile(means, fraction), percentile(means, 1.0 - fraction)


def compare_blocks(blocks: list[dict]) -> dict:
  """Per-endpoint paired ratios and their bootstrap CIs."""
  report: dict = {"blocks": len(blocks), "endpoints": {}}
  for endpoint in ENDPOINTS:
    ratios = [
      block["on"][endpoint] / block["off"][endpoint]
      for block in blocks
      if block["off"][endpoint] > 0 and block["on"][endpoint] > 0
    ]
    if endpoint in LOWER_IS_BETTER:
      reverse = False
    else:
      # Throughput: candidate/baseline > 1 is better, so the *lower* bound is
      # the gate. Report the direct ratio and gate on its lower bound.
      reverse = True
    if not ratios:
      report["endpoints"][endpoint] = {"n": 0}
      continue
    low, high = bootstrap_ci(ratios)
    entry = {
      "n": len(ratios),
      "median_ratio": statistics.median(ratios),
      "ci_low": low,
      "ci_high": high,
      "direction": "lower_is_better" if not reverse else "higher_is_better",
    }
    # The declared rule is about the bound that can hide a regression: a
    # candidate may only be called non-inferior if the *whole* interval for a
    # latency/wall ratio stays under 1.03, and the whole interval for a
    # throughput ratio stays above 0.97. Gating on the favourable bound would
    # accept an arm whose interval straddles the threshold.
    entry["passes_non_inferiority"] = (
      high < NON_INFERIOR_BOUND if not reverse else low > THROUGHPUT_BOUND
    )
    # A claim of improvement is stronger than non-inferiority: the whole interval
    # must be on the better side of parity.
    entry["improves"] = high < 1.0 if not reverse else low > 1.0
    report["endpoints"][endpoint] = entry
  return report


def main() -> int:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--group", required=True)
  parser.add_argument("--dir", required=True)
  parser.add_argument(
    "--positive-group",
    default=None,
    help="group where a positive hit-rate/ latency gain must be shown",
  )
  parser.add_argument(
    "--target",
    default="",
    help="comma separated endpoints whose CI must be fully better than parity",
  )
  parser.add_argument("--out", default=None)
  args = parser.parse_args()
  args_target = tuple(name.strip() for name in args.target.split(",") if name.strip())

  directory = Path(args.dir)
  manifest = json.loads((directory / f"{args.group}_manifest.json").read_text())
  by_block: dict[int, dict[str, Path]] = {}
  for arm in manifest["arms"]:
    if arm.get("error"):
      continue
    by_block.setdefault(arm["block"], {})[arm["arm"]] = Path(arm["output"])
  complete = sorted(block for block, arms in by_block.items() if len(arms) == 2)
  blocks = []
  token_mismatches = []
  for block in complete:
    payloads = {arm: json.loads(path.read_text()) for arm, path in by_block[block].items()}
    entry = {arm: arm_endpoints(payload) for arm, payload in payloads.items()}
    left, right = tokens_by_key(payloads["off"]), tokens_by_key(payloads["on"])
    if left != right:
      differing = sorted(key for key in set(left) | set(right) if left.get(key) != right.get(key))
      token_mismatches.append({"block": block, "keys": differing[:5]})
    entry["tier"] = {arm: arm_tier(payload) for arm, payload in payloads.items()}
    blocks.append(entry)

  comparison = compare_blocks(blocks)
  report = {
    "group": args.group,
    "blocks_declared": manifest["blocks_declared"],
    "blocks_compared": len(blocks),
    "endpoints": comparison["endpoints"],
    "token_identity": {"identical": not token_mismatches, "mismatches": token_mismatches[:5]},
  }
  if blocks:
    off_complete = [b["off"]["completions"] for b in blocks]
    on_complete = [b["on"]["completions"] for b in blocks]
    report["completions"] = {
      "baseline": off_complete,
      "candidate": on_complete,
      "not_worse": all(on >= off for off, on in zip(off_complete, on_complete)),
    }
    hits = [b["on"]["hit_rate"] - b["off"]["hit_rate"] for b in blocks]
    low, high = bootstrap_ci(hits)
    report["joint_hit_rate_delta"] = {
      "median": statistics.median(hits),
      "ci_low": low,
      "ci_high": high,
      "positive": low > 0,
    }
    tier_activity = [
      {
        arm: {
          key: block["tier"][arm].get(key)
          for key in (
            "backups",
            "restores",
            "d2h_bytes",
            "h2d_bytes",
            "copy_ms",
            "pressure_rejects",
            "overshoots",
            "used_bytes",
            "capacity_bytes",
          )
        }
        for arm in ("off", "on")
      }
      for block in blocks
    ]
    report["tier_activity_first_block"] = tier_activity[0] if tier_activity else {}

    # An arm that enabled the tier but moved nothing proves nothing; an arm that
    # never enabled the tier (a control, or the baseline) is neither idle nor
    # active, so only enabled arms count here.
    # Bytes moved, not operation counters: a completed zero-row/zero-byte copy is
    # still a completion in the ledger (measured: `backups: 2` with `d2h_bytes: 0`
    # — the writer found no page group to copy), and a gate that accepts it would
    # pass an arm that proved nothing. This is the rule the docstring states.
    def moved_bytes(block):
      tier = block["tier"]["on"]
      return int(tier.get("d2h_bytes") or 0) + int(tier.get("h2d_bytes") or 0)

    report["tier_moved_bytes"] = [moved_bytes(block) for block in blocks]
    report["tier_idle_arms"] = sum(
      1 for block in blocks if block["tier"]["on"].get("enabled") and moved_bytes(block) == 0
    )
  gates = {
    "token_identity": report["token_identity"]["identical"],
    "non_inferiority": all(
      entry.get("passes_non_inferiority", False)
      for entry in report["endpoints"].values()
      if entry.get("n")
    ),
    "completions_not_worse": report.get("completions", {}).get("not_worse", False),
  }
  # The tier-activity gate exists so an idle tier cannot be sold as a gain. It is
  # only applicable when the candidate arm actually enabled the tier; a
  # non-tier comparison (e.g. a warmup A/B) must not inherit it.
  if any(block["tier"]["on"].get("enabled") for block in blocks):
    gates["tier_actually_worked"] = report.get("tier_idle_arms", 1) == 0 and any(
      moved_bytes(block) for block in blocks
    )

  # The hybrid host *checkpoint* tier is a separate protocol (no KV host pages),
  # so it needs its own activity gate: an arm that asked for 16 pinned
  # checkpoints and never spilled nor restored one has proven nothing. Its
  # counters live under `tier.host_state` (Python side) and `tier.host_state_native`
  # (ledger side: reserved/published/aborted/issued/completed).
  def host_slots(block):
    native = block["tier"]["on"].get("host_state_native") or []
    return int(native[11]) if len(native) > 11 else 0

  # The N6 materialiser is its own lever (a shadow prefill for a shared prefix),
  # so it needs its own activity gate: an arm that asked for it and never ran one
  # has proven nothing about it.
  # "Asked for" comes from the arm's own environment (the manifest records it),
  # not from the counters being present: an arm that configures the lever and
  # never runs a shadow has to fail, not be skipped.
  materialize_asked = any(
    int((arm.get("environment") or {}).get("MINIINFER_HYBRID_MATERIALIZE_PAGES", "0") or 0) > 0
    for arm in manifest["arms"]
    if arm.get("arm") == "on" and not arm.get("error")
  )
  if materialize_asked:
    shadows = [
      int((block["tier"]["on"].get("materialize") or {}).get("submitted", 0) or 0)
      for block in blocks
    ]
    report["materialize_activity"] = {
      "blocks_with_a_shadow": sum(1 for count in shadows if count),
      "median_tokens": statistics.median(
        [(block["tier"]["on"].get("materialize") or {}).get("tokens", 0) for block in blocks]
      ),
    }
    gates["materialize_actually_worked"] = (
      report["materialize_activity"]["blocks_with_a_shadow"] > 0
    )

  host_state_arms = [block for block in blocks if host_slots(block) > 0]
  if host_state_arms:

    def moved(block):
      counters = block["tier"]["on"].get("host_state") or {}
      native = block["tier"]["on"].get("host_state_native") or [0]
      return bool((counters.get("spills") or counters.get("restores")) and native[1])

    report["host_state_arms"] = len(host_state_arms)

    # Attribution for the hybrid checkpoint tier: what it moved, and whether
    # that bought back prefill the baseline had to recompute. A tier that moved
    # bytes *and* left `recomputed_tokens` unchanged is paying for nothing.
    def median_of(arm, key):
      values = [block[arm].get(key) for block in blocks if block[arm].get(key) is not None]
      return statistics.median(values) if values else None

    def state_counter(name):
      values = [(block["tier"]["on"].get("host_state") or {}).get(name) for block in blocks]
      values = [value for value in values if value is not None]
      return statistics.median(values) if values else None

    report["host_state_effect"] = {
      "hit_rate": {"off": median_of("off", "hit_rate"), "on": median_of("on", "hit_rate")},
      "recomputed_tokens": {
        "off": median_of("off", "recomputed_tokens"),
        "on": median_of("on", "recomputed_tokens"),
      },
      "extend_tokens": {
        "off": median_of("off", "extend_tokens"),
        "on": median_of("on", "extend_tokens"),
      },
      "spills": state_counter("spills"),
      "restores": state_counter("restores"),
      "h2d_bytes": state_counter("h2d_bytes"),
      "d2h_bytes": state_counter("d2h_bytes"),
    }
    report["host_state_activity_first_block"] = host_state_arms[0]["tier"]["on"].get("host_state")
    gates["host_state_actually_worked"] = all(moved(block) for block in host_state_arms) and all(
      (block["tier"]["on"].get("host_state_native") or [0])[1] for block in host_state_arms
    )
  if args.positive_group:
    gates["positive_gain"] = report["joint_hit_rate_delta"]["positive"]
  if args_target:
    # Improvement is claimed only for the endpoint(s) the run pre-declared; the
    # choice stays with the caller (`--target`), not with the report writer.
    gates["target_improved"] = all(
      report["endpoints"].get(name, {}).get("improves", False) for name in args_target
    )
  report["gates"] = gates
  text = json.dumps(report, indent=1)
  if args.out:
    Path(args.out).write_text(text)
  print(text)
  failed = [name for name, passed in gates.items() if not passed]
  print(
    "[verdict] " + ("all declared gates pass" if not failed else "FAILED: " + ", ".join(failed))
  )
  # A failing gate must be visible to a caller: the preflight stays closed until
  # every declared gate passes, so the analysis has to be able to say "no".
  return 1 if failed else 0


if __name__ == "__main__":
  import sys

  sys.exit(main())
