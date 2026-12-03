"""Extract copy/forward concurrency from a diagnostic PyTorch Chrome trace.

python benchmark/analyze_maintenance_trace.py TRACE --page-bytes N --output OUT
Profiler timings are diagnostic, never substituted for serving throughput.
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def plot_timeline(kernels, copies, maps, forward, streams, output):
  """Standalone measured timeline; small-copy markers in overview only."""
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.lines import Line2D
  from matplotlib.patches import Patch

  start = min(e["ts"] for e in copies)
  lanes = [
    (
      [e for e in kernels if e["args"]["stream"] == forward and "flashinfer::" not in e["name"]],
      "Forward: other kernels",
      "#475569",
    ),
    (
      [e for e in kernels if e["args"]["stream"] == forward and "flashinfer::" in e["name"]],
      "Forward: attention",
      "#2563eb",
    ),
    (copies, "Maintenance: D2D", "#059669"),
    (maps, "Maintenance: map H2D", "#d97706"),
  ]
  end = max(e["ts"] + e["dur"] for e in copies + maps) - start
  later = copies[2]["ts"] - start if len(copies) > 2 else end / 2
  windows = [
    (0, end + 1000, 1000, "Full maintenance window (copy submission markers)"),
    (-10, 70, 1, "First copy pair: overlap with other forward kernels"),
    (later - 20, later + 120, 1, "Later copy and map publication: device gap"),
  ]
  fig, axes = plt.subplots(3, 1, figsize=(13.2, 7.8), layout="constrained")
  for index, (ax, (lo, hi, unit, title)) in enumerate(zip(axes, windows)):
    for y, (events, label, color) in enumerate(lanes):
      spans = [
        ((e["ts"] - start) / unit, e["dur"] / unit)
        for e in events
        if e["ts"] + e["dur"] - start >= lo and e["ts"] - start <= hi
      ]
      ax.broken_barh(spans, (y - 0.28, 0.56), facecolors=color, linewidth=0)
      if index == 0 and y == 2:
        ax.scatter(
          [(e["ts"] - start) / unit for e in events],
          [y] * len(events),
          marker="|",
          s=70,
          color=color,
        )
    ax.set(
      yticks=range(4),
      yticklabels=[lane[1] for lane in lanes],
      xlim=(lo / unit, hi / unit),
      ylim=(3.6, -0.6),
      title=title,
      xlabel=f"Time from first D2D ({'ms' if unit == 1000 else 'us'})",
    )
    ax.grid(axis="x", alpha=0.2)
    for side in ("top", "right"):
      ax.spines[side].set_visible(False)
  fig.suptitle(
    "RTX 4060 Laptop | Qwen3-0.6B | 32 cached pages | diagnostic profiler trace\n"
    "True event durations; no maintenance SM kernel; throughput measured separately",
    fontsize=13,
  )
  fig.legend(
    handles=[Patch(color=color, label=label) for _, label, color in lanes]
    + [Line2D([], [], color="#059669", marker="|", linestyle="", label="D2D start (overview)")],
    loc="outside lower center",
    ncols=3,
    frameon=False,
  )
  path = Path(output)
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, metadata={"Date": None})
  plt.close(fig)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("trace")
  parser.add_argument("--page-bytes", type=int, required=True)
  parser.add_argument("--output", required=True)
  parser.add_argument("--figure", help="optional measured timeline SVG/PNG")
  args = parser.parse_args()
  events = json.loads(Path(args.trace).read_text())["traceEvents"]
  kernels = [e for e in events if e.get("cat") == "kernel" and e.get("ph") == "X"]
  attention = [e for e in kernels if "flashinfer::" in e["name"]]
  forward = Counter(e["args"]["stream"] for e in attention).most_common(1)[0][0]
  copies = [
    e
    for e in events
    if e.get("cat") == "gpu_memcpy"
    and "DtoD" in e["name"]
    and e["args"].get("bytes") == args.page_bytes
    and e["args"]["stream"] != forward
  ]
  streams = set(e["args"]["stream"] for e in copies)
  maintenance_kernels = [e for e in kernels if e["args"]["stream"] in streams]
  maps = [
    e
    for e in events
    if e.get("cat") == "gpu_memcpy"
    and "HtoD" in e["name"]
    and e["args"].get("bytes") == 8
    and e["args"]["stream"] in streams
  ]
  runtime = Counter(e["name"] for e in events if e.get("cat") == "cuda_runtime")

  def overlap(a, b):
    return max(0, min(a["ts"] + a["dur"], b["ts"] + b["dur"]) - max(a["ts"], b["ts"]))

  rows = []
  start = min(e["ts"] for e in copies)
  for copy in copies:
    intersect = [e for e in attention if e["args"]["stream"] == forward and overlap(copy, e) > 0]
    all_forward = [e for e in kernels if e["args"]["stream"] == forward and overlap(copy, e) > 0]
    publication = maintenance_kernels if maintenance_kernels else maps
    updates = [
      e
      for e in publication
      if e["ts"] >= copy["ts"] + copy["dur"] and e["args"]["stream"] == copy["args"]["stream"]
    ]
    following = min(updates, key=lambda e: e["ts"]) if updates else None
    rows.append(
      dict(
        start_us=copy["ts"] - start,
        copy_us=copy["dur"],
        payload_bytes=copy["args"]["bytes"],
        nominal_read_write_bytes=2 * copy["args"]["bytes"],
        stream=copy["args"]["stream"],
        attention_overlap_us=sum(overlap(copy, e) for e in intersect),
        forward_overlap_us=sum(overlap(copy, e) for e in all_forward),
        following_map_gap_us=None
        if following is None
        else following["ts"] - copy["ts"] - copy["dur"],
      )
    )
  report = dict(
    trace=args.trace,
    diagnostic_only=True,
    forward_stream=forward,
    maintenance_streams=sorted(streams),
    pages=len(rows),
    page_bytes=args.page_bytes,
    median_copy_us=statistics.median(row["copy_us"] for row in rows),
    attention_overlapping_copies=sum(row["attention_overlap_us"] > 0 for row in rows),
    forward_overlapping_copies=sum(row["forward_overlap_us"] > 0 for row in rows),
    maintenance_sm_kernel_count=len(maintenance_kernels),
    h2d_word_copies=len(maps),
    cuda_stream_synchronize=runtime["cudaStreamSynchronize"],
    cuda_event_synchronize=runtime["cudaEventSynchronize"],
    copies=rows,
  )
  Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
  if args.figure:
    plot_timeline(kernels, copies, maps, forward, streams, args.figure)
  print(json.dumps({k: v for k, v in report.items() if k != "copies"}))


if __name__ == "__main__":
  main()
