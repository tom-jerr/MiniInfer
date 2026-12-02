"""Batch buckets for the CUDA-graph decode paths (dense + hybrid).

A decode step replays the *smallest captured bucket* that fits the real batch,
and a replay keeps the captured launch geometry — so every padded row is work
the step pays for and does not need. Powers of two only (the previous
behaviour) make a 17-row step replay the 32-row graph, i.e. ~1.9x the GEMM and
attention work it actually has; the profile of this box shows the decode phase
is dominated by those rows (`results/profile_phases.json`: 84% of GPU time in
two tiny-M GEMMs at batch 4), so above eight rows the set steps by
``MINIINFER_GRAPH_BUCKET_STEP`` (default 0 = powers of two, unchanged) and a
high-concurrency config pays at most ``step - 1`` padded rows.

Cost of a denser set: one capture per bucket, and a capture owns static buffers
dominated by ``batch_size x vocab`` logits (bf16, vocab 151936: ~0.29 MiB per
row). The set is therefore capped by total padded rows as well as by the number
of captures; the step coarsens until both fit.
"""

from __future__ import annotations

import os

#: ``0`` (default) = powers of two: the historical behaviour. Any positive value
#: adds that stepping above :data:`FINE_UP_TO` rows.
STEP_ENV = "MINIINFER_GRAPH_BUCKET_STEP"

#: Rows up to this size always use powers of two: the padding there is at most
#: 100% of one row and an extra capture is not worth it.
FINE_UP_TO = 8

#: Capture-count cap (graph objects, their launch descriptors) ...
MAX_BUCKETS = 20

#: ... and a cap on summed bucket rows, i.e. the static-buffer footprint of the
#: whole set (~0.29 MiB per row of bf16 logits at the vocabularies used here).
MAX_BUCKET_ROWS = 768


def graph_bucket_sizes(max_batch_size: int) -> list[int]:
  """Batch sizes to capture for ``max_batch_size`` concurrent rows.

  Always ascending and always contains every power of two up to
  :data:`FINE_UP_TO`; contains ``max_batch_size`` whenever a coarse bucket would
  otherwise exceed it.
  """
  max_bs = max(1, int(max_batch_size))
  step = max(0, int(os.environ.get(STEP_ENV, "0") or 0))
  powers = _powers_of_two(max_bs)
  if step == 0 or max_bs <= FINE_UP_TO:
    return powers

  reference = worst_padding_ratio(powers, max_bs)
  while step < max_bs:
    candidate = _stepped(powers, max_bs, step)
    # Caps first: a set that does not fit is not selectable at this step.
    if len(candidate) <= MAX_BUCKETS and sum(candidate) <= MAX_BUCKET_ROWS:
      # ... then quality: coarsening past the point where a step beats powers
      # of two would pad *worse* than the default (a 17-row step in a 72-row
      # bucket), so stop and keep the default set.
      if worst_padding_ratio(candidate, max_bs) < reference:
        return candidate
      break
    step *= 2
  return powers


def _powers_of_two(max_bs: int) -> list[int]:
  sizes, size = [], 1
  while size <= max_bs:
    sizes.append(size)
    size *= 2
  if sizes[-1] < max_bs:
    sizes.append(max_bs)
  return sizes


def _stepped(powers: list[int], max_bs: int, step: int) -> list[int]:
  fine = [size for size in powers if size <= FINE_UP_TO]
  sizes = list(fine)
  size = fine[-1] + step
  while size < max_bs:
    sizes.append(size)
    size += step
  if sizes[-1] != max_bs:
    sizes.append(max_bs)
  return sizes


def worst_padding_ratio(sizes: list[int], max_bs: int) -> float:
  """Worst ``bucket / batch`` over every batch from 1 to ``max_bs`` rows."""
  worst = 1.0
  for batch in range(1, max_bs + 1):
    worst = max(worst, padded_bucket(sizes, batch) / batch)
  return worst


def padded_bucket(sizes: list[int], batch_size: int) -> int:
  """Smallest bucket in ``sizes`` that holds ``batch_size`` rows.

  ``sizes`` must be ascending (``graph_bucket_sizes`` guarantees it). A batch
  larger than every bucket returns the largest one, so the caller reports the
  missing capture instead of running a smaller graph on unscheduled rows.
  """
  if batch_size <= 0 or not sizes:
    return sizes[0] if sizes else 1
  for size in sizes:
    if size >= batch_size:
      return size
  return sizes[-1]
