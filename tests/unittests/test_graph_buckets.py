"""Batch-bucket policy for the CUDA-graph decode paths.

The policy decides how much padded work a decode step pays for: a replay keeps
the captured launch geometry, so a 17-row step running a 32-row bucket does
~1.9x the work it needs. These tests pin the two properties that matter — the
default set is unchanged (powers of two), and an opt-in fine step gives at most
``step - 1`` padded rows without exceeding the capture-count/row caps.
"""

from miniinfer.engine.graph_buckets import (
  MAX_BUCKET_ROWS,
  MAX_BUCKETS,
  graph_bucket_sizes,
  padded_bucket,
  worst_padding_ratio,
)


def test_default_is_powers_of_two_with_the_max_included(monkeypatch):
  monkeypatch.delenv("MINIINFER_GRAPH_BUCKET_STEP", raising=False)
  assert graph_bucket_sizes(1) == [1]
  assert graph_bucket_sizes(8) == [1, 2, 4, 8]
  assert graph_bucket_sizes(32) == [1, 2, 4, 8, 16, 32]
  assert graph_bucket_sizes(6) == [1, 2, 4, 6]


def test_a_fine_step_only_changes_sizes_above_the_threshold(monkeypatch):
  monkeypatch.setenv("MINIINFER_GRAPH_BUCKET_STEP", "4")
  assert graph_bucket_sizes(6) == [1, 2, 4, 6]
  assert graph_bucket_sizes(16) == [1, 2, 4, 8, 12, 16]
  assert graph_bucket_sizes(32) == [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]


def test_a_step_that_can_only_coarsen_is_refused(monkeypatch):
  # 256 rows: the step-4 set breaks the caps and every coarser step pads *worse*
  # than powers of two (a 17-row batch in a 72-row bucket), so the default set is
  # kept instead of a fine-but-worse one.
  monkeypatch.setenv("MINIINFER_GRAPH_BUCKET_STEP", "4")
  assert graph_bucket_sizes(256) == [1, 2, 4, 8, 16, 32, 64, 128, 256]


def test_a_selected_set_never_pads_worse_than_the_default(monkeypatch):
  for max_bs in (8, 12, 16, 24, 32, 48, 64, 128, 256):
    monkeypatch.delenv("MINIINFER_GRAPH_BUCKET_STEP", raising=False)
    default = graph_bucket_sizes(max_bs)
    monkeypatch.setenv("MINIINFER_GRAPH_BUCKET_STEP", "4")
    chosen = graph_bucket_sizes(max_bs)
    assert chosen == sorted(set(chosen))
    assert chosen[-1] == default[-1] == max_bs or max_bs <= 8
    assert worst_padding_ratio(chosen, max_bs) <= worst_padding_ratio(default, max_bs)
    assert len(chosen) <= MAX_BUCKETS and sum(chosen) <= MAX_BUCKET_ROWS


def test_padding_takes_the_smallest_fitting_bucket():
  sizes = [1, 2, 4, 8, 12, 16]
  assert padded_bucket(sizes, 9) == 12
  assert padded_bucket(sizes, 12) == 12
  assert padded_bucket(sizes, 1) == 1
  assert padded_bucket(sizes, 0) == 1
  # A batch beyond every bucket returns the largest one, so the caller reports
  # the missing capture instead of shrinking the batch silently.
  assert padded_bucket(sizes, 99) == 16
