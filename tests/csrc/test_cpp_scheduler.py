"""Fast CPU tests for the C++20 `miniinfer_scheduler` binding, `upload_packed`, and repo hygiene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from miniinfer.engine.cpp_control_plane import load_native, upload_packed

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_rust_control_plane_leftovers():
  assert not (REPO_ROOT / "miniinfer-engine").exists()
  assert not (REPO_ROOT / "miniinfer_engine.so").exists()
  forbidden = ("rust_binding", "rust_control_plane", "miniinfer_engine")
  for py in (REPO_ROOT / "miniinfer").rglob("*.py"):
    text = py.read_text(encoding="utf-8", errors="ignore")
    for sym in forbidden:
      assert sym not in text, f"Stale Rust symbol {sym!r} found in {py}"


def test_upload_packed_roundtrip_cpu():
  arrs = [
    np.array([1, 2, 3, 4], dtype=np.int64),
    np.array([10, 20, 30], dtype=np.int32),
    np.array([], dtype=np.int32),
    np.array([7], dtype=np.int64),
  ]
  tensors = upload_packed(arrs, torch.device("cpu"))
  assert len(tensors) == len(arrs)
  for arr, t in zip(arrs, tensors):
    assert t.shape == arr.shape
    assert np.array_equal(t.numpy(), arr)


def test_cpp_scheduler_swa_replayable_and_namespace_isolation():
  ms = load_native()
  cfg = ms.SchedulerConfig()
  cfg.prefix_granularity = 16
  cfg.max_scheduled_tokens = 128
  cfg.max_batch_size = 4
  cfg.num_lcm_blocks = 16

  g_full = ms.CacheGroupConfig()
  g_full.kind = ms.AttnKind.Full
  g_full.block_granularity = 16
  g_full.slots_per_parent = 2

  g_swa = ms.CacheGroupConfig()
  g_swa.kind = ms.AttnKind.SlidingWindow
  g_swa.block_granularity = 16
  g_swa.sliding_window_tokens = 16
  g_swa.slots_per_parent = 2
  g_swa.replayable = True

  cfg.cache_groups = [g_full, g_swa]
  sched = ms.Scheduler(cfg)

  base = list(range(1, 49))
  r1 = ms.RequestSpec()
  r1.request_id = "r1"
  r1.tokens = base
  r1.max_new_tokens = 1
  r1.namespace_id = 10
  sched.submit(r1)

  p1 = sched.next_execution_plan(100)
  assert len(p1.prefills) == 1
  assert p1.prefills[0].already_scheduled_len == 0
  assert p1.prefills[0].replay_len == 0

  ev1 = ms.ForwardResultEvent()
  ev1.request_id = "r1"
  ev1.sampled_tokens = [999]
  ev1.finished = True
  sched.advance([ev1])

  # Same namespace: hits 48 tokens in Full KV, re-feeds 16 tokens for replayable SWA.
  r2 = ms.RequestSpec()
  r2.request_id = "r2"
  r2.tokens = base + [701, 702]
  r2.max_new_tokens = 1
  r2.namespace_id = 10
  sched.submit(r2)
  p2 = sched.next_execution_plan(200)
  assert len(p2.prefills) == 1
  assert p2.prefills[0].replay_len == 16
  assert p2.prefills[0].already_scheduled_len == 32
  assert p2.prefills[0].extend_len == 18

  # Different namespace: zero hit.
  r3 = ms.RequestSpec()
  r3.request_id = "r3"
  r3.tokens = base + [701, 702]
  r3.max_new_tokens = 1
  r3.namespace_id = 20
  sched.submit(r3)
  ev2 = ms.ForwardResultEvent()
  ev2.request_id = "r2"
  ev2.sampled_tokens = [998]
  ev2.finished = True
  sched.advance([ev2])
  p3 = sched.next_execution_plan(300)
  assert len(p3.prefills) == 1
  assert p3.prefills[0].already_scheduled_len == 0
  assert p3.prefills[0].replay_len == 0


def test_cpp_scheduler_reposition_and_soft_ttl():
  ms = load_native()
  cfg = ms.SchedulerConfig()
  cfg.prefix_granularity = 16
  cfg.max_scheduled_tokens = 128
  cfg.max_batch_size = 4
  cfg.num_lcm_blocks = 12
  g = ms.CacheGroupConfig()
  g.kind = ms.AttnKind.Full
  g.block_granularity = 16
  g.slots_per_parent = 1
  cfg.cache_groups = [g]
  sched = ms.Scheduler(cfg)

  prompt = list(range(1, 49))
  r1 = ms.RequestSpec()
  r1.request_id = "r1"
  r1.tokens = prompt
  r1.max_new_tokens = 1
  r1.namespace_id = 1
  sched.submit(r1)
  sched.next_execution_plan(10)
  ev = ms.ForwardResultEvent()
  ev.request_id = "r1"
  ev.sampled_tokens = [42]
  ev.finished = True
  sched.advance([ev])

  # Reposition [0..16) + [32..48) -> dst_ns=2 with reclaim_source=True.
  keep = list(range(16)) + list(range(32, 48))
  assert sched.request_reposition(1, prompt, keep, 2, True, 20)
  assert sched.get_namespace_meta(2).lossy_depth == 1
  assert sched.get_namespace_meta(1).tier == 0

  # Set soft TTL on dst_ns=2.
  m = sched.get_namespace_meta(2)
  m.tier = 2
  m.retain_until_ns = 1000
  sched.set_namespace_meta(2, m)

  plan = sched.next_execution_plan(30)
  assert len(plan.repos_ops) == 1
  assert plan.repos_ops[0].src_count() == 3
  assert plan.repos_ops[0].dst_count() == 2


def test_cpp_scheduler_block_tables_readonly_cow_numpy():
  ms = load_native()
  cfg = ms.SchedulerConfig()
  cfg.prefix_granularity = 16
  cfg.max_scheduled_tokens = 32
  cfg.max_batch_size = 4
  cfg.num_lcm_blocks = 32

  g_full = ms.CacheGroupConfig()
  g_full.kind = ms.AttnKind.Full
  g_full.block_granularity = 16
  g_full.slots_per_parent = 2

  g_swa = ms.CacheGroupConfig()
  g_swa.kind = ms.AttnKind.SlidingWindow
  g_swa.block_granularity = 16
  g_swa.sliding_window_tokens = 32
  g_swa.slots_per_parent = 2
  g_swa.replayable = False

  cfg.cache_groups = [g_full, g_swa]
  sched = ms.Scheduler(cfg)

  r1 = ms.RequestSpec()
  r1.request_id = "r1"
  r1.tokens = list(range(1, 97))
  r1.max_new_tokens = 1
  r1.namespace_id = 3
  sched.submit(r1)

  p1 = sched.next_execution_plan(10)
  bt_full_1, bt_swa_1 = p1.prefills[0].block_tables
  assert isinstance(bt_full_1, np.ndarray) and bt_full_1.dtype == np.int32
  assert not bt_full_1.flags.writeable
  swa1_copy = bt_swa_1.copy()

  ev = ms.ForwardResultEvent()
  ev.request_id = "r1"
  ev.sampled_tokens = []
  ev.finished = False
  sched.advance([ev])

  p2 = sched.next_execution_plan(20)
  bt_full_2, _ = p2.prefills[0].block_tables
  # Full group did not mutate -> shares underlying buffer across chunks.
  assert bt_full_1.__array_interface__["data"][0] == bt_full_2.__array_interface__["data"][0]
  sched.advance([ev])

  p3 = sched.next_execution_plan(30)
  _, bt_swa_3 = p3.prefills[0].block_tables
  # SWA reclaimed slot 0 on chunk 3, but chunk 1's view stays immutable via COW.
  assert int(bt_swa_3[0]) == 0
  assert np.array_equal(bt_swa_1, swa1_copy) and int(bt_swa_1[0]) != 0


def test_cpp_scheduler_overlap_depth_and_inflight_flag():
  ms = load_native()
  cfg = ms.SchedulerConfig()
  cfg.prefix_granularity = 16
  cfg.max_scheduled_tokens = 128
  cfg.max_batch_size = 4
  cfg.num_lcm_blocks = 16
  cfg.overlap_depth = 1
  cfg.enable_mixed_prefill_decode = False

  g = ms.CacheGroupConfig()
  g.kind = ms.AttnKind.Full
  g.block_granularity = 16
  g.slots_per_parent = 1
  cfg.cache_groups = [g]
  sched = ms.Scheduler(cfg)

  r = ms.RequestSpec()
  r.request_id = "o1"
  r.tokens = list(range(1, 17))
  r.max_new_tokens = 3
  sched.submit(r)

  p0 = sched.next_execution_plan(10)
  assert len(p0.prefills) == 1
  ev0 = ms.ForwardResultEvent()
  ev0.request_id = "o1"
  ev0.sampled_tokens = [42]
  ev0.finished = False
  sched.advance([ev0])

  d1 = sched.next_execution_plan(20)
  assert len(d1.decodes) == 1 and not d1.decodes[0].input_from_inflight
  d2 = sched.next_execution_plan(30)
  assert len(d2.decodes) == 1 and d2.decodes[0].input_from_inflight
  assert d2.decodes[0].seq_len == d1.decodes[0].seq_len + 1
