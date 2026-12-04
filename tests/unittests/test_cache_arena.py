"""Unit tests for TokenSpeed-style unified byte CacheArena (Full + SWA + MambaState)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from miniinfer.engine.cpp_control_plane import load_native
from miniinfer.kvcache.cache_arena import (
  CacheArena,
  CacheGroupSpec,
  CacheMemoryPlan,
  bind_cache_groups,
)
from miniinfer.layers.attention import AttentionImpl


def _make_hybrid_specs() -> list[CacheGroupSpec]:
  return [
    CacheGroupSpec(
      group_id="full_kv",
      family="history",
      retention="full_history",
      layer_ids=(0, 3),
      rows_per_page=16,
      num_kv_heads=2,
      head_dim=32,
      kv_dtype=torch.float16,
    ),
    CacheGroupSpec(
      group_id="swa_kv",
      family="history",
      retention="sliding_window",
      layer_ids=(1,),
      rows_per_page=16,
      sliding_window_tokens=64,
      replayable=True,
      num_kv_heads=2,
      head_dim=32,
      kv_dtype=torch.float16,
    ),
    CacheGroupSpec(
      group_id="gdn_state",
      family="state",
      retention="full_history",
      layer_ids=(2,),
      checkpoint_granularity=16,
      num_value_heads=4,
      key_head_dim=16,
      value_head_dim=16,
      conv_dim=32,
      conv_kernel=4,
      recurrent_dtype=torch.float32,
      conv_dtype=torch.float16,
    ),
  ]


def test_cache_arena_lcm_layout_views_and_zero_blocks():
  specs = _make_hybrid_specs()
  # Full (2 layers) = 8192 B, SWA (1 layer) = 4096 B, State (1 layer) = 4352 -> LCM aligned.
  plan = CacheMemoryPlan.from_specs(specs, arena_bytes=16 * 1024 * 1024)
  assert plan.num_lcm_blocks >= 2
  device = "cuda" if torch.cuda.is_available() else "cpu"
  arena = CacheArena(plan, device=device)

  # Single contiguous uint8 allocation backing every view.
  assert arena.buffer.dtype == torch.uint8
  assert arena.buffer.numel() == plan.total_bytes

  # All views share the exact underlying storage pointer of arena.buffer.
  buf_ptr = arena.buffer.data_ptr()
  for lid in (0, 1, 3):
    k_v, v_v = arena.get_kv_buffer(lid)
    assert k_v.untyped_storage().data_ptr() == buf_ptr
    assert v_v.untyped_storage().data_ptr() == buf_ptr
  conv_v, rec_v = arena.get_state_buffers(2)
  assert conv_v.untyped_storage().data_ptr() == buf_ptr
  assert rec_v.untyped_storage().data_ptr() == buf_ptr

  # Verify set_kv_buffer writes exact tokens without corrupting neighboring slots.
  loc = torch.tensor([16, 17, 32], dtype=torch.int64, device=device)  # page 1 off 0,1; page 2 off 0
  k_in = torch.randn((3, 2, 32), dtype=torch.float16, device=device)
  v_in = torch.randn((3, 2, 32), dtype=torch.float16, device=device)
  arena.set_kv_buffer(0, loc, k_in, v_in)
  k0, v0 = arena.get_kv_buffer(0)
  assert torch.allclose(k0[1, 0], k_in[0])
  assert torch.allclose(k0[1, 1], k_in[1])
  assert torch.allclose(v0[2, 0], v_in[2])
  # Layer 3 (same full_kv group) must remain zero.
  k3, _ = arena.get_kv_buffer(3)
  assert torch.count_nonzero(k3[1]) == 0

  # Cross-group parent reuse: fill parent 1 bytes, then zero_blocks on gdn_state child slots.
  g_state = plan.groups[2]
  p1_start = plan.lcm_block_bytes
  arena.buffer[p1_start : p1_start + plan.lcm_block_bytes].fill_(0x5A)
  child_ids = list(range(1, g_state.slots_per_parent + 1))  # all slots of parent 1
  arena.zero_blocks(2, child_ids)
  assert torch.count_nonzero(arena.buffer[p1_start : p1_start + plan.lcm_block_bytes]) == 0


def test_bind_cache_groups_and_swa_validation():
  specs = _make_hybrid_specs()
  plan = CacheMemoryPlan.from_specs(specs, arena_bytes=16 * 1024 * 1024)
  arena = CacheArena(plan, device="cpu")

  class DummyModel(nn.Module):
    def __init__(self, swa_win: int):
      super().__init__()
      self.a0 = AttentionImpl(4, 32, 0.1, num_kv_heads=2, layer_id=0)
      self.a1 = AttentionImpl(4, 32, 0.1, num_kv_heads=2, layer_id=1)
      self.a1.sliding_window_size = swa_win
      self.a3 = AttentionImpl(4, 32, 0.1, num_kv_heads=2, layer_id=3)

  ok_model = DummyModel(swa_win=63)
  assert bind_cache_groups(ok_model, arena) == 3
  assert ok_model.a0.cache_group_id == "full_kv" and ok_model.a0.cache_group_index == 0
  assert ok_model.a1.cache_group_id == "swa_kv" and ok_model.a1.cache_group_index == 1
  assert ok_model.a3.cache_group_id == "full_kv" and ok_model.a3.cache_group_index == 0

  # Full-visibility layer (-1) cannot bind to sliding_window group.
  with pytest.raises(ValueError, match="full-visibility"):
    bind_cache_groups(DummyModel(swa_win=-1), arena)

  # SWA window_left + 1 > sliding_window_tokens (64) must fail fast.
  with pytest.raises(ValueError, match="exceeds"):
    bind_cache_groups(DummyModel(swa_win=64), arena)


def test_cache_arena_wires_directly_into_cpp_scheduler():
  native = load_native()
  specs = _make_hybrid_specs()
  plan = CacheMemoryPlan.from_specs(specs, arena_bytes=16 * 1024 * 1024)
  arena = CacheArena(plan, device="cpu")

  cfg = native.SchedulerConfig()
  cfg.prefix_granularity = 16
  cfg.max_scheduled_tokens = 256
  cfg.max_batch_size = 4
  cfg.num_lcm_blocks = plan.num_lcm_blocks
  cfg.cache_groups = plan.to_scheduler_group_configs(native)

  sched = native.Scheduler(cfg)
  req = native.RequestSpec()
  req.request_id = "r1"
  req.tokens = list(range(1, 33))
  req.max_new_tokens = 4
  sched.submit(req)

  step_plan = sched.next_execution_plan(1000)
  assert len(step_plan.prefills) == 1
  assert len(step_plan.prefills[0].block_tables) == 3
  # Zero all fresh blocks returned by C++ Coordinator across all 3 groups.
  for g_idx, ids in enumerate(step_plan.fresh_blocks_to_zero):
    arena.zero_blocks(g_idx, ids)
