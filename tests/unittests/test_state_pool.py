"""Unit tests for the hybrid-state snapshot pool.

The pool is pure bookkeeping: allocation, LRU eviction among unreferenced slots,
reference counting and save/load round-trips.  The matching rule that consumes it
lives in the prefix cache (`docs/混合模型_KV与递归状态共存的缓存设计.md`).
"""

from dataclasses import replace

import pytest
import torch

from miniinfer.kvcache.state_pool import (
  HybridStateSpec,
  StatePool,
  state_slot_copies,
  state_slot_spill_copies,
)


def _assert_legacy_compression_rejected_without_mutation(host, slot):
  """Immutable object contract: rejection precedes identity/layout/byte changes."""
  before = (
    dict(host._objects),
    dict(host._extents),
    dict(host._layouts),
    dict(host._refcount),
    host.directory_stats(),
  )
  extent = host._extents[slot]
  raw = host._arena.view(extent).clone()
  with pytest.raises(NotImplementedError, match="immutable"):
    host.compress_slot(slot)
  assert before == (
    dict(host._objects),
    dict(host._extents),
    dict(host._layouts),
    dict(host._refcount),
    host.directory_stats(),
  )
  assert torch.equal(raw, host._arena.view(extent))
  assert host.slot_layout(slot) == "fp"


def _spec(layers=2, heads=2, key_dim=4, value_dim=4, conv_dim=8, kernel=4) -> HybridStateSpec:
  return HybridStateSpec(
    num_layers=layers,
    num_value_heads=heads,
    key_head_dim=key_dim,
    value_head_dim=value_dim,
    conv_dim=conv_dim,
    conv_kernel=kernel,
  )


def test_allocate_evicts_lru_and_returns_none_when_pinned():
  pool = StatePool(_spec(), num_slots=2, device="cpu")
  first = pool.allocate()
  second = pool.allocate()
  assert {first, second} == {0, 1}
  # Pinned slots are off limits; an unreferenced snapshot is evictable (LRU).
  pool.acquire(first)
  pool.acquire(second)
  assert pool.allocate() is None

  pool.release(second)
  assert pool.allocate() == second  # evicted last-but-one, not the fresher one
  pool.acquire(second)
  pool.release(first)
  assert pool.allocate() == first


def test_refcount_guards_double_release():
  pool = StatePool(_spec(), num_slots=1, device="cpu")
  slot = pool.allocate()
  pool.acquire(slot)
  pool.release(slot)
  with pytest.raises(ValueError):
    pool.release(slot)  # second release without a matching acquire
  assert pool.free_slots == 1


def test_save_and_load_round_trip():
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  recurrent = [
    torch.randn(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.randn(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]

  slot = pool.snapshot(recurrent, conv)
  assert slot is not None

  restored_recurrent = [torch.zeros_like(state) for state in recurrent]
  restored_conv = [torch.zeros_like(state) for state in conv]
  pool.load(slot, restored_recurrent, restored_conv)

  for original, restored in zip(recurrent, restored_recurrent):
    assert torch.equal(original, restored)
  for original, restored in zip(conv, restored_conv):
    assert torch.equal(original, restored)


def test_production_state_spill_and_restore_copy_lists_are_exact_inverses():
  """The native host path uses flat copy lists, outside StateHostPool."""
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  slot = pool.allocate()
  expected = []
  for layer in range(spec.num_layers):
    recurrent = pool.recurrent(slot, layer)
    conv = pool.conv(slot, layer)
    recurrent.copy_(
      torch.arange(recurrent.numel(), dtype=recurrent.dtype).reshape_as(recurrent) + layer * 1000
    )
    conv.copy_(torch.arange(conv.numel(), dtype=conv.dtype).reshape_as(conv) + layer * 100)
    expected.extend((recurrent.clone(), conv.clone()))

  host = torch.zeros(spec.bytes_per_snapshot(), dtype=torch.uint8)
  for device_source, host_target in state_slot_spill_copies(host, pool, slot):
    host_target.copy_(device_source)
  for layer in range(spec.num_layers):
    pool.recurrent(slot, layer).zero_()
    pool.conv(slot, layer).zero_()
  for host_source, device_target in state_slot_copies(host, pool, slot):
    device_target.copy_(host_source)

  actual = []
  for layer in range(spec.num_layers):
    actual.extend((pool.recurrent(slot, layer), pool.conv(slot, layer)))
  assert all(torch.equal(want, got) for want, got in zip(expected, actual))


def test_snapshot_returns_none_when_every_slot_is_pinned():
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  states = [
    torch.zeros(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.zeros(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]

  slot = pool.snapshot(states, conv)
  pool.acquire(slot)
  assert pool.snapshot(states, conv) is None


def test_rejects_wrong_layer_count():
  spec = _spec(layers=4)
  pool = StatePool(spec, num_slots=1, device="cpu")
  with pytest.raises(ValueError):
    pool.save(0, [], [])


def test_qwen35_4b_snapshot_cost_is_documented():
  """One snapshot of a 4B-class hybrid tower is ~50 MB in fp32; that number is
  what limits snapshot granularity, so keep it visible."""
  spec = HybridStateSpec(
    num_layers=24,
    num_value_heads=32,
    key_head_dim=128,
    value_head_dim=128,
    conv_dim=8192,
    conv_kernel=4,
  )
  megabytes = spec.bytes_per_snapshot() / (1 << 20)
  assert 49 < megabytes < 51, megabytes


def _int8_spec(**kwargs) -> HybridStateSpec:
  return replace(_spec(**kwargs), recurrent_store="int8")


def test_int8_snapshot_round_trip_stays_within_the_quantization_step():
  """int8 快照：每个 (head, k-channel) 一个对称 scale，往返误差不超过半个台阶。

  运行缓冲不量化——只有快照存取各一次舍入，所以这个上界就是误差的全部来源。
  """
  spec = _int8_spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  recurrent = [
    torch.randn(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    * 3.0
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.randn(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]

  slot = pool.snapshot(recurrent, conv)
  assert slot is not None
  restored = [torch.zeros_like(state) for state in recurrent]
  restored_conv = [torch.zeros_like(state) for state in conv]
  pool.load(slot, restored, restored_conv)

  for original, got in zip(recurrent, restored):
    step = original.abs().amax(dim=-1, keepdim=True) / StatePool.QMAX  # [Hv, Dk, 1]
    assert (original - got).abs().max() <= (step / 2 + 1e-6).max()
    # 相对误差：台阶 / 幅度 ≈ 1/127
    assert (original - got).abs().max() / original.abs().max() < 0.01
  for original, got in zip(conv, restored_conv):  # conv 状态不量化
    assert torch.equal(original, got)


def test_int8_snapshot_quarter_the_pool_cost():
  """0.8B 档：fp32 每槽 ≈19.8 MB -> int8 ≈5.8 MB（含 per-channel scale），
  同预算下快照数约 3.4×；4B 档同比例。"""
  qwen35_08b = HybridStateSpec(
    num_layers=18,
    num_value_heads=16,
    key_head_dim=128,
    value_head_dim=128,
    conv_dim=6144,
    conv_kernel=4,
  )
  fp32_mb = qwen35_08b.bytes_per_snapshot() / (1 << 20)
  int8_mb = replace(qwen35_08b, recurrent_store="int8").bytes_per_snapshot() / (1 << 20)
  # recurrent 18 MiB + conv 0.84 MiB（fp32）；int8 后 recurrent 4.5 MiB + scale 0.14 MiB
  assert 18.5 < fp32_mb < 19.2, fp32_mb
  assert 5.2 < int8_mb < 5.8, int8_mb
  assert 3.3 < fp32_mb / int8_mb < 3.7


def test_unknown_recurrent_store_is_rejected():
  with pytest.raises(ValueError):
    StatePool(replace(_spec(), recurrent_store="int4"), num_slots=1, device="cpu")


def test_host_tier_spill_and_restore_round_trip():
  """L2 主机层：设备槽 spill 到 pinned 主机槽、再恢复回来，字节级一致。"""
  spec = _spec(layers=2, heads=2, key_dim=4, value_dim=4, conv_dim=8, kernel=4)
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(2)
  assert host.bytes_per_slot() > 0

  src = [
    torch.randn(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.randn(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]
  slot = pool.snapshot(src, conv)
  assert slot is not None

  host_slot = host.spill(pool, slot)
  assert host_slot is not None
  host.acquire(host_slot)
  # 目标槽清零后再恢复，验证数据确实来自主机
  for layer in range(spec.num_layers):
    pool.recurrent(slot, layer).zero_()
    pool.conv(slot, layer).zero_()
  host.restore(pool, host_slot, slot)

  restored = [torch.zeros_like(t) for t in src]
  restored_conv = [torch.zeros_like(t) for t in conv]
  pool.load(slot, restored, restored_conv)
  for original, got in zip(src, restored):
    assert torch.equal(original, got)
  for original, got in zip(conv, restored_conv):
    assert torch.equal(original, got)
  assert (host.spills, host.restores) == (1, 1)


def test_host_tier_slots_are_reference_counted():
  """主机槽与设备槽同纪律：被节点引用的槽不能被覆盖。"""
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(1)
  state = [torch.zeros(2, 4, 4) for _ in range(spec.num_layers)]
  conv = [torch.zeros(8, 4) for _ in range(spec.num_layers)]
  slot = pool.snapshot(state, conv)
  assert host.spill(pool, slot) is not None
  assert host.free_slots == 1  # 还没被节点引用：可复用
  host.acquire(0)
  assert host.free_slots == 0  # 被引用后不能再分配
  host.release(0)
  assert host.free_slots == 1


def test_allocate_consults_the_evict_hook_and_reports_exhaustion():
  """池满时的契约：钩子救不了就返回 None（让上层如实报满），绝不覆盖别人的状态。"""
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  state = [torch.zeros(2, 4, 4) for _ in range(spec.num_layers)]
  conv = [torch.zeros(8, 4) for _ in range(spec.num_layers)]
  slot = pool.snapshot(state, conv)
  pool.acquire(slot)  # 模拟 radix 节点持有该快照
  assert pool.free_slots == 0

  calls = []

  def declining() -> bool:
    calls.append(1)
    return False

  pool.set_evict_hook(declining)
  assert pool.allocate() is None
  assert calls == [1]
  assert pool.pressure_reliefs == 0

  def relieving() -> bool:
    pool.release(slot)
    return True

  pool.set_evict_hook(relieving)
  assert pool.allocate() == slot
  assert pool.pressure_reliefs == 1


def test_reclaim_tail_slots_stops_at_live_slots_and_keeps_the_last_one():
  """让位只能拿走「下标最大且无引用」的那一端，且状态区不能收成 0 长度。

  视图**不截断**（只移动可用上限）：KV 侧把字节排空后可以 `restore_tail_slots`
  原样收回，槽地址不变，不需要重切视图（反向让位的前提，见
  `test_rust_gpu_e2e_hybrid_both_ways.py`）。
  """
  spec = _spec()
  pool = StatePool(spec, num_slots=3, device="cpu")
  views = len(pool._recurrent)
  assert pool.capacity_slots == 3
  for slot in range(3):
    pool.acquire(slot)
  assert pool.live_slots() == {0, 1, 2}
  assert pool.reclaim_tail_slots(3) == 0

  pool.release(2)
  assert pool.reclaim_tail_slots(3) == 1  # 序号 1 仍被引用 ⇒ 只能让到 2 号槽
  assert pool.num_slots == 2
  assert len(pool._recurrent) == views, "views are kept for a later restore"

  pool.release(1)
  assert pool.reclaim_tail_slots(99) == 1  # 至少保留一个槽
  assert pool.num_slots == 1
  assert pool.reclaim_tail_slots(99) == 0

  # The reverse direction: the bytes are free again, so the slots come back and
  # allocation may use them (nothing was re-cut, so the addresses never moved).
  assert pool.restore_tail_slots(5) == 2
  assert pool.num_slots == 3
  assert pool.allocate() in range(3)
  assert pool.reclaim_tail_slots(1) == 1
  assert pool.restore_tail_slots(0) == 0


def test_l3_flash_spill_and_restore_round_trip(tmp_path):
  """L3：设备槽整份写成自描述记录，再读回运行缓冲/设备槽（不占 L2 槽）。"""
  from miniinfer.kvcache.tier_io import FlashExtentStore

  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  recurrent = [
    torch.arange(
      spec.num_value_heads * spec.key_head_dim * spec.value_head_dim, dtype=spec.recurrent_dtype
    ).reshape(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim)
    + layer
    for layer in range(spec.num_layers)
  ]
  conv = [
    torch.full((spec.conv_dim, spec.conv_kernel), 0.5 + layer, dtype=spec.conv_dtype)
    for layer in range(spec.num_layers)
  ]
  slot = pool.snapshot(recurrent, conv)
  assert slot is not None

  with FlashExtentStore(tmp_path / "l3", segment_bytes=1 << 20) as store:
    host = pool.enable_host_tier(1, flash=store)
    handle = host.spill_to_flash(pool, slot, key=0xABCDEF)
    assert handle is not None and host.flash_spills == 1
    assert host.flash_handles() == 1 and store.stats.records == 1
    assert store.index[0xABCDEF] is not None, "记录应带内容键（可重建目录）"

    targets_rec = [torch.zeros_like(t) for t in recurrent]
    targets_conv = [torch.zeros_like(c) for c in conv]
    host.restore_from_flash(handle, recurrent=targets_rec, conv=targets_conv)
    for layer in range(spec.num_layers):
      assert torch.equal(targets_rec[layer], recurrent[layer])
      assert torch.equal(targets_conv[layer], conv[layer])
    assert host.flash_restores == 1

    # 也能直接读回设备槽
    pool.recurrent(slot, 0).zero_()
    host.restore_from_flash(handle, device_pool=pool, device_slot=slot)
    assert torch.equal(pool.recurrent(slot, 0), recurrent[0])

    host.release_flash(handle)
    assert host.flash_handles() == 0

  # 重开存储：目录能重建，记录仍在（跨进程复用的前提）
  reopened = FlashExtentStore(tmp_path / "l3")
  assert set(reopened.scan_rebuild()) == {0xABCDEF}


def test_l3_is_honest_when_not_configured():
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(1)
  assert host.flash_available() is False
  assert host.spill_to_flash(pool, 0) is None
  with pytest.raises(RuntimeError, match="没有启用 L3"):
    host.restore_from_flash(0, recurrent=[], conv=[])


def test_slot_nbytes_matches_the_spec_formula_and_the_host_slot():
  """同一份字节数被三处使用（代价模型 / 主机槽 / spec），必须一致。"""
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  assert pool.slot_nbytes() == spec.bytes_per_snapshot()

  host = pool.enable_host_tier(1)
  assert host.bytes_per_slot() == spec.bytes_per_snapshot()
  assert pool.slot_nbytes() == host.bytes_per_slot()

  int8 = replace(spec, recurrent_store="int8")
  int8_pool = StatePool(int8, num_slots=1, device="cpu")
  assert int8_pool.slot_nbytes() == int8.bytes_per_snapshot()
  assert int8_pool.slot_nbytes() < pool.slot_nbytes()  # 低比特存储更省字节


def test_immutable_raw_state_rejects_mutable_compression_and_restores_exact_bytes():
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(1)
  recurrent = [
    torch.arange(
      spec.num_value_heads * spec.key_head_dim * spec.value_head_dim, dtype=spec.recurrent_dtype
    ).reshape(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim)
    + layer
    for layer in range(spec.num_layers)
  ]
  conv = [
    torch.arange(spec.conv_dim * spec.conv_kernel, dtype=spec.conv_dtype).reshape(
      spec.conv_dim, spec.conv_kernel
    )
    + layer
    for layer in range(spec.num_layers)
  ]
  source = pool.snapshot(recurrent, conv)
  slot = host.spill(pool, source, key=0xA, tokens=4)
  assert slot is not None
  _assert_legacy_compression_rejected_without_mutation(host, slot)
  _assert_legacy_compression_rejected_without_mutation(host, slot)
  rec = [torch.zeros_like(t) for t in recurrent]
  cv = [torch.zeros_like(t) for t in conv]
  host.restore_into(slot, rec, cv)
  assert all(torch.equal(want, got) for want, got in zip(recurrent + conv, rec + cv))


def test_immutable_raw_state_refuses_compression_while_node_pinned():
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(1)
  rec = [
    torch.ones(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.ones(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]
  source = pool.snapshot(rec, conv)
  slot = host.spill(pool, source)
  host.acquire(slot)
  _assert_legacy_compression_rejected_without_mutation(host, slot)
  assert host.free_slots == 0 and host.allocate() is None and host._refcount[slot] == 1
  restored = [torch.zeros_like(t) for t in rec]
  cv = [torch.zeros_like(t) for t in conv]
  host.restore_into(slot, restored, cv)
  assert all(torch.equal(want, got) for want, got in zip(rec + conv, restored + cv))
  host.release(slot)
  assert host.free_slots == 1


def test_raw_slot_recycling_changes_identity_and_preserves_full_extent_and_bytes():
  spec = _spec()
  pool = StatePool(spec, num_slots=3, device="cpu")
  host = pool.enable_host_tier(1)
  states = [
    torch.ones(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.ones(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]
  first = pool.snapshot(states, conv)
  next_states = [t * 7 for t in states]
  next_conv = [t * 11 for t in conv]
  second = pool.snapshot(next_states, next_conv)
  a = host.spill(pool, first, key=0xA, tokens=4)
  identity = host._objects[a]
  _assert_legacy_compression_rejected_without_mutation(host, a)
  b = host.spill(pool, second, key=0xB, tokens=4)
  assert a == b and host._objects[b] != identity and host.slot_reuses == 1
  assert host._extents[b].nbytes == host._alloc_bytes and host.slot_layout(b) == "fp"
  assert host._dir.batch_exists([0xA]) == 0 and host._dir.batch_exists([0xB]) == 1
  restored = [torch.zeros_like(t) for t in states]
  cv = [torch.zeros_like(t) for t in conv]
  host.restore(pool, b, first)
  pool.load(first, restored, cv)
  assert all(torch.equal(want, got) for want, got in zip(next_states + next_conv, restored + cv))


def test_raw_slot_free_reset_and_reuse_preserve_identity_and_restore_contract():
  spec = _spec()
  pool = StatePool(spec, num_slots=2, device="cpu")
  host = pool.enable_host_tier(1)
  states = [
    torch.ones(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.ones(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]
  first = pool.snapshot(states, conv)
  second = pool.snapshot([t * 9 for t in states], [t * 5 for t in conv])
  slot = host.spill(pool, first, key=0xA, tokens=4)
  identity = host._objects[slot]
  _assert_legacy_compression_rejected_without_mutation(host, slot)
  host.free_slot(slot)
  assert slot not in host._objects and slot not in host._extents and host.slot_layout(slot) == "fp"
  assert host._dir.batch_exists([0xA]) == 0
  reused = host.spill(pool, second, key=0xB, tokens=4)
  assert reused == slot and host._objects[reused] != identity and host.slot_layout(reused) == "fp"
  restored = [torch.zeros_like(t) for t in states]
  cv = [torch.zeros_like(t) for t in conv]
  host.restore(pool, reused, first)
  pool.load(first, restored, cv)
  assert all(
    torch.equal(want, got)
    for want, got in zip([t * 9 for t in states] + [t * 5 for t in conv], restored + cv)
  )


def test_host_tier_keeps_directory_and_arena_accounting():
  """L2 的字节在 arena、身份在目录：两套账本必须同步，且槽被引用时不可复用。"""
  spec = _spec()
  pool = StatePool(spec, num_slots=4, device="cpu")
  host = pool.enable_host_tier(2)
  states = [
    torch.zeros(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim)
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.zeros(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]
  device_slot = pool.snapshot(states, conv)
  assert device_slot is not None

  slot_a = host.spill(pool, device_slot)
  assert slot_a is not None
  host.acquire(slot_a)  # radix 拿到槽后立刻引用它：不能再被下一个快照覆盖
  stats = host.directory_stats()
  assert (stats["objects"], stats["serving"]) == (1, 1)
  assert stats["bytes"] == spec.bytes_per_snapshot()
  assert stats["arena_free"] == spec.bytes_per_snapshot(), "2 槽容量 - 1 份快照"

  slot_b = host.spill(pool, device_slot)
  assert slot_b is not None and slot_b != slot_a
  host.acquire(slot_b)
  assert host.directory_stats()["arena_free"] == 0

  # 两份都被引用：池满，且不能被覆盖
  assert host.free_slots == 0
  assert host.allocate() is None

  # 释放一份：槽被回收（目录里的对象同时摘除），下一份快照复用它
  host.release(slot_a)
  assert host.free_slots == 1
  slot_c = host.spill(pool, device_slot)
  assert slot_c == slot_a, "应复用刚释放的槽而不是新建 extent"
  host.acquire(slot_c)
  assert host.slot_reuses == 1
  assert host.directory_stats()["objects"] == 2, "被回收的对象已从目录摘除"

  host.release(slot_b)
  host.release(slot_c)
  assert host.free_slots == 2


def test_restore_into_writes_arbitrary_targets_without_a_device_slot():
  """L2 直达恢复：不占设备槽，把主机槽整份拷进「按 spec 新造」的运行缓冲。"""
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(1)
  recurrent = [
    (
      torch.arange(
        spec.num_value_heads * spec.key_head_dim * spec.value_head_dim,
        dtype=spec.recurrent_dtype,
      ).reshape(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim)
      + layer
    )
    for layer in range(spec.num_layers)
  ]
  conv = [
    torch.full((spec.conv_dim, spec.conv_kernel), 0.5 + layer, dtype=spec.conv_dtype)
    for layer in range(spec.num_layers)
  ]
  slot = pool.snapshot(recurrent, conv)
  assert slot is not None
  host_slot = host.spill(pool, slot)
  assert host_slot is not None

  # 目标缓冲按 spec 新造（等价于模型侧的 _fill_working_buffers_from_spec）
  targets_rec = [
    torch.zeros(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  targets_conv = [
    torch.zeros(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]
  host.restore_into(host_slot, targets_rec, targets_conv)

  for layer in range(spec.num_layers):
    assert torch.equal(targets_rec[layer], recurrent[layer])
    assert torch.equal(targets_conv[layer], conv[layer])
  assert host.restores == 1


def test_restore_into_rejects_bad_targets():
  """越界/错 dtype/非连续/量化存储都必须显式报错，绝不悄悄拷错。"""
  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(1)
  recurrent = [
    torch.zeros(
      spec.num_value_heads, spec.key_head_dim, spec.value_head_dim, dtype=spec.recurrent_dtype
    )
    for _ in range(spec.num_layers)
  ]
  conv = [
    torch.zeros(spec.conv_dim, spec.conv_kernel, dtype=spec.conv_dtype)
    for _ in range(spec.num_layers)
  ]
  slot = pool.snapshot(recurrent, conv)
  host_slot = host.spill(pool, slot)

  with pytest.raises(ValueError):
    host.restore_into(host_slot, [t.permute(2, 1, 0) for t in recurrent], conv)  # 非连续
  with pytest.raises(ValueError):
    host.restore_into(host_slot, recurrent, conv[:1])  # 层数不匹配
  with pytest.raises(ValueError):
    # dtype 用错 ⇒ 字节数不匹配（本测试就是照着一次真实踩坑写的）
    host.restore_into(
      host_slot,
      [t.float() for t in recurrent],
      [c.float() for c in conv],
    )

  int8_spec = replace(spec, recurrent_store="int8")
  int8_pool = StatePool(int8_spec, num_slots=1, device="cpu")
  int8_host = int8_pool.enable_host_tier(1)
  int8_slot = int8_pool.snapshot(recurrent, conv)
  int8_host_slot = int8_host.spill(int8_pool, int8_slot)
  with pytest.raises(ValueError):
    int8_host.restore_into(int8_host_slot, recurrent, conv)  # 量化存储要走 restore()


def test_sync_fallback_commits_immediately_when_transfers_are_off():
  """关闭异步时 spill 仍是同步拷贝 + 立即 commit（默认路径行为不变）。"""
  from miniinfer.kvcache.transfer import TransferEngine

  spec = _spec(layers=2, heads=2, key_dim=4, value_dim=4, conv_dim=8, kernel=4)
  device = "cuda" if torch.cuda.is_available() else "cpu"
  pool = StatePool(spec, num_slots=1, device=device)
  host = pool.enable_host_tier(2, transfers=TransferEngine(enabled=False))
  assert host._transfers_active() is False

  state = [
    torch.zeros(2, 4, 4, dtype=spec.recurrent_dtype, device=device) for _ in range(spec.num_layers)
  ]
  conv = [torch.zeros(8, 4, dtype=spec.conv_dtype, device=device) for _ in range(spec.num_layers)]
  slot = pool.snapshot(state, conv)
  host_slot = host.spill(pool, slot, key=0xABC)
  assert host_slot is not None
  assert host.pending_commits() == 0 and host.deferred_commits == 0
  assert host._dir.batch_exists([0xABC]) == 1, "同步路径写完即可命中"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 流/事件")
def test_async_spill_defers_commit_and_holds_the_device_slot():
  """异步 spill：落地前不可命中，且设备槽不许被下一个快照复用（否则会读到混血字节）。"""
  from miniinfer.kvcache.transfer import TransferEngine

  spec = _spec(layers=2, heads=2, key_dim=4, value_dim=4, conv_dim=8, kernel=4)
  pool = StatePool(spec, num_slots=1, device="cuda")
  host = pool.enable_host_tier(2, transfers=TransferEngine(enabled=True))
  assert host._transfers_active()

  src = [
    torch.randn(2, 4, 4, dtype=spec.recurrent_dtype, device="cuda") for _ in range(spec.num_layers)
  ]
  conv = [torch.randn(8, 4, dtype=spec.conv_dtype, device="cuda") for _ in range(spec.num_layers)]
  slot = pool.snapshot(src, conv)
  assert slot is not None
  pool.acquire(slot)  # radix 节点指向这份快照（引用计数来自它）

  host_slot = host.spill(pool, slot, key=0xABC)
  assert host_slot is not None
  before_refs = dict(host._refcount)
  before_stats = host.directory_stats()
  with pytest.raises(ValueError, match="Writing.*expected Serving"):
    host.acquire(host_slot)  # Writing is not a cache hit or a pinnable object.
  assert host._refcount == before_refs and host.directory_stats() == before_stats
  assert host._refcount.get(host_slot, 0) == 0
  pool.release(slot)  # D2H source hold remains until true completion/ACK.

  assert host.pending_commits() == 1 and host.deferred_commits == 1
  assert host._dir.batch_exists([0xABC]) == 0, "writing 的对象不得被命中"
  assert pool.allocate() is None, "在飞拷贝期间设备槽不得被复用"

  host.restore(pool, host_slot, slot)  # 命中未完成的槽：自己等落地
  assert host.commit_waits == 1 and host.pending_commits() == 0
  assert host._dir.batch_exists([0xABC]) == 1, "落地后必须可命中"
  host.acquire(host_slot)  # Only actual wait/commit makes the object pinnable.
  assert host._refcount[host_slot] == 1

  restored = [torch.zeros_like(t) for t in src]
  restored_conv = [torch.zeros_like(t) for t in conv]
  pool.load(slot, restored, restored_conv)
  for want, got in zip(src, restored):
    assert torch.equal(want, got), "等落地后状态必须逐字节一致"
  for want, got in zip(conv, restored_conv):
    assert torch.equal(want, got)
  assert pool.allocate() is not None, "落地后设备槽可以复用"
  host.release(host_slot)


def test_a_full_l3_is_reclaimed_or_refused_but_never_raised(tmp_path, monkeypatch):
  """L3 跑满：先按淘汰序腾地方，腾不出就如实返回 None —— 绝不把 ``tier full`` 抛进前向。

  这条是实测事故的回归：32 会话 × 6 轮、L3 预算 4 GiB 时第 218 条记录触发
  ``ValueError: tier full on Flash: need 19759104 bytes, free 7241728``，
  异常从 `spill_to_flash` 一路抛到模型 forward，整轮条件直接崩掉。
  """
  from miniinfer.kvcache.state_pool import StateHostPool
  from miniinfer.kvcache.tier_io import FlashExtentStore

  spec = _spec(layers=2, heads=2, key_dim=4, value_dim=4, conv_dim=8, kernel=4)
  slot_bytes = spec.bytes_per_snapshot()
  snapshots = 2
  # 预算恰好装 2 份（`_flash_capacity_bytes` 取 max(int(mb*2**20), 1)）
  monkeypatch.setenv("MINIINFER_TIER_FLASH_CAPACITY_MB", str(snapshots * slot_bytes / (1 << 20)))
  flash = FlashExtentStore(str(tmp_path / "l3"), segment_bytes=1 << 20)
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = StateHostPool(spec, snapshots, flash=flash)

  def spill(key: int, value: float) -> int | None:
    state = [
      torch.full((2, 4, 4), value, dtype=spec.recurrent_dtype) for _ in range(spec.num_layers)
    ]
    conv = [torch.full((8, 4), value, dtype=spec.conv_dtype) for _ in range(spec.num_layers)]
    slot = pool.snapshot(state, conv)
    pool.acquire(slot)  # radix 节点指向它（引用计数来自节点）
    handle = host.spill_to_flash(pool, slot, key=key)
    pool.release(slot)  # 写进 L3 后设备槽交还池子
    return handle

  first, second = spill(1, 1.0), spill(2, 2.0)
  assert first is not None and second is not None
  assert host.flash_full == 0 and host.flash_evicted == 0

  # 第三份：预算满 ⇒ 按目录淘汰序腾掉最旧的无引用对象，而不是抛异常
  third = spill(3, 3.0)
  assert third is not None, "L3 满时必须能淘汰旧对象或如实拒绝，不能抛"
  assert host.flash_evicted == 1 and host.flash_full == 0
  assert host.has_flash(third)
  assert not host.has_flash(first), "最旧的无引用对象应当被淘汰"

  # 被节点引用的对象不参与淘汰：只剩被引用的对象时腾不动 ⇒ 如实返回 None（+ 计数）
  host.acquire_flash(second)
  host.acquire_flash(third)
  before = host.flash_evicted
  fourth = spill(4, 4.0)
  assert fourth is None, "只剩被 pin 的对象可淘汰时必须如实拒绝，而不是抛异常"
  assert host.flash_full == 1 and host.flash_evicted == before
  assert host.has_flash(second) and host.has_flash(third), "被引用的对象不得被淘汰"

  # 引用放回去，容量就该回来了
  host.release_flash(second)
  fifth = spill(5, 5.0)
  assert fifth is not None and host.has_flash(fifth)


def test_the_same_prefix_can_live_in_l2_and_l3_without_aliasing(tmp_path, monkeypatch):
  """同一段前缀的 L2 快照与 L3 记录必须是**两个**目录对象：回收 L2 槽不得动到 L3。

  实测事故：两者共用一个内容键时，L2 槽回收会去 ``remove`` 那个被节点 pin 住的 L3 对象，
  直接抛 ``ValueError: object 1 is pinned`` 到模型 forward 里。
  """
  from miniinfer.kvcache.state_pool import StateHostPool
  from miniinfer.kvcache.tier_io import FlashExtentStore

  spec = _spec(layers=2, heads=2, key_dim=4, value_dim=4, conv_dim=8, kernel=4)
  flash = FlashExtentStore(str(tmp_path / "l3"), segment_bytes=1 << 20)
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = StateHostPool(spec, 2, flash=flash)

  state = [torch.ones(2, 4, 4, dtype=spec.recurrent_dtype) for _ in range(spec.num_layers)]
  conv = [torch.ones(8, 4, dtype=spec.conv_dtype) for _ in range(spec.num_layers)]
  slot = pool.snapshot(state, conv)
  pool.acquire(slot)

  host_slot = host.spill(pool, slot, key=7)
  assert host_slot is not None
  host.acquire(host_slot)
  handle = host.spill_to_flash(pool, slot, key=7)  # 同一个内容键，换一层
  assert handle is not None
  host.acquire_flash(handle)

  l2_object = host._objects[host_slot][0]
  l3_object = host._flash_objects[handle][0]
  assert l2_object != l3_object, "L2/L3 不得共用一个目录对象（生命周期不同）"

  host.release(host_slot)
  host.free_slot(host_slot)  # 这一句曾把 L3 对象一起删掉（然后抛 pinned）
  assert host.has_flash(handle), "L3 句柄不得被 L2 的回收带走"
  assert host._dir.object(l3_object) is not None, "L3 的目录条目必须还在"
  assert host._dir.object(l2_object) is None, "L2 的条目才应该被摘掉"


def test_the_state_pool_default_leaves_room_for_restores(monkeypatch):
  """The default slot count must leave restore slots, not just cache checkpoints.

  `state_restore_slot_available` is `handles + holds < slots`, with `handles` up to
  `snapshot_keep x live sessions` and `holds` up to `max_num_seqs`. The old 3x
  ratio (18 slots at 6 sequences) sat exactly on that bound: measured on the tool
  group, turn-3 hit tokens were 49k there versus 69k with `keep + 2` (24 slots) and
  73k with 48, i.e. the default forfeited about half the restores.
  """
  from types import SimpleNamespace

  from miniinfer.engine.llm_engine import LLMEngine

  spec = SimpleNamespace(bytes_per_snapshot=lambda: 1024)
  config = SimpleNamespace(max_num_seqs=6)
  for key in ("MINIINFER_HYBRID_STATE_SLOTS", "MINIINFER_HYBRID_STATE_SLOT_RATIO"):
    monkeypatch.delenv(key, raising=False)
  monkeypatch.setenv("MINIINFER_HYBRID_SNAPSHOT_KEEP", "2")
  assert LLMEngine.plan_state_slots(config, spec) == 24
  monkeypatch.setenv("MINIINFER_HYBRID_SNAPSHOT_KEEP", "4")
  assert LLMEngine.plan_state_slots(config, spec) == 36
  # The explicit ratio knob still wins over the derived value.
  monkeypatch.setenv("MINIINFER_HYBRID_STATE_SLOT_RATIO", "3")
  assert LLMEngine.plan_state_slots(config, spec) == 18
