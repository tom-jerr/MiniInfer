"""Radix-tree state boundaries for hybrid models.

A hybrid prefix is reusable only when the matched pages **and** a recurrent-state
snapshot exist at that boundary; otherwise reuse falls back to the deepest
ancestor that has a snapshot (the root being the implicit zero state).  These
tests pin that rule, the snapshot pinning/eviction bookkeeping, and the fact that
snapshots survive node splits.
"""

import pytest
import torch

from miniinfer.kvcache.radix_cache import RadixCache
from miniinfer.kvcache.state_pool import HybridStateSpec, StatePool

PAGE = 16


def _tree(pool=None) -> RadixCache:
  return RadixCache(token_allocator=None, page_size=PAGE, state_pool=pool)


def _tokens(count: int, start: int = 0) -> list[int]:
  return list(range(start, start + count))


def _pool(slots: int = 2) -> StatePool:
  spec = HybridStateSpec(
    num_layers=1, num_value_heads=1, key_head_dim=2, value_head_dim=2, conv_dim=4, conv_kernel=4
  )
  return StatePool(spec, num_slots=slots, device="cpu")


def test_no_snapshot_falls_back_to_zero_state():
  tree = _tree()
  tree.insert(_tokens(64))
  _, node = tree.match_prefix(_tokens(64))

  assert tree.state_boundary(node, 64) == (0, None)


def test_snapshot_at_the_matched_node_is_exact_hit():
  tree = _tree()
  tree.insert(_tokens(64))
  assert tree.attach_snapshot(_tokens(64), snapshot_id=7) == 64

  _, node = tree.match_prefix(_tokens(64))
  assert tree.state_boundary(node, 64) == (64, 7)

  # Matching only a shorter (page-aligned) prefix must still find that snapshot.
  _, short = tree.match_prefix(_tokens(32))
  assert tree.state_boundary(short, 32) == (0, None)


def test_snapshot_on_an_ancestor_bounds_a_deeper_match():
  tree = _tree()
  tree.insert(_tokens(96))
  assert tree.attach_snapshot(_tokens(64), snapshot_id=3) == 64

  # 96 tokens are cached, but the state only exists at 64 -> reuse must stop there.
  _, node = tree.match_prefix(_tokens(96))
  assert tree.state_boundary(node, 96) == (64, 3)


def test_deepest_snapshot_wins():
  tree = _tree()
  tree.insert(_tokens(128))
  tree.attach_snapshot(_tokens(32), snapshot_id=1)
  tree.attach_snapshot(_tokens(96), snapshot_id=2)

  _, node = tree.match_prefix(_tokens(128))
  assert tree.state_boundary(node, 128) == (96, 2)
  _, mid = tree.match_prefix(_tokens(64))
  assert tree.state_boundary(mid, 64) == (32, 1)


def test_attach_snapshot_splits_the_node():
  tree = _tree()
  tree.insert(_tokens(64))
  tree.attach_snapshot(_tokens(32), snapshot_id=5)

  # The split must keep every token matchable.
  values, node = tree.match_prefix(_tokens(64))
  assert values.numel() == 64
  assert tree.state_boundary(node, 64) == (32, 5)
  ancestors = []
  cursor = node
  while cursor is not None:
    ancestors.append(tree.node_end(cursor))
    cursor = cursor.parent
  assert 32 in ancestors


def test_attach_snapshot_rejects_unrepresentable_boundary():
  tree = _tree()
  tree.insert(_tokens(16))
  # 0 tokens is not a cacheable boundary (the root already means zero state).
  assert tree.attach_snapshot([], snapshot_id=1) == 0


def test_attach_takes_a_pool_reference_and_eviction_releases_it():
  pool = _pool(slots=1)
  tree = _tree(pool)
  tree.insert(_tokens(32))
  tree.attach_snapshot(_tokens(32), snapshot_id=0)
  assert pool.refcount[0] == 1

  # Tree locks do not change the snapshot reference count: it belongs to the node
  # that advertises the boundary, not to the requests that happen to hold a lock.
  _, node = tree.match_prefix(_tokens(32))
  tree.inc_lock_ref(node)
  tree.dec_lock_ref(node)
  assert pool.refcount[0] == 1

  tree._delete_leaf(node)
  assert pool.refcount[0] == 0
  # Unreferenced again, so a new snapshot can take the slot.
  assert pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)]) == 0


def test_eviction_releases_the_snapshot():
  pool = _pool(slots=1)
  tree = _tree(pool)
  tree.insert(_tokens(32))
  tree.attach_snapshot(_tokens(32), snapshot_id=0)

  _, node = tree.match_prefix(_tokens(32))
  tree._delete_leaf(node)

  assert node.snapshot_id is None
  assert pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)]) == 0


def test_hybrid_reuse_length_is_min_of_page_hit_and_state_boundary():
  """The scheduler-facing rule: pages may hit deeper than the state allows."""
  tree = _tree()
  tree.insert(_tokens(128))
  tree.attach_snapshot(_tokens(64), snapshot_id=11)

  values, node = tree.match_prefix(_tokens(128))
  page_hit = values.numel()
  state_len, snapshot_id = tree.state_boundary(node, page_hit)

  assert page_hit == 128
  assert (state_len, snapshot_id) == (64, 11)
  assert min(page_hit, state_len) == 64  # what a hybrid request may actually reuse


def test_component_eviction_drops_state_but_keeps_pages():
  """按组件淘汰：丢掉状态快照、保留 Full KV 页，该位置不再能作为 hybrid 命中终点。"""
  pool = _pool(slots=1)
  tree = _tree(pool)
  tree.insert(_tokens(64))
  slot = pool.snapshot(
    [torch.zeros(1, 2, 2) for _ in range(pool.spec.num_layers)],
    [torch.zeros(4, 4) for _ in range(pool.spec.num_layers)],
  )
  assert tree.attach_snapshot(_tokens(64), slot) == 64
  _, node = tree.match_prefix(_tokens(64))
  assert tree.state_boundary(node, 64) == (64, slot)
  assert pool.free_slots == 0  # 唯一的槽位被节点钉住

  # 池满时靠 hook 腾位置：状态被丢，页还在
  assert pool.allocate() in range(pool.num_slots)
  assert tree.state_evictions == 1
  assert node.snapshot_id is None
  assert node.value is not None and len(node.value) == 64  # 页保留
  assert pool.free_slots == 1
  # 该位置不能再作为命中终点 -> 退回根（零状态）
  assert tree.state_boundary(node, 64) == (0, None)
  stats = tree.state_stats()
  assert stats["state_evictions"] == 1 and stats["nodes_with_state"] == 0


def test_component_eviction_refuses_when_every_state_is_locked():
  """锁住的节点（正在被请求引用）不能丢：必须如实返回 False，而不是悄悄丢别的。"""
  pool = _pool(slots=1)
  tree = _tree(pool)
  tree.insert(_tokens(64))
  slot = pool.snapshot(
    [torch.zeros(1, 2, 2) for _ in range(pool.spec.num_layers)],
    [torch.zeros(4, 4) for _ in range(pool.spec.num_layers)],
  )
  tree.attach_snapshot(_tokens(64), slot)
  _, node = tree.match_prefix(_tokens(64))
  tree.inc_lock_ref(node)  # 模拟运行中的请求持有该边界
  assert tree.drop_one_state() is False
  assert node.snapshot_id is not None and pool.free_slots == 0
  tree.dec_lock_ref(node)
  assert tree.drop_one_state() is True


def test_spill_one_state_moves_state_to_host_and_keeps_pages():
  """按组件分层：设备压力下把状态挪到 L2 主机层，节点保留主机句柄、页不动。"""
  pool = _pool(slots=1)
  host = pool.enable_host_tier(2)
  tree = _tree(pool)
  tree.insert(_tokens(64))
  slot = pool.snapshot(
    [torch.zeros(1, 2, 2) for _ in range(pool.spec.num_layers)],
    [torch.zeros(4, 4) for _ in range(pool.spec.num_layers)],
  )
  tree.attach_snapshot(_tokens(64), slot)
  _, node = tree.match_prefix(_tokens(64))

  assert tree.spill_one_state() is True
  assert node.snapshot_id is None and node.host_snapshot_id is not None
  assert node.value is not None and len(node.value) == 64     # 页保留
  assert pool.free_slots == 1                                 # 设备槽已还
  cands = tree.state_boundary_candidates(node, 64)
  assert cands["deepest"][0] == 64 and cands["deepest"][2] is not None   # L2 仍是有效边界
  assert cands["device_only"][0] == 0                                    # 设备层退到根
  assert host.spills == 1


def test_prefetch_cost_model_decides_by_bandwidth():
  """代价模型：同一份状态，带宽越差越不值得拉；省下的 token 越多越值得拉。"""
  from miniinfer.kvcache.prefetch import PrefetchCostModel

  fast = PrefetchCostModel(bandwidth_bytes_per_s=6e9, prefill_tokens_per_s=6000.0)
  slow = PrefetchCostModel(bandwidth_bytes_per_s=6e7, prefill_tokens_per_s=6000.0)
  nbytes = 18.8 * 1024 * 1024        # 0.8B 的一份状态快照
  worth_fast, detail_fast = fast.should_fetch(nbytes, saved_tokens=1000)
  worth_slow, detail_slow = slow.should_fetch(nbytes, saved_tokens=1000)
  assert worth_fast and not worth_slow
  # 省得很少时即使快带宽也不值得（拉取时间是常数、重算随 token 增长）
  assert fast.should_fetch(nbytes, saved_tokens=1)[0] is False
  # 逐 token 计价的 KV：带宽够就一直值得，带宽不够一个 token 都不拉
  assert fast.best_prefetch_tokens(bytes_per_token=12288.0, available_tokens=4096) == 4096
  assert slow.best_prefetch_tokens(bytes_per_token=12288.0, available_tokens=4096) == 0
  assert detail_fast["min_saved_tokens"] > 0 and detail_slow["fetch_ms"] > detail_slow["recompute_ms"]


def test_pressure_spills_to_host_before_dropping_state():
  """压力顺序：先 spill 到 L2（保住该边界），主机层满了才按组件丢。"""
  pool = _pool(slots=1)
  host = pool.enable_host_tier(1)
  tree = _tree(pool)
  tree.insert(_tokens(64))
  slot = pool.snapshot(
    [torch.zeros(1, 2, 2) for _ in range(pool.spec.num_layers)],
    [torch.zeros(4, 4) for _ in range(pool.spec.num_layers)],
  )
  tree.attach_snapshot(_tokens(64), slot)
  _, node = tree.match_prefix(_tokens(64))

  # 第一次压力：挪到 L2（设备槽腾出来，节点仍保留可用边界）
  assert pool.allocate() in range(pool.num_slots)
  assert host.spills == 1 and tree.state_evictions == 0
  assert node.host_snapshot_id is not None and node.snapshot_id is None
  assert tree.state_boundary_candidates(node, 64)["deepest"][0] == 64

  # A 的状态已在 L2 且被引用；再造一个带状态的节点 B：主机层分配不到槽
  # -> spill 失败 -> 按组件丢 B 的状态（页保留），A 的 L2 边界不受影响。
  other = _tokens(128, start=1000)
  tree.insert(other)
  slot_b = pool.snapshot(
    [torch.ones(1, 2, 2) for _ in range(pool.spec.num_layers)],
    [torch.ones(4, 4) for _ in range(pool.spec.num_layers)],
  )
  tree.attach_snapshot(other, slot_b)
  _, node_b = tree.match_prefix(other)
  assert pool.allocate() in range(pool.num_slots)     # 触发压力
  # 三级减压：主机满 -> 先丢**低优先级的主机副本**（A），再 spill B 到主机。
  # 结果：没有任何**设备**状态被丢（state_evictions == 0），页全保留。
  assert host.spills == 2, "丢掉 A 的 L2 副本后应能 spill B"
  assert tree.host_state_drops == 1 and tree.state_evictions == 0
  assert node.host_snapshot_id is None, "A 的 L2 副本被牺牲（它命中更少）"
  assert node_b.host_snapshot_id is not None and node_b.snapshot_id is None
  assert node_b.value is not None and len(node_b.value) == 128   # B 的页保留
  assert node.value is not None and len(node.value) == 64        # A 的页也保留


def test_state_priority_prefers_low_hit_count_over_lru():
  """按组件淘汰的优先级：命中少的先丢（即使它更久没被访问以外的顺序相反）。"""
  pool = _pool(slots=2)
  tree = _tree(pool)
  hot, cold = _tokens(64, start=0), _tokens(64, start=500)
  tree.insert(hot)
  tree.insert(cold)
  for key in (hot, cold):
    slot = pool.snapshot(
      [torch.zeros(1, 2, 2) for _ in range(pool.spec.num_layers)],
      [torch.zeros(4, 4) for _ in range(pool.spec.num_layers)],
    )
    tree.attach_snapshot(key, slot)
  # hot 被命中 5 次，cold 只命中 1 次；随后都把 last_access 拉开（先访问 cold 再访问 hot）
  for _ in range(5):
    tree.match_prefix(hot)
  tree.match_prefix(cold)
  tree.match_prefix(hot)
  _, hot_node = tree.match_prefix(hot)
  _, cold_node = tree.match_prefix(cold)
  assert hot_node.hit_count > cold_node.hit_count

  assert tree.drop_one_state() is True
  assert cold_node.snapshot_id is None, "应丢命中少的那个"
  assert hot_node.snapshot_id is not None
  assert tree.state_lru_snapshot()["device"] == [(64, hot_node.hit_count, False)]


def test_pressure_cascade_drops_host_copy_before_device_state():
  """三级减压：spill 失败（主机满）时先丢**主机**副本，再考虑丢设备状态。"""
  pool = _pool(slots=1)
  host = pool.enable_host_tier(1)
  tree = _tree(pool)
  a, b = _tokens(64, start=0), _tokens(64, start=500)
  for key in (a, b):
    tree.insert(key)
  slot_a = pool.snapshot(
    [torch.zeros(1, 2, 2) for _ in range(pool.spec.num_layers)],
    [torch.zeros(4, 4) for _ in range(pool.spec.num_layers)],
  )
  tree.attach_snapshot(a, slot_a)
  _, node_a = tree.match_prefix(a)
  assert tree.spill_one_state() is True          # A 挪到 L2，设备槽归还
  assert node_a.host_snapshot_id is not None

  # B 占住设备槽；主机层也满（A 的副本被引用，但 A 会被命中抬高优先级 -> 先丢它）
  slot_b = pool.snapshot(
    [torch.ones(1, 2, 2) for _ in range(pool.spec.num_layers)],
    [torch.ones(4, 4) for _ in range(pool.spec.num_layers)],
  )
  tree.attach_snapshot(b, slot_b)
  _, node_b = tree.match_prefix(b)
  # 让 A 的 L2 副本变成「低优先级 + 未引用」：解锁后它仍是 host-only
  pool.free_slots  # 触摸一下，确认设备池已满
  assert pool.free_slots == 0

  assert tree.relieve_state_pressure() is True
  # 顺序：先丢 A 的 L2 副本（腾主机）-> 再 spill B 到主机
  assert node_a.host_snapshot_id is None
  assert node_b.host_snapshot_id is not None
  assert tree.host_state_drops == 1 and tree.state_evictions == 0
  assert node_b.value is not None and node_a.value is not None   # 页都没动


def test_evict_states_drops_host_copies_before_device_states():
  """批量按组件淘汰：先丢 L2 副本（损失最小），再丢设备状态；Full KV 页一律不动。"""
  pool = _pool(slots=2)
  pool.enable_host_tier(2)
  tree = _tree(pool)
  a, b = _tokens(64), _tokens(128, start=1000)
  tree.insert(a)
  tree.insert(b)

  slot_a = pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
  slot_b = pool.snapshot([torch.ones(1, 2, 2)], [torch.ones(4, 4)])
  assert tree.attach_snapshot(a, slot_a) == 64
  assert tree.attach_snapshot(b, slot_b) == 128

  # 让 A 更值钱（命中更多），受害者就唯一是 B
  _, node_a = tree.match_prefix(a)
  _, node_b = tree.match_prefix(b)
  node_a.hit_count, node_b.hit_count = 5, 1

  assert tree.spill_one_state() is True
  assert node_b.host_snapshot_id is not None and node_b.snapshot_id is None
  assert node_a.snapshot_id is not None

  assert tree.evict_states(2) == 2
  stats = tree.state_stats()
  assert stats["nodes_with_state"] == 0
  assert stats["nodes_state_evicted"] == 1 and stats["state_evictions"] == 1
  assert tree.host_state_drops == 1
  # 页保留：淘汰的是「状态」这个组件，不是 KV
  assert node_a.value is not None and len(node_a.value) == 64
  assert node_b.value is not None and len(node_b.value) == 128


def test_spill_one_state_moves_a_locked_boundary_to_l2():
  """**被运行中请求引用的**边界也能挪到 L2：spill 非破坏性，请求侧按节点迟解析句柄。

  τ-bench 实测（docs/KV外置_tier_manager_方案与执行计划.md §5）：并发会话的节点全被引用时，
  旧规则让 186 次转出全部失败、166 次捕获静默失败，而主机层一个槽都没用上。
  """
  pool = _pool(slots=1)
  tree = _tree(pool)
  a = _tokens(64)
  tree.insert(a)
  slot = pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
  assert tree.attach_snapshot(a, slot) == 64

  assert tree.spill_one_state() is False           # 没有主机层
  assert tree.spill_no_host == 1

  host = pool.enable_host_tier(1)
  _, node = tree.match_prefix(a)
  tree.inc_lock_ref(node)                          # 运行中的请求引用该边界
  assert tree.spill_one_state() is True, "被引用的边界也必须能转出（否则 L2 永远收不到字节）"
  assert tree.spill_locked == 1
  assert node.snapshot_id is None and node.host_snapshot_id is not None
  assert pool.free_slots == 1                      # 设备槽已还给池子
  assert host.spills == 1
  tree.dec_lock_ref(node)

  # 迟解析不变量：只要节点还被引用，它至少保留一个句柄（drop 仍只允许 unlocked）
  assert node.snapshot_id is not None or node.host_snapshot_id is not None


def test_spill_one_state_reports_a_full_host_tier():
  """主机层满（唯一槽被别的节点引用）时如实返回 False，且不动任何数据。"""
  pool = _pool(slots=1)
  host = pool.enable_host_tier(1)
  tree = _tree(pool)
  a, b = _tokens(64), _tokens(64, start=500)
  tree.insert(a)
  tree.insert(b)

  slot_a = pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
  assert tree.attach_snapshot(a, slot_a) == 64
  assert tree.spill_one_state() is True            # A 占住主机层唯一的槽
  assert host.free_slots == 0

  slot_b = pool.snapshot([torch.ones(1, 2, 2)], [torch.ones(4, 4)])
  assert slot_b is not None
  assert tree.attach_snapshot(b, slot_b) == 64
  assert tree.spill_one_state() is False
  assert tree.spill_no_slot == 1
  _, node_b = tree.match_prefix(b)
  assert node_b.snapshot_id == slot_b and node_b.value is not None


def test_tier_key_is_a_split_invariant_page_chain():
  """内容键 = 页哈希链：radix 分裂不得改变同一前缀的键（否则 L2/L3 会认不出同一份状态）。"""
  pool = _pool(slots=1)
  tree = _tree(pool)
  a, b = _tokens(128), _tokens(128, start=1000)
  tree.insert(a)
  _, node = tree.match_prefix(a)
  before = tree.tier_key(node)
  assert before != 0 and tree.tier_key(node) == before, "幂等（缓存命中）"

  # 在 64（页对齐）处分裂：128 边界的内容键必须不变
  assert tree.attach_snapshot(a[:64], snapshot_id=0) == 64
  _, node128 = tree.match_prefix(a)
  assert tree.tier_key(node128) == before, "分裂改变了内容键"

  # 不同 token 前缀必须给出不同的键
  tree.insert(b)
  _, node_b = tree.match_prefix(b)
  assert tree.tier_key(node_b) != before


def test_spill_registers_the_boundary_content_key():
  """spill 到 L2 的对象在目录里带**页哈希链**键，并且被引用时是 pinned 的。"""
  pool = _pool(slots=1)
  host = pool.enable_host_tier(2)
  tree = _tree(pool)
  a = _tokens(64)
  tree.insert(a)
  assert tree.attach_snapshot(
    a, pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
  ) == 64
  _, node = tree.match_prefix(a)
  key = tree.tier_key(node)

  assert tree.spill_one_state() is True
  slot = node.host_snapshot_id
  assert slot is not None
  assert host.object_key(slot) == key, "目录里的对象键应当是页哈希链"
  stats = host.directory_stats()
  assert stats["serving"] == 1 and stats["bytes"] == host.bytes_per_slot()

  # 节点正引用它 ⇒ 目录里 pinned：直接 remove 必须被拒绝（防把在用的状态丢了）
  entry = host.object_for_slot(slot)
  assert entry is not None
  with pytest.raises(ValueError):
    host._dir.remove(*entry)


def test_write_filter_blocks_writes_the_tier_cannot_hold():
  """论文 §3.2 的系统判据：tier 装不下工作集时，只写「已经被命中过」的对象。"""
  pool = _pool(slots=4)
  host = pool.enable_host_tier(1)
  tree = _tree(pool)
  keys = [_tokens(64, start=100 * index) for index in range(3)]
  for key in keys:
    tree.insert(key)
    assert tree.attach_snapshot(
      key, pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
    ) == 64

  # 三份状态都在，但主机只能装一份。注意：attach/match 会顺手抬高 hit_count，
  # 所以这里显式把「从未被复用」这件事摆出来（要测的是判据，不是计数器的副作用）。
  def state_nodes():
    rows, stack = [], [tree.root]
    while stack:
      node = stack.pop()
      stack.extend(node.children.values())
      if node is not tree.root and node.snapshot_id is not None:
        rows.append(node)
    return rows

  nodes = state_nodes()
  assert len(nodes) == 3
  for node in nodes:
    node.hit_count = 0
  assert tree.state_working_set_bytes() == 3 * host.bytes_per_slot()
  nodes[0].hit_count = 99  # 保护它，让受害者落到别的边界上

  assert tree.spill_one_state() is False
  assert tree.spill_filtered == 1, "装不下又不曾被命中 ⇒ 不该写"

  # 让每个边界都「命中过」：允许写（hit_count > 0 的对象是已知会被读的）
  for node in nodes:
    node.hit_count = 1
  nodes[0].hit_count = 99
  assert tree.spill_one_state() is True

  # 对照：关掉写过滤（其余不变），未命中的边界也允许写
  tree.write_filter_enabled = False
  for node in nodes:
    node.hit_count = 0
  assert tree._write_filter_allows(nodes[0]) is True
  assert tree.spill_filtered == 1


def test_plan_pruning_keeps_worthwhile_boundaries():
  """减压第 0 步按目录裁决剪枝：真边界（覆盖 64 token）留下，退化对象（tokens=0）被剪掉。"""
  pool = _pool(slots=2)
  host = pool.enable_host_tier(2)
  tree = _tree(pool)
  a = _tokens(64)
  tree.insert(a)
  assert tree.attach_snapshot(
    a, pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
  ) == 64
  assert tree.spill_one_state() is True

  _, node_a = tree.match_prefix(a)
  slot = node_a.host_snapshot_id
  assert slot is not None
  verdict = host.plan_for_slot(slot, prefill_tps=6000.0, margin=1.0, compress_watermark=0.9)
  assert verdict in ("retain", "compress"), f"真边界被判成 {verdict}（token 覆盖没传对？）"

  before = tree.pruned_by_plan
  assert tree.prune_by_plan() is False, "值得留的对象不该被剪"
  assert tree.pruned_by_plan == before
  assert host.compressed == 0, "还不到压缩水位就不压（usage 24/384 ≪ 0.9）"

  # 对照组：显式写一个 tokens=0 的退化对象 —— 目录判 recompute，prune 必须剪掉它
  device_slot = pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
  assert device_slot is not None
  degenerate = host.spill(pool, device_slot, key=0xDEAD, tokens=0)
  assert degenerate is not None
  assert tree.prune_by_plan() is True
  assert tree.pruned_by_plan == before + 1
  assert host.object_for_slot(degenerate) is None, "被剪掉的对象已从目录摘除"


def test_state_stats_count_what_is_still_reusable():
  pool = _pool(slots=2)
  tree = _tree(pool)
  a, b = _tokens(64), _tokens(64, start=500)
  tree.insert(a)
  tree.insert(b)
  tree.attach_snapshot(a, pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)]))
  tree.attach_snapshot(b, pool.snapshot([torch.ones(1, 2, 2)], [torch.ones(4, 4)]))

  stats = tree.state_stats()
  assert stats == {"nodes_with_state": 2, "nodes_state_evicted": 0, "state_evictions": 0}

  assert tree.drop_one_state() is True
  stats = tree.state_stats()
  assert stats["nodes_with_state"] == 1
  assert stats["nodes_state_evicted"] == 1 and stats["state_evictions"] == 1
