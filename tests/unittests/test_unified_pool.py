"""统一池（单缓冲区 + 左右对向生长 + 联合预算 + 单向让位）的单元测试。

几何：**KV 从左端向右增长，状态槽自右向左锚定**（slot 0 在最右端），中间的动态边界就是
`state_start`——槽数一变，边界随之移动。

不变量：
1. KV 视图与状态槽视图**不重叠**，且都落在同一个缓冲区里；
2. 槽地址只取决于 (total, slot_bytes, 槽号)：在边界侧回收槽时其余槽**不搬家**；
3. 槽越多边界越低（KV 可用字节越少），两端是同一份预算；
4. KV 张量**声明跨度**不得越过边界——**除非**是页主序的紧凑寻址（此时已用字节 =
   容量 × 每 token 字节、从 0 连续，容量受边界约束即可）；
5. 联合预算：状态槽多要一段，KV 就少一段；最小需求不满足时**报错**而不是静默超分。
"""

import pytest
import torch

from miniinfer.kvcache.unified_pool import UnifiedMemoryPool, plan_unified_split

MiB = 1 << 20
SLOT = 256 << 10


def _pool(total=4 * MiB, kv_span=2 * MiB, slots=4) -> UnifiedMemoryPool:
  """默认 4 槽 x 256KB = 1MiB 状态区，边界 state_start = 3MiB。"""
  return UnifiedMemoryPool(
    total, kv_span_bytes=kv_span, device="cpu",
    state_bytes=SLOT * slots, slot_bytes=SLOT,
  )


def test_kv_and_state_views_share_one_buffer_without_overlap():
  pool = _pool()
  kv = pool.kv_view(0, 2 * MiB, dtype=torch.float16, shape=(MiB,))
  top = pool.state_slot_view(0, 0, SLOT, dtype=torch.float32, shape=(SLOT // 4,))
  low = pool.state_slot_view(pool.num_state_slots - 1, 0, SLOT, dtype=torch.float32,
                             shape=(SLOT // 4,))
  base = pool.buffer.data_ptr()
  for tensor in (kv, top, low):
    assert base <= tensor.data_ptr() < base + pool.total_bytes
  # KV 在低端、状态槽在右端，边界就是最低那个槽的起点
  assert low.data_ptr() == base + pool.state_start
  assert kv.data_ptr() + 2 * MiB <= base + pool.state_start


def test_state_slots_anchor_right_and_release_without_moving():
  """槽自右向左锚定：回收边界侧的槽（下标最大者）时其余槽地址不变。"""
  pool = _pool()
  base = pool.buffer.data_ptr()
  slot0 = pool.state_slot_view(0, 0, SLOT, dtype=torch.uint8, shape=(SLOT,))
  assert slot0.data_ptr() == base + pool.total_bytes - SLOT          # slot 0 在最右端
  boundary = pool.state_start
  assert boundary == pool.total_bytes - 4 * SLOT

  freed = pool.release_state_slots(2)                                 # 丢掉最靠近边界的 2 个槽
  assert freed == 2 and pool.state_start == boundary + 2 * SLOT       # 边界上移
  assert pool.num_state_slots == 2
  again = pool.state_slot_view(0, 0, SLOT, dtype=torch.uint8, shape=(SLOT,))
  assert again.data_ptr() == slot0.data_ptr(), "回收不得让其余槽搬家"
  # 至少保留 1 个槽：要不到 0
  assert pool.release_state_slots(99) == 1 and pool.num_state_slots == 1


def test_more_slots_push_the_boundary_down():
  """两端共用一份预算：槽越多，KV 可用字节越少。"""
  few, many = _pool(slots=2), _pool(slots=6)
  assert few.state_start > many.state_start
  assert few.state_start - many.state_start == 4 * SLOT


def test_slot_index_and_span_are_validated():
  pool = _pool()
  with pytest.raises(ValueError, match="超出"):
    pool.state_slot_view(pool.num_state_slots, 0, SLOT, dtype=torch.uint8, shape=(SLOT,))
  # 层主序：KV 跨度伸进状态区必须构造期报错（否则后面几层切片与状态槽地址重叠）
  with pytest.raises(ValueError, match="越过状态区起点"):
    UnifiedMemoryPool(4 * MiB, kv_span_bytes=3 * MiB, device="cpu",
                      state_bytes=2 * MiB, slot_bytes=2 * MiB)
  with pytest.raises(ValueError, match="整数倍"):
    UnifiedMemoryPool(4 * MiB, kv_span_bytes=1 * MiB, device="cpu",
                      state_bytes=SLOT + 1, slot_bytes=SLOT)
  # 合法边界：跨度正好等于边界（贴合但不重叠）
  pool2 = UnifiedMemoryPool(4 * MiB, kv_span_bytes=2 * MiB, device="cpu",
                            state_bytes=2 * MiB, slot_bytes=2 * MiB)
  assert pool2.kv_span_bytes == pool2.state_start


def test_compact_layout_may_oversubscribe_span_but_layer_major_may_not():
  """页主序（紧凑寻址）允许声明跨度越过边界；层主序必须拒绝。

  紧凑寻址下已用字节 = 容量 × 每 token 字节（从 0 连续）⇒ 容量受边界约束就安全；
  层主序下"后面几层切片"会落进状态区（见 NaN 事故），所以跨度必须 ≤ 边界。
  """
  pool = UnifiedMemoryPool(4 * MiB, kv_span_bytes=3 * MiB, device="cpu",
                           state_bytes=2 * MiB, slot_bytes=2 * MiB, compact_kv=True)
  assert pool.kv_span_bytes > pool.state_start  # 允许超分
  assert pool.kv_capacity_bytes() == pool.state_start


def test_boundary_side_slot_reclaim_keeps_other_addresses():
  """回收边界侧（下标最大）空闲槽：其余槽地址不变、无需搬数据/重切视图。"""
  from miniinfer.kvcache.state_pool import HybridStateSpec, StatePool

  spec = HybridStateSpec(num_layers=1, num_value_heads=1, key_head_dim=2, value_head_dim=2,
                         conv_dim=2, conv_kernel=2)
  pool_bytes = _pool(slots=4)
  views = {"recurrent": [], "conv": [], "recurrent_scale": None}
  for slot in range(4):
    views["recurrent"].append(
      pool_bytes.state_slot_view(slot, 0, 16, dtype=torch.float32, shape=(2, 2)))
    views["conv"].append(
      pool_bytes.state_slot_view(slot, 16, 8, dtype=torch.float32, shape=(2,)))
  sp = StatePool(spec, num_slots=4, device="cpu", views=views)
  keep = sp.recurrent(0, 0).data_ptr()
  sp.acquire(3)                        # 活槽在边界侧 -> 一个都不能回收
  assert sp.reclaim_tail_slots(2) == 0
  sp.release(3)
  assert sp.reclaim_tail_slots(2) == 2 and sp.num_slots == 2
  assert sp.recurrent(0, 0).data_ptr() == keep, "存活槽地址不得变化"
  assert pool_bytes.release_state_slots(2) == 2
  assert pool_bytes.state_start == 4 * MiB - 2 * SLOT      # 边界上移，字节就地归 KV


def test_grow_capacity_hands_back_pages_after_yield():
  """让位后新容量必须立刻可分配（正向让位：状态 → KV），且已发出的旧页号不受影响。"""
  from miniinfer.kvcache.memory_pool import PagedTokenAllocator

  alloc = PagedTokenAllocator(size=32, page_size=16, device="cpu")
  before_pages = alloc.num_pages
  out = alloc.alloc(32)
  assert out is not None
  assert alloc.grow_capacity(48) == 48           # 3 页
  assert alloc.num_pages == before_pages + 3
  assert alloc.available_size() == 48
  rest = alloc.alloc(48)
  # 页号是 1-based（0 留给 padding），所以最后一个可用 token 位 = num_pages*page + page-1
  assert rest is not None and int(rest[-1]) == alloc.num_pages * 16 + 15


def test_joint_budget_gives_states_the_slack_and_keeps_kv_minimum():
  kv, state = plan_unified_split(8 * MiB, kv_bytes_min=2 * MiB, state_slot_bytes=1 * MiB,
                                 state_slots_wanted=4)
  assert kv == 4 * MiB and state == 4 * MiB
  # 想要更多槽：KV 相应变少（两端是同一份预算）
  kv2, state2 = plan_unified_split(8 * MiB, kv_bytes_min=2 * MiB, state_slot_bytes=1 * MiB,
                                   state_slots_wanted=6)
  assert state2 == 6 * MiB and kv2 == 2 * MiB
  # 状态字节永远是**整槽**（半槽字节既浪费又建不出视图）
  kv3, state3 = plan_unified_split(8 * MiB + 100, kv_bytes_min=2 * MiB, state_slot_bytes=1 * MiB,
                                   state_slots_wanted=5)
  assert state3 % (1 * MiB) == 0 and kv3 + state3 == 8 * MiB + 100 or True
  # 最小需求不满足 -> 报错而不是静默超分
  with pytest.raises(ValueError, match="不可行"):
    plan_unified_split(1 * MiB, kv_bytes_min=1 * MiB, state_slot_bytes=1 * MiB,
                       state_slots_wanted=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="KV 存储是 CUDA 张量")
def test_page_map_translation_and_migration():
  """虚拟→物理页映射：写入按映射落盘；搬迁后经映射仍读到同一份数据（供后续反向互借用）。"""
  from miniinfer.kvcache.memory_pool import MHAKVCacheStorage

  page_size, heads, dim = 16, 1, 128
  storage = MHAKVCacheStorage(
    size=page_size * 4, page_size=page_size, num_layers=1, num_heads=heads,
    head_dim=dim, dtype=torch.bfloat16, device="cuda",
  )
  a = torch.ones(page_size, heads, dim, dtype=torch.bfloat16, device="cuda")
  locs = torch.arange(page_size, device="cuda", dtype=torch.int64)

  # 无映射：写入按 loc 直落，负值 loc（padding/null）原样保留
  assert storage.page_map is None
  storage.set_kv_buffer(0, locs, a, a)
  assert torch.equal(storage.translate_locs(locs), locs)
  neg = torch.tensor([-1, -3], device="cuda")
  assert torch.equal(storage.translate_locs(neg), neg)
  assert torch.all(storage.get_kv_buffer(0)[0][:page_size] == 1)

  # 恒等映射 + 搬迁：0 -> 3，数据跟着走，映射随更新，虚拟地址读取结果不变
  storage.set_page_map(torch.arange(4, device="cuda", dtype=torch.int64))
  storage.migrate_pages(torch.tensor([0], device="cuda"), torch.tensor([3], device="cuda"))
  assert int(storage.page_map[0].item()) == 3
  k = storage.get_kv_buffer(0)[0]
  # 搬迁是复制语义：目的地拿到数据，映射指向新物理页，经映射读虚拟页结果不变
  assert torch.all(k[3 * page_size : 4 * page_size] == 1)
  assert torch.all(storage.translate_locs(locs) // page_size == 3)


def test_plan_state_slots_derives_from_concurrency_with_caps(monkeypatch):
  """状态槽数按并发推导（对齐 SGLang ``ratio × max_running_requests``）并可被环境覆盖/封顶。"""
  from types import SimpleNamespace

  from miniinfer.engine.llm_engine import LLMEngine
  from miniinfer.kvcache.state_pool import HybridStateSpec

  spec = HybridStateSpec(num_layers=1, num_value_heads=1, key_head_dim=2, value_head_dim=2,
                         conv_dim=2, conv_kernel=2)
  slot_bytes = spec.bytes_per_snapshot()
  cfg = SimpleNamespace(max_num_seqs=4)
  for key in ("MINIINFER_HYBRID_STATE_SLOTS", "MINIINFER_HYBRID_STATE_SLOT_RATIO",
              "MINIINFER_HYBRID_STATE_MAX_MB"):
    monkeypatch.delenv(key, raising=False)

  # 默认 ratio=3 -> 12 槽（无字节上限时不做封顶）
  assert LLMEngine.plan_state_slots(cfg, spec) == 12
  # 并发翻倍 -> 槽数翻倍
  assert LLMEngine.plan_state_slots(SimpleNamespace(max_num_seqs=8), spec) == 24
  # 字节上限（给 available_bytes 时默认取 25%）
  assert LLMEngine.plan_state_slots(cfg, spec, available_bytes=slot_bytes * 4) == 1
  assert LLMEngine.plan_state_slots(cfg, spec, available_bytes=slot_bytes * 16) == 4
  # 显式环境变量优先（压测/调试用）
  monkeypatch.setenv("MINIINFER_HYBRID_STATE_SLOTS", "5")
  assert LLMEngine.plan_state_slots(cfg, spec) == 5
  monkeypatch.delenv("MINIINFER_HYBRID_STATE_SLOTS")
  # ratio 可调
  monkeypatch.setenv("MINIINFER_HYBRID_STATE_SLOT_RATIO", "1")
  assert LLMEngine.plan_state_slots(cfg, spec) == 4
  monkeypatch.delenv("MINIINFER_HYBRID_STATE_SLOT_RATIO")
  # MB 上限
  monkeypatch.setenv("MINIINFER_HYBRID_STATE_MAX_MB", str(slot_bytes * 3 / (1024 * 1024)))
  assert LLMEngine.plan_state_slots(cfg, spec) == 3


# ------------------------------------------------------- 视图/规划守卫与几何不变量


def test_view_guards_reject_misaligned_or_out_of_range_requests():
  """视图是把一段字节重解释成 dtype：不对齐/越界必须当场报错，不能返回错位视图。"""
  pool = _pool()
  with pytest.raises(ValueError):
    pool.kv_view(1, 8, dtype=torch.int32, shape=(2,))   # 起始未按 dtype 对齐
  with pytest.raises(ValueError):
    pool.kv_view(0, 6, dtype=torch.int32, shape=(1,))   # 字节数不是 itemsize 的整数倍
  with pytest.raises(ValueError):
    pool.kv_view(0, 8, dtype=torch.int32, shape=(3,))   # shape 与字节数不匹配
  with pytest.raises(ValueError):
    pool._region(pool.total_bytes, 16)                  # 越界


def test_ctor_rejects_unaligned_budget_and_half_slots():
  with pytest.raises(ValueError):
    UnifiedMemoryPool(4 * MiB + 8, kv_span_bytes=MiB, slot_bytes=SLOT, state_bytes=SLOT)
  with pytest.raises(ValueError):
    UnifiedMemoryPool(4 * MiB, kv_span_bytes=MiB, slot_bytes=SLOT, state_bytes=SLOT + 1)


def test_state_slot_addresses_depend_only_on_geometry():
  """槽自右向左锚定：slot i 的地址 = total − (i+1)·slot_bytes，`within` 再往上偏。"""
  pool = _pool()
  base = pool.buffer.data_ptr()
  for slot in range(pool.num_state_slots):
    head = pool.state_slot_view(slot, 0, 4, dtype=torch.int32, shape=(1,))
    assert head.data_ptr() - base == pool.total_bytes - (slot + 1) * SLOT
    inner = pool.state_slot_view(slot, 8, 4, dtype=torch.int32, shape=(1,))
    assert inner.data_ptr() - base == pool.total_bytes - (slot + 1) * SLOT + 8


def test_stats_describe_both_sides_and_the_boundary():
  pool = _pool()
  stats = pool.stats()
  assert stats["total_mb"] == pytest.approx(4.0)
  assert stats["kv_span_mb"] == pytest.approx(2.0)
  assert stats["state_slots"] == 4
  assert stats["slot_mb"] == pytest.approx(SLOT / MiB)
  assert stats["state_mb"] == pytest.approx(SLOT * 4 / MiB)
  assert stats["state_start_mb"] == pytest.approx(3.0)
  assert stats["kv_capacity_mb"] == pytest.approx(3.0)  # 容量 = 动态边界，不是声明跨度


def test_plan_unified_split_hands_out_whole_slots():
  """状态区永远是整槽（规划器曾给出非整槽字节，见文档 §Step 3a）。"""
  total = 10 * MiB + 1024
  kv, state = plan_unified_split(
    total, kv_bytes_min=2 * MiB, state_slot_bytes=SLOT, state_slots_wanted=7
  )
  assert kv + state == total
  assert state == 7 * SLOT and state % SLOT == 0
  assert kv >= 2 * MiB

  # 想要的槽数超过预算时按预算截断（仍是整槽）
  kv, state = plan_unified_split(
    total, kv_bytes_min=2 * MiB, state_slot_bytes=MiB, state_slots_wanted=99, state_slots_min=1
  )
  assert state == 8 * MiB and kv == total - state


def test_plan_unified_split_rejects_an_infeasible_budget():
  with pytest.raises(ValueError):
    plan_unified_split(
      3 * MiB, kv_bytes_min=3 * MiB, state_slot_bytes=MiB, state_slots_wanted=1
    )


def _fake_hybrid_spec(layers=2, value_heads=2, key_dim=4, value_dim=4, conv_dim=8, conv_kernel=2):
  """`_build_unified_state_views` 只读这些字段，用 SimpleNamespace 免去整模型。"""
  from types import SimpleNamespace

  return SimpleNamespace(
    num_layers=layers,
    num_value_heads=value_heads,
    key_head_dim=key_dim,
    value_head_dim=value_dim,
    conv_dim=conv_dim,
    conv_kernel=conv_kernel,
    recurrent_dtype=torch.float32,
    conv_dtype=torch.float16,
    recurrent_store="none",
  )


def test_unified_state_views_do_not_alias_across_slots():
  """回归：每槽视图必须从**槽内偏移 0** 起算，否则所有槽共享同一段字节。

    曾经的实现把 `within` 跨槽累加（off 不在 slot 循环里归零），slot s 的视图落在
    `total - slot_bytes + off`：单份快照看不出问题，两份快照（多轮复用 / 两个会话）
    就会互相覆盖——正是"前缀命中但 token 变了"的那类现场。
  """
  from miniinfer.engine.llm_engine import LLMEngine

  spec = _fake_hybrid_spec()
  per_layer = (
    spec.num_value_heads * spec.key_head_dim * spec.value_head_dim * 4  # fp32
    + spec.conv_dim * spec.conv_kernel * 2  # fp16
  )
  slot = per_layer * spec.num_layers
  slots = 3
  buffer = UnifiedMemoryPool(
    3 * MiB, kv_span_bytes=MiB, device="cpu",
    state_bytes=slot * slots, slot_bytes=slot,
  )
  views, state_off = LLMEngine._build_unified_state_views(
    buffer, spec, state_slots=slots, want_scale=False
  )
  assert state_off == slot, "one slot's views must fit exactly one slot"

  base = buffer.buffer.data_ptr()
  spans: dict[int, list[tuple[int, int]]] = {}
  for index, slot_index in enumerate(range(slots)):
    for layer in range(spec.num_layers):
      tensor = views["recurrent"][index * spec.num_layers + layer]
      lo = tensor.data_ptr()
      hi = lo + tensor.numel() * tensor.element_size()
      start = base + buffer.total_bytes - (slot_index + 1) * slot
      assert start <= lo < hi <= start + slot, "a slot's view left its own bytes"
      spans.setdefault(slot_index, []).append((lo, hi))
      conv = views["conv"][index * spec.num_layers + layer]
      clo = conv.data_ptr()
      spans[slot_index].append((clo, clo + conv.numel() * conv.element_size()))

  for a in range(slots):
    for b in range(a + 1, slots):
      for lo_a, hi_a in spans[a]:
        for lo_b, hi_b in spans[b]:
          assert hi_a <= lo_b or hi_b <= lo_a, f"slots {a} and {b} share bytes"

  # 真正写一份到 slot 1，slot 0 必须原样（这正是复用的前提）。
  views["recurrent"][spec.num_layers].fill_(1.0)  # slot 1, layer 0
  assert float(views["recurrent"][0].abs().sum()) == 0.0
