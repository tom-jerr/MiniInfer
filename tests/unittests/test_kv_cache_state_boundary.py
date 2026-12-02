"""Hybrid prefix reuse: the manager clamps *reuse* but not *page ownership*.

`cache_protected_len` decides which of a request's pages must not be freed.  For
hybrid models it tracks the *state boundary* — ``min(page_hit, deepest snapshot)`` —
and not the (possibly deeper) page hit: the request references only the pages up to
that boundary, while ``(state_hit_len, page_hit_len]`` stays in the radix for other
requests.  The page hit itself is kept as ``page_hit_len`` (statistics only).
Getting this backwards would double-free radix pages, which is why the invariant is
pinned here.
"""

import pytest
import torch

from miniinfer.kvcache.kv_cache_manager import KVCacheManager
from miniinfer.kvcache.prefetch import PrefetchCostModel
from miniinfer.kvcache.state_pool import HybridStateSpec, StatePool
from miniinfer.scheduler.scheduler_batch import Req
from miniinfer.utils.sampling_params import SamplingParams

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available(), reason="the KV pool allocates on the GPU"
)

PAGE_SIZE = 16
SIZE = 8 * PAGE_SIZE
PROMPT = 65  # prefix matching drops the last token, so this yields a 64-token hit


def _manager(state_pool=None, enable_prefix_cache: bool = True) -> KVCacheManager:
  return KVCacheManager(
    size=SIZE,
    max_requests=8,
    max_context_len=256,
    num_layers=1,
    num_heads=1,
    head_dim=8,
    device="cuda",
    enable_prefix_cache=enable_prefix_cache,
    page_size=PAGE_SIZE,
    max_extend_tokens=256,
    state_pool=state_pool,
  )


def _pool() -> StatePool:
  spec = HybridStateSpec(
    num_layers=1, num_value_heads=1, key_head_dim=2, value_head_dim=2, conv_dim=4, conv_kernel=4
  )
  return StatePool(spec, num_slots=2, device="cpu")


def _seed_cache(manager: KVCacheManager, tokens: list[int], snapshot_at: int | None = None) -> None:
  slots = torch.arange(len(tokens), device="cuda", dtype=torch.int64)
  manager.prefix_cache.insert(tokens, slots)
  if snapshot_at is not None:
    assert manager.prefix_cache.attach_snapshot(tokens[:snapshot_at], snapshot_id=0) == snapshot_at


def test_without_a_state_pool_reuse_equals_page_hit():
  manager = _manager()
  tokens = list(range(PROMPT))
  _seed_cache(manager, tokens)

  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)

  assert req.cache_protected_len == 64
  assert req.prefill_reuse_len == 64  # unchanged behaviour: reuse everything cached
  assert req.extend_input_len == len(req.fill_ids) - 64
  assert req.state_snapshot_id is None


def test_hybrid_clips_referenced_pages_to_the_state_boundary():
  manager = _manager(state_pool=_pool())
  tokens = list(range(PROMPT))
  _seed_cache(manager, tokens, snapshot_at=32)

  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)

  # Pages matched to 64, but the state only exists at 32: the request references
  # (and later inserts/owns) only the 32-token prefix; (32, 64] stays in the radix
  # for other requests.  Recomputed tokens = 65 - 32.
  assert req.page_hit_len == 64
  assert req.state_hit_len == 32
  assert req.prefill_reuse_len == 32
  assert req.state_snapshot_id == 0
  assert req.cache_protected_len == 32
  assert req.prefix_indices.numel() == 32
  assert req.extend_input_len == len(req.fill_ids) - 32
  assert req.remaining_prefill_len == req.total_input_len - 32


def test_hybrid_without_any_snapshot_recomputes_everything():
  manager = _manager(state_pool=_pool())
  tokens = list(range(PROMPT))
  _seed_cache(manager, tokens)

  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)

  assert req.page_hit_len == 64  # pages are there ...
  assert req.state_hit_len == 0  # ... but without a snapshot nothing is reusable
  assert req.prefill_reuse_len == 0
  assert req.cache_protected_len == 0
  assert req.prefix_indices.numel() == 0
  assert req.extend_input_len == len(req.fill_ids)


def test_snapshot_reference_follows_the_radix_node():
  pool = _pool()
  manager = _manager(state_pool=pool)
  tokens = list(range(PROMPT))
  _seed_cache(manager, tokens, snapshot_at=32)
  assert pool.refcount[0] == 1  # the node that carries the snapshot

  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)
  assert pool.refcount[0] == 1  # locks do not change the snapshot reference

  manager.prefix_cache.dec_lock_ref(req.last_node)
  assert pool.refcount[0] == 1

  # Evicting the node drops the snapshot back to the pool's LRU.
  _, node = manager.prefix_cache.match_prefix(tokens)
  while node.snapshot_id is None:
    node = node.parent
  manager.prefix_cache._delete_leaf(node)
  assert pool.refcount[0] == 0


def test_release_without_a_prefix_cache_returns_captured_snapshots():
  """prefix cache 关闭时，模型捕获的快照槽位也必须在 release 时归还。

  否则每个请求都会漏掉 KEEP 个槽位（refcount 永远为 1），池子耗尽后不再有快照，
  前缀复用会静默退化成「全部重算」。
  """
  pool = _pool()
  manager = _manager(state_pool=pool, enable_prefix_cache=False)
  req = Req([1, 2, 3, 4], SamplingParams(max_tokens=1))
  req.req_pool_idx = int(manager.request_pool.alloc(1)[0])

  slot = pool.allocate()
  assert slot is not None
  pool.acquire(slot)  # model capture hold
  req.state_snapshot_out = [(slot, 0)]

  manager.release_request(req, is_insert=True)

  assert req.state_snapshot_out is None
  assert pool.refcount[slot] == 0
  assert pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)]) is not None


def test_unfinished_update_refreshes_the_branching_depth():
  """续 chunk 走 add_chunked_req，不会再入队 ⇒ UURC 必须自己刷新裁定权。

  入队时页只命中 32（= 状态边界，branching=0）；chunk 跑完、页插入 radix 后页命中变成
  64，但状态仍只在 32 —— UURC 之后 sticky 分叉点必须是 64，否则这个边界永远补不出
  更深的状态快照（下次同前缀的请求还是退到 32）。
  """
  manager = _manager(state_pool=_pool())
  tokens = list(range(PROMPT))
  _seed_cache(manager, tokens[:32], snapshot_at=32)

  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)
  assert req.page_hit_len == 32 and req.state_branching_len == 0

  _seed_cache(manager, tokens)  # 续 chunk 把剩余页写进 radix（不对 32 之外挂快照）
  req.req_pool_idx = int(manager.request_pool.alloc(1)[0])
  manager.update_unfinished_req_radix_cache(req)

  assert req.page_hit_len == 64  # 页命中变深了……
  assert req.state_hit_len == 32  # ……但状态边界没动
  assert req.state_branching_len == 64  # 分叉点必须刷新到 64（旧实现停在 0）
  assert req.prefill_reuse_len == 32
  assert req.cache_protected_len == 32
  assert req.prefix_indices.numel() == 32


def test_unfinished_update_falls_back_to_the_l2_boundary():
  """设备槽被 spill 到 L2 后，入队与续 chunk 都必须认 L2 那份状态。

  否则「设备边界更浅」会被当成唯一选择：多算 token，且 sticky 分叉点跟着变浅。
  """
  pool = _pool()
  pool.enable_host_tier(1)
  manager = _manager(state_pool=pool)
  tokens = list(range(PROMPT))
  _seed_cache(manager, tokens, snapshot_at=32)

  assert manager.prefix_cache.spill_one_state() is True
  _, node32 = manager.prefix_cache.match_prefix(tokens[:32])
  assert node32.snapshot_id is None and node32.host_snapshot_id == 0

  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)
  assert req.state_hit_len == 32 and req.state_snapshot_id is None
  assert req.state_host_snapshot == 0

  req.req_pool_idx = int(manager.request_pool.alloc(1)[0])
  manager.update_unfinished_req_radix_cache(req)
  assert req.state_hit_len == 32 and req.state_host_snapshot == 0
  assert req.prefill_reuse_len == 32
  assert req.prefix_indices.numel() == 32


# ------------------------------------------- 准入容量（让位账本）与 L2 代价闸


def test_yieldable_tokens_are_advertised_before_the_hook_fires():
  """准入必须先把「状态侧能让出的容量」算进来，否则批次根本不提交、钩子永远没机会触发。

  这条不变量修掉的是实测饿死：物理页不够 ⇒ 调度器不提交批次 ⇒ 缺页钩子永不触发。
  """
  manager = _manager(state_pool=_pool())
  assert manager.yieldable_tokens() == 0

  manager.set_yield_query(lambda: 48)
  assert manager.yieldable_tokens() == 48
  base = manager.token_allocator.available_size() + manager.prefix_cache.evictable_size()
  assert manager.available_tokens() == base + 48
  assert manager.can_allocate(48) is True

  # 逻辑可用量不得超过「容量 + 可让出量」：超出说明重复计数，必须夹住
  manager.prefix_cache.evictable_size = lambda: manager.size
  assert manager.available_tokens() == manager.size + 48


def test_yield_query_failure_degrades_to_zero():
  """让位查询只是容量优化：抛异常 / 返回负数时必须当成 0，不影响正确性。"""
  manager = _manager(state_pool=_pool())

  def boom():
    raise RuntimeError("no idea")

  manager.set_yield_query(boom)
  assert manager.yieldable_tokens() == 0

  manager.set_yield_query(lambda: -5)
  assert manager.yieldable_tokens() == 0


def test_reclaim_without_a_hook_reports_the_same_free_pages():
  manager = _manager(state_pool=_pool())
  free = manager.token_allocator.available_size() // manager.page_size
  assert manager._try_unified_reclaim(4, free) == free


def test_reclaim_hook_grows_the_allocator_and_reports_new_pages():
  """缺页时先问统一池要容量：钩子让出后按新账本如实回报页数。"""
  manager = _manager(state_pool=_pool())
  old_pages = manager.token_allocator.num_pages

  def hook(need_tokens: int) -> int:
    assert need_tokens > 0
    return manager.token_allocator.grow_capacity(2 * PAGE_SIZE)

  manager.set_reclaim_hook(hook)
  free = manager.token_allocator.available_size() // manager.page_size
  assert manager._try_unified_reclaim(free + 2, free) == free + 2
  assert manager.token_allocator.num_pages == old_pages + 2


def test_reclaim_hook_failure_leaves_the_ledger_alone():
  manager = _manager(state_pool=_pool())
  free = manager.token_allocator.available_size() // manager.page_size

  def boom(_need: int) -> int:
    raise RuntimeError("no pages to yield")

  manager.set_reclaim_hook(boom)
  assert manager._try_unified_reclaim(free + 1, free) == free


def test_cost_gate_falls_back_to_the_device_boundary_when_fetching_is_not_worth_it():
  """L2 命中也要过代价闸：拉取比重算慢时退到更浅的**设备**边界，而不是硬拉。"""
  pool = _pool()
  pool.enable_host_tier(1)
  manager = _manager(state_pool=pool)
  tokens = list(range(PROMPT))
  _seed_cache(manager, tokens)

  slot32 = pool.snapshot([torch.zeros(1, 2, 2)], [torch.zeros(4, 4)])
  slot64 = pool.snapshot([torch.ones(1, 2, 2)], [torch.ones(4, 4)])
  assert manager.prefix_cache.attach_snapshot(tokens[:32], slot32) == 32
  assert manager.prefix_cache.attach_snapshot(tokens[:64], slot64) == 64

  _, node32 = manager.prefix_cache.match_prefix(tokens[:32])
  manager.prefix_cache.inc_lock_ref(node32)  # 保护浅边界，逼受害者是 64
  assert manager.prefix_cache.spill_one_state() is True
  manager.prefix_cache.dec_lock_ref(node32)

  # 带宽 1 B/s：拉 48 字节要 48 s，重算 32 token 只要 32 ns ⇒ 不值得拉
  manager.prefetch_model = PrefetchCostModel(
    bandwidth_bytes_per_s=1.0, prefill_tokens_per_s=1e9
  )
  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)
  assert req.page_hit_len == 64
  assert req.state_host_snapshot is None, "不值得拉却仍然选了 L2"
  assert req.state_hit_len == 32 and req.state_snapshot_id == slot32

  # 反过来（带宽充裕）同一个 L2 边界必须被选中
  manager.prefetch_model = PrefetchCostModel(
    bandwidth_bytes_per_s=1e12, prefill_tokens_per_s=1.0
  )
  req2 = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req2)
  assert req2.page_hit_len == 64
  assert req2.state_host_snapshot is not None
  assert req2.state_hit_len == 64 and req2.state_snapshot_id is None


def test_kv_run_tier_parks_pages_and_materializes_on_hit():
  """P2 集成：整页组停到 L2 后前缀仍可复用，命中时回到**新页**（页号变、内容不变）。"""
  manager = _manager(state_pool=None)
  tokens = list(range(PROMPT))
  locs = manager.token_allocator.alloc(PAGE_SIZE * 4)
  assert locs is not None
  manager.prefix_cache.insert(tokens, locs)

  tier = manager.enable_kv_tier(num_pages=8)
  _, node = manager.prefix_cache.match_prefix(tokens)
  pages_before = sorted({int(page) for page in torch.unique(node.value // PAGE_SIZE)})
  available_before = manager.token_allocator.available_size()

  assert manager._offload_kv_run(node) is True
  assert node.kv_tier_handle is not None
  assert manager.token_allocator.available_size() > available_before, "设备页应还给分配器"
  assert tier.stats()["runs"] == 1 and tier.stats()["offloads"] == 1

  # 命中：radix 的 match_prefix 会先 materialize，再把（新的）页号交出去
  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)
  assert req.page_hit_len == 64
  assert node.kv_tier_handle is None, "命中时必须已经拉回设备"
  pages_after = sorted({int(page) for page in torch.unique(req.prefix_indices // PAGE_SIZE)})
  assert len(pages_after) == len(pages_before) == 4
  # 页号可能恰好被原样发回来（刚释放的页就在 free 表头部）—— 关键是它们**来自分配器**，
  # 而不是那串陈旧 id；内容一致性由 storage 层的逐字节测试保证。
  assert all(1 <= page <= manager.token_allocator.num_pages for page in pages_after)
  assert tier.stats()["restores"] == 1 and manager.kv_materialized == 1
  assert tier.stats()["runs"] == 0, "拉回设备后 tier 里的那条记录应当已经释放"
  manager.prefix_cache.dec_lock_ref(req.last_node)


def test_kv_run_offload_refuses_when_it_lacks_room():
  """容量不够时如实拒绝：页组不会被切一半，节点也不假装被换出。"""
  manager = _manager(state_pool=None)
  tokens = list(range(PROMPT))
  locs = manager.token_allocator.alloc(PAGE_SIZE * 4)
  assert locs is not None
  manager.prefix_cache.insert(tokens, locs)
  _, node = manager.prefix_cache.match_prefix(tokens)

  tier = manager.enable_kv_tier(num_pages=2)  # 只有 2 页容量，节点要 4 页
  assert manager._offload_kv_run(node) is False
  assert node.kv_tier_handle is None
  assert tier.stats()["runs"] == 0
  assert manager.token_allocator.available_size() == manager.token_allocator.size - PAGE_SIZE * 4


def test_async_kv_offload_holds_pages_then_materializes_byte_exact():
  """异步换出：设备页在 D2H 落地前不回分配器；命中时等落地并逐字节还原。

  这条钉的是「逻辑空闲 ≠ 设备完成」在 KV 侧的收口：`offload` 返回后页只是**逻辑**空闲，
  真正 `free` 要等 `poll_kv_tier()` 报落地；命中路径遇到在飞 run 自己等（`commit_waits`）。
  """
  from miniinfer.kvcache.transfer import TransferEngine

  engine = TransferEngine(enabled=True)
  manager = _manager(state_pool=None)
  tokens = list(range(PROMPT))
  locs = manager.token_allocator.alloc(PAGE_SIZE * 4)
  assert locs is not None
  manager.prefix_cache.insert(tokens, locs)
  tier = manager.enable_kv_tier(num_pages=8, transfers=engine)
  assert tier.transfers_active()

  _, node = manager.prefix_cache.match_prefix(tokens)
  pages = sorted({int(page) for page in torch.unique(node.value // PAGE_SIZE)})
  for index, page in enumerate(pages):  # 给这四页写上有区分度的字节
    loc = torch.arange(page * PAGE_SIZE, (page + 1) * PAGE_SIZE, device="cuda")
    k = torch.full((PAGE_SIZE, 1, 8), float(index + 1), dtype=torch.float16, device="cuda")
    v = torch.full((PAGE_SIZE, 1, 8), float(index + 11), dtype=torch.float16, device="cuda")
    manager.storage.set_kv_buffer(0, loc, k, v)
  original = [manager.storage.page_envelope(page).clone() for page in pages]

  available_before = manager.token_allocator.available_size()
  assert manager._offload_kv_run(node) is True
  assert manager.token_allocator.available_size() == available_before, "落地前页不得回分配器"
  assert tier.pending_runs() == 1 and len(manager._kv_pending_pages) == 1

  req = Req(list(tokens), SamplingParams(max_tokens=1))
  manager.prefix_for_waiting_req(req)  # 命中路径：materialize 会等这次 D2H
  assert req.page_hit_len == 64
  assert node.kv_tier_handle is None
  assert tier.pending_runs() == 0 and tier.stats()["commit_waits"] >= 1
  assert not manager._kv_pending_pages, "收尾后不该还押着旧页"

  fresh = sorted({int(page) for page in torch.unique(req.prefix_indices // PAGE_SIZE)})
  assert len(fresh) == 4
  for index, page in enumerate(fresh):
    assert torch.equal(
      manager.storage.page_envelope(page), original[index]
    ), "等落地后的回填必须逐字节一致（半份/混血字节会在这里暴露）"
  assert manager.token_allocator.available_size() == available_before, (
    "换出+回填后页数净不变：新页被请求拿走，押着的旧页此刻才归还"
  )
  manager.prefix_cache.dec_lock_ref(req.last_node)


def test_kv_tier_refuses_honestly_without_a_prefix_cache():
  """没有前缀缓存就没有挂载点：如实拒绝，而不是抛 AttributeError。

  实测：bench 的 cache_off 阶段（`enable_prefix_cache=False`）在 KV 页组层初始化时崩在这里。
  """
  manager = _manager(state_pool=None, enable_prefix_cache=False)
  assert manager.prefix_cache is None
  assert manager.enable_kv_tier(num_pages=4) is None
  assert manager.kv_tier is None
