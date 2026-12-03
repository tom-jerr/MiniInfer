import array
import heapq
import os
import time
import zlib
from functools import partial

import torch

from miniinfer.utils import get_logger

from .interface import IPrefixCache, ITokenAllocator

logger = get_logger(__name__)


class _TierBackedSplitRefused(Exception):
  """一次分裂需要先把换出的页组拉回来，而当下做不到（没有钩子或腾不出页）。

  内部信号：`match_prefix` 捕获它并改用更短的前缀，而不是带着陈旧页号继续。
  """


def _key_match_page_size1(key0: list[int], key1: list[int]) -> int:
  i = 0
  for k0, k1 in zip(key0, key1):
    if k0 != k1:
      break
    i += 1
  return i


def _key_match_paged(key0: list[int], key1: list[int], page_size: int) -> int:
  min_len = min(len(key0), len(key1))
  i = 0
  while i < min_len:
    if key0[i : i + page_size] != key1[i : i + page_size]:
      break
    i += page_size

  return i


def get_child_key(key: list[int], page_size: int = 1):
  if page_size == 1:
    plain_key = key[0]
  else:
    plain_key = tuple(key[:page_size])
  return plain_key


class TreeNode:
  def __init__(self):
    self.children = {}  # {token_id -> TreeNode}
    self.parent = None
    self.key = []  # token ids
    self.value = None  # KV indices (List[int])
    self.lock_ref = 0
    self.last_access_time = 0
    self.hash_value = None  # List of SHA256 hex strings
    # Hybrid models only: id of the recurrent-state snapshot at this node's END
    # boundary.  A prefix is reusable only when the matched pages *and* this
    # snapshot exist; see docs/混合模型_KV与递归状态共存的缓存设计.md.
    self.snapshot_id: int | None = None
    #: HiCache L2：该边界的状态快照在主机层时的槽号（设备层被 spill 走之后只剩它）。
    self.host_snapshot_id: int | None = None
    #: 页哈希链（内容键）的缓存；分裂会改变节点边界，所以分裂时清掉重算。
    self.tier_key: int | None = None
    #: 逐页链值缓存（KV 页组换出用；同样在分裂时失效）。
    self.page_chain: list[int] | None = None
    #: 该节点的 KV 页组被换出到 L2 时的句柄；非 None 时它的 ``value``（页号）是**陈旧**的，
    #: 必须先 materialize（新页 + 回填 + 改写 value）才能被请求引用。
    self.kv_tier_handle: int | None = None
    #: L3（flash）里那份状态记录的句柄（设备与主机都腾出来之后只剩它）。
    self.flash_snapshot_id: int | None = None
    #: 统计：该节点的状态被按组件淘汰过几次
    self.state_evicted_count = 0
    #: 命中次数：状态的「价值」信号（SGLang 的 hit_count/priority 同义），
    #: 按组件淘汰时优先丢命中少 + 更久未访问的节点
    self.hit_count = 0

  @property
  def evicted(self):
    return self.value is None

  def __lt__(self, other: "TreeNode"):
    return self.last_access_time < other.last_access_time


class RadixCache(IPrefixCache):
  def __init__(self, token_allocator: ITokenAllocator, page_size: int = 1, state_pool=None):
    self.root = TreeNode()
    #: Hybrid models pass a StatePool; snapshots are pinned while a radix node is
    #: locked and released when the node is unlocked or evicted.
    self.state_pool = state_pool
    self.page_size = page_size
    self.root.lock_ref = 1  # 根节点永不驱逐
    # keep legacy references used elsewhere
    self.root_node = self.root
    self.protected_size_ = 0
    self.token_allocator = token_allocator
    self.time_counter = 0
    self.evictable_size_ = 0
    #: 按组件淘汰的计数（只丢状态、保留 Full 页）
    self.state_evictions = 0
    #: L2（主机层）副本被丢弃的次数（观测用；此前用 getattr 懒建，首次 drop 前不存在）
    self.host_state_drops = 0
    #: 换出/减压的可观测计数器（诊断「L2 为什么没被用到」）
    self.spill_ok = 0
    self.spill_locked = 0
    self.spill_no_host = 0
    self.spill_no_victim = 0
    self.spill_no_slot = 0
    self.relief_failures = 0
    self.attach_misses = 0
    #: L3（flash）相关计数
    self.flash_ok = 0
    self.flash_no_store = 0
    self.flash_no_victim = 0
    self.flash_state_drops = 0
    #: 五动作策略（P4）：写过滤挡下的 spill 次数、按 plan 剪掉的 L2/L3 对象数
    self.spill_filtered = 0
    self.pruned_by_plan = 0
    #: 写过滤开关（默认开；关掉就是「先写再说」，实测 92 次 spill 里 78 次白写）
    self.write_filter_enabled = os.environ.get(
      "MINIINFER_TIER_WRITE_FILTER", "1"
    ).strip().lower() not in ("0", "false", "off", "no")
    #: KV 页组（P2）的三个钩子：换出 / 回填 / 释放；都由 manager 安装。
    self._offload_hook = None
    self._materialize_hook = None
    self._release_hook = None
    #: KV 页组的可观测计数
    self.kv_offloads = 0
    self.kv_materialized = 0
    self.kv_refusals = 0
    if self.state_pool is not None:
      # 状态池满（槽位都被节点钉住）时仍然要能腾位置：池回调这里减压——
      # 优先把状态挪到 L2 主机层（保住命中能力），主机层也满才按组件丢掉。
      self.state_pool.set_evict_hook(self.relieve_state_pressure)
    if self.page_size == 1:
      self.key_match_fn = _key_match_page_size1
      self.get_child_key_fn = get_child_key
    else:
      logger.debug("Using paged radix tree with page size %d", self.page_size)
      self.key_match_fn = partial(_key_match_paged, page_size=self.page_size)
      self.get_child_key_fn = partial(get_child_key, page_size=self.page_size)
    if self.token_allocator is not None:
      self.device = self.token_allocator.device
    else:
      self.device = torch.device("cpu")

  @staticmethod
  def node_end(node: "TreeNode") -> int:
    """Token length from the root to the end of ``node`` (0 for the root)."""
    total = 0
    cursor = node
    while cursor.parent is not None:
      total += len(cursor.key)
      cursor = cursor.parent
    return total

  def state_boundary(self, node: "TreeNode", matched_len: int) -> tuple[int, int | None]:
    """Deepest snapshot boundary at or above ``matched_len``.

    Returns ``(boundary_len, snapshot_id)``; the root is the implicit zero-state
    boundary, so a miss degrades to ``(0, None)`` — the same behaviour the engine
    has without prefix caching.  Hybrid models must take ``min(page_hit, this)``.
    """
    boundary_len, snapshot_id, _node = self.state_boundary_node(node, matched_len)
    return boundary_len, snapshot_id

  def state_boundary_node(
    self, node: "TreeNode", matched_len: int
  ) -> tuple[int, int | None, "TreeNode"]:
    """``state_boundary`` + the node that carries the snapshot (to lock it).

    The returned node is the one a hybrid request must hold: it owns the paged KV
    up to ``boundary_len`` *and* the snapshot, whereas the deeper matched nodes
    (pages without a state boundary) are not referenced by the request at all.
    """
    cursor = node
    while cursor is not None and cursor.parent is not None:
      end = self.node_end(cursor)
      if cursor.snapshot_id is not None and end <= matched_len:
        return end, cursor.snapshot_id, cursor
      cursor = cursor.parent
    return 0, None, self.root

  def attach_snapshot(self, key: list[int], snapshot_id: int) -> int:
    """Attach a state snapshot to the node ending exactly at ``key``.

    Takes ownership of the pool reference for ``snapshot_id``: the slot is pinned
    for as long as a node points at it, and released when that node is evicted or
    re-attached.  A caller that holds its own reference (e.g. the model between
    capturing and the request's release) must ``StatePool.release`` it itself.

    Splits the tree so that a node boundary exists there (page aligned, like the
    rest of the cache).  Returns the token length the snapshot covers, or 0 when
    the key is too short / the boundary does not exist.
    """
    aligned_len = self._align_len(len(key)) if self.page_size > 1 else len(key)
    if aligned_len == 0:
      return 0
    aligned_key = key[:aligned_len]
    _, node = self.match_prefix(aligned_key)
    if self.node_end(node) != aligned_len:
      # The tree could not represent that boundary (e.g. the tokens were never
      # inserted); refuse rather than attaching the snapshot to a wrong node.
      return 0
    if node.snapshot_id is not None and self.state_pool is not None:
      self.state_pool.release(node.snapshot_id)
    node.snapshot_id = snapshot_id
    if self.state_pool is not None:
      self.state_pool.acquire(snapshot_id)
    return aligned_len

  @staticmethod
  def _state_priority(node: "TreeNode") -> tuple[int, float]:
    """按组件淘汰的排序键：命中次数少优先，其次最久未访问优先。"""
    return (node.hit_count, node.last_access_time)

  def _pick_state_victim(self, *, tier: str, require_unlocked: bool = True):
    """在指定层里挑最该丢的节点：``tier`` ∈ {``device``, ``host``, ``flash``}。"""
    best = None
    best_key = None
    stack = [self.root]
    while stack:
      node = stack.pop()
      stack.extend(node.children.values())
      if node is self.root:
        continue
      if require_unlocked and node.lock_ref > 0:
        continue
      if tier == "device" and node.snapshot_id is None:
        continue
      if tier == "host" and node.host_snapshot_id is None:
        continue
      if tier == "flash" and node.flash_snapshot_id is None:
        continue
      key = self._state_priority(node)
      if best is None or key < best_key:
        best, best_key = node, key
    return best

  def drop_host_one_state(self) -> bool:
    """只丢 L2（主机）那一份：命中能力降级，但设备与其它层不动。"""
    node = self._pick_state_victim(tier="host")
    if node is None:
      return False
    host = getattr(self.state_pool, "host", None) if self.state_pool is not None else None
    if host is None:
      return False
    host.release(node.host_snapshot_id)
    node.host_snapshot_id = None
    self.host_state_drops = getattr(self, "host_state_drops", 0) + 1
    return True

  def drop_one_state(self) -> bool:
    """按组件淘汰：丢掉一个节点的状态快照，**保留它的 Full KV 页**。

    SGLang ``UnifiedRadixCache`` 的语义：内部节点可以只淘汰 Mamba 状态而保留 Full KV，
    但此后该位置不能再作为 hybrid 命中终点——``state_boundary_node`` 会继续向上找，
    请求退到更浅的有效状态检查点重算。

    受害者选择：带快照、**未被运行中请求引用**（``lock_ref == 0``）、最久未访问的节点。
    找不到可丢的（都在被用）就返回 False，让上层如实报「池满」。
    """
    best = self._pick_state_victim(tier="device")
    if best is None:
      return False
    if self.state_pool is not None:
      self.state_pool.release(best.snapshot_id)
    best.snapshot_id = None
    best.state_evicted_count = getattr(best, "state_evicted_count", 0) + 1
    self.state_evictions += 1
    return True

  def state_stats(self) -> dict:
    """可观测性：有多少节点仍带状态、被按组件淘汰过多少次。"""
    with_state = 0
    evicted_nodes = 0
    stack = [self.root]
    while stack:
      node = stack.pop()
      stack.extend(node.children.values())
      if node.snapshot_id is not None:
        with_state += 1
      if getattr(node, "state_evicted_count", 0):
        evicted_nodes += 1
    return {
      "nodes_with_state": with_state,
      "nodes_state_evicted": evicted_nodes,
      "state_evictions": self.state_evictions,
    }

  def tier_stats(self) -> dict:
    """换出链路的可观测性（诊断「L2 为什么没被用到」）。"""
    return {
      "spill_ok": self.spill_ok,
      "spill_locked": self.spill_locked,
      "spill_no_host": self.spill_no_host,
      "spill_no_victim": self.spill_no_victim,
      "spill_no_slot": self.spill_no_slot,
      "relief_failures": self.relief_failures,
      "host_state_drops": self.host_state_drops,
      "attach_misses": self.attach_misses,
      "state_evictions": self.state_evictions,
      "flash_ok": self.flash_ok,
      "flash_no_store": self.flash_no_store,
      "flash_no_victim": self.flash_no_victim,
      "flash_state_drops": self.flash_state_drops,
      "spill_filtered": self.spill_filtered,
      "pruned_by_plan": self.pruned_by_plan,
      "working_set_bytes": self.state_working_set_bytes(),
    }

  def relieve_state_pressure(self) -> bool:
    """状态池满时的三级减压（损失从低到高）：

    1. **spill**：设备状态挪到 L2（保住命中能力，只花未来一次 H2D）；
    2. **丢最低优先级的主机副本**：L2 也满时，先丢命中少/最久未访问的那份 L2 状态，
       为第 1 步腾出主机空间（丢的是「本来也要重算」的那份）；
    3. **丢最低优先级的设备状态**：连主机都没有可丢的，才真正放弃某个边界的命中能力
       （Full KV 页始终保留）。
    """
    if self.prune_by_plan():
      return True
    if self.spill_one_state():
      return True
    # 主机层满：先把一份设备状态直接写到 L3（不占 L2），再把一份 L2 副本下沉到 L3
    # 以腾出主机槽，最后才丢数据（host 副本 → 设备状态）。
    if self.spill_one_state_to_flash(source="device"):
      return True
    if host_demoted := self.spill_one_state_to_flash(source="host"):
      return host_demoted and self.spill_one_state()
    if self.drop_host_one_state() and self.spill_one_state():
      return True
    if self.spill_one_state_to_flash(source="device"):
      return True
    if self.drop_one_state():
      return True
    self.relief_failures += 1
    return False

  def evict_states(self, count: int) -> int:
    """按组件批量淘汰状态：优先丢 L2 副本，再丢设备状态；返回实际丢弃数。

    Full KV 页与页 LRU 完全不动——这正是「per-component」的含义。
    """
    dropped = 0
    while dropped < count and self.drop_host_one_state():
      dropped += 1
    while dropped < count and self.drop_one_state():
      dropped += 1
    return dropped

  def state_lru_snapshot(self) -> dict:
    """可观测性：两层各自按优先级排序的（长度, 命中次数, 是否被引用）。"""

    def collect(tier: str):
      rows = []
      stack = [self.root]
      while stack:
        node = stack.pop()
        stack.extend(node.children.values())
        if node is self.root:
          continue
        if tier == "device" and node.snapshot_id is None:
          continue
        if tier == "host" and node.host_snapshot_id is None:
          continue
        rows.append((self.node_end(node), node.hit_count, node.lock_ref > 0))
      return sorted(rows, key=lambda r: (r[1], r[0]))

    return {"device": collect("device"), "host": collect("host")}

  def spill_one_state(self) -> bool:
    """把一份设备状态挪到主机层（L2），节点保留主机句柄——用容量换带宽。

    **受害者可以是「被运行中请求引用」的节点**（``require_unlocked=False``）：spill 是
    非破坏性的——在飞请求读的是自己的工作缓冲，快照只在命中路径被读；而请求侧改为**迟解析**
    （``state_boundary_node`` 在装载前重新取句柄，见 ``fused_qwen3_5._load_state_snapshot``），
    所以设备槽被还给池子、甚至被别的快照复用，都不会让请求读到脏数据。
    ``drop_one_state``（真正丢数据）仍然只允许 unlocked，否则在飞请求会**无状态可用**。

    τ-bench 实测（docs §5）：并发会话的节点全部被引用时，转出失败 186 次、捕获静默失败 166 次，
    而主机层 48 个槽一个都没用上——就是这条 ``require_unlocked`` 造成的。
    """
    pool = self.state_pool
    host = getattr(pool, "host", None) if pool is not None else None
    if host is None:
      self.spill_no_host += 1
      return False
    if bool(getattr(getattr(host, "transfers", None), "enabled", False)):
      raise NotImplementedError(
        "legacy async radix state spill requires native hybrid Spill/Load publication"
      )
    best = self._pick_state_victim(tier="device", require_unlocked=False)
    if best is None:
      self.spill_no_victim += 1
      return False
    if best.lock_ref > 0:
      self.spill_locked += 1
    # 写过滤（论文 §3.2 的系统判据）：tier 装不下整个工作集时，只写**已经被命中过**的对象；
    # 其余宁可直接放弃 —— 写了还没被读就被驱逐是纯浪费（实测 92 次 spill 里 78 次如此）。
    if not self._write_filter_allows(best):
      self.spill_filtered += 1
      return False
    host_slot = host.spill(
      pool, best.snapshot_id, key=self.tier_key(best), tokens=self.node_end(best)
    )
    if host_slot is None:
      self.spill_no_slot += 1
      return False
    # 所有权从设备槽转到主机槽：节点要在**两个池**上各持一份引用（少一个就会被别人复用）
    host.acquire(host_slot)
    pool.release(best.snapshot_id)
    best.snapshot_id = None
    best.host_snapshot_id = host_slot
    self.spill_ok += 1
    return True

  def drop_flash_one_state(self) -> bool:
    """丢掉一个节点的 **L3** 副本（损失最大的一层，最后才用）。"""
    node = self._pick_state_victim(tier="flash")
    if node is None:
      return False
    host = getattr(self.state_pool, "host", None) if self.state_pool is not None else None
    if host is None or node.flash_snapshot_id is None:
      return False
    host.release_flash(node.flash_snapshot_id)
    node.flash_snapshot_id = None
    self.flash_state_drops += 1
    return True

  def spill_one_state_to_flash(self, *, source: str = "device") -> bool:
    """把一份状态写到 L3（``source`` = ``device`` 直接写，或 ``host`` 从 L2 下沉）。

    设备→L3：拷完就把设备槽还回池子（命中时按节点迟解析句柄从 L3 读回）。
    L2→L3：主机槽腾出来给别的快照（主机层满了但这份状态还值得留时走这条）。
    """
    pool = self.state_pool
    host = getattr(pool, "host", None) if pool is not None else None
    if host is None or not host.flash_available():
      self.flash_no_store += 1
      return False
    if source == "device":
      victim = self._pick_state_victim(tier="device", require_unlocked=False)
      if victim is None:
        self.flash_no_victim += 1
        return False
      handle = host.spill_to_flash(
        pool, victim.snapshot_id, key=self.tier_key(victim), tokens=self.node_end(victim)
      )
      if handle is None:
        return False
      host.acquire_flash(handle)  # 节点持有 ⇒ pin 住：淘汰/剪枝不能把它摘走（句柄会悬空）
      pool.release(victim.snapshot_id)
      victim.snapshot_id = None
      victim.flash_snapshot_id = handle
      self.flash_ok += 1
      return True

    victim = self._pick_state_victim(tier="host", require_unlocked=False)
    if victim is None:
      self.flash_no_victim += 1
      return False
    handle = host.demote_slot_to_flash(
      victim.host_snapshot_id, key=self.tier_key(victim), tokens=self.node_end(victim)
    )
    if handle is None:
      return False
    host.acquire_flash(handle)
    host.release(victim.host_snapshot_id)
    host.free_slot(victim.host_snapshot_id)
    victim.host_snapshot_id = None
    victim.flash_snapshot_id = handle
    self.flash_ok += 1
    return True

  def _write_filter_allows(self, node: "TreeNode") -> bool:
    """tier 装得下工作集，或这个边界已经被命中过 ⇒ 允许写。"""
    if not self.write_filter_enabled:
      return True
    host = getattr(self.state_pool, "host", None) if self.state_pool is not None else None
    if host is None or not hasattr(host, "write_filter"):
      return True
    capacity = int(host.num_slots) * int(host.bytes_per_slot())
    working = self.state_working_set_bytes()
    return bool(host.write_filter(working, capacity, int(node.hit_count)))

  def state_working_set_bytes(self) -> int:
    """可复用状态工作集的字节估算：带状态句柄的边界数 × 一份快照的字节数。

    这是 reuse-working-set（论文 §3.2）在端侧的可算代理：radix 里还留着状态的边界，
    就是「将来可能被再次读到」的那批对象。
    """
    pool = self.state_pool
    host = getattr(pool, "host", None) if pool is not None else None
    slot_bytes = int(getattr(host, "slot_bytes", 0) or 0)
    if slot_bytes <= 0:
      return 0
    count = 0
    stack = [self.root]
    while stack:
      node = stack.pop()
      stack.extend(node.children.values())
      if node is self.root:
        continue
      if (
        node.snapshot_id is not None
        or node.host_snapshot_id is not None
        or node.flash_snapshot_id is not None
      ):
        count += 1
    return count * slot_bytes

  def prune_by_plan(self) -> bool:
    """减压第 0 步：让目录把判为 recompute/discard 的 L2/L3 对象摘掉（按定义无损）。"""
    pool = self.state_pool
    host = getattr(pool, "host", None) if pool is not None else None
    if host is None or not hasattr(host, "prune_by_plan"):
      return False
    model = getattr(self, "prefetch_model", None)
    prefill_tps = float(getattr(model, "prefill_tokens_per_s", 6000.0) or 6000.0)
    margin = float(getattr(model, "margin", 1.0) or 1.0)
    watermark = float(os.environ.get("MINIINFER_TIER_COMPRESS_WATERMARK", "0.9"))
    before = host.pruned_by_plan
    host.prune_by_plan(prefill_tps=prefill_tps, margin=margin, compress_watermark=watermark)
    if host.pruned_by_plan > before:
      self.pruned_by_plan += host.pruned_by_plan - before
      return True
    return False

  def state_boundary_candidates(self, node: "TreeNode", matched_len: int) -> dict:
    """hybrid 命中的边界查询：``deepest``（device/host/flash 里最深的）与 ``device_only``。

    ``deepest = (len, device_slot|None, host_slot|None, flash_slot|None, node)``；
    ``device_only = (len, slot|None, node)`` —— 拉取不划算时的回退档。
    """
    deepest = (0, None, None, None, self.root)
    device_only = (0, None, self.root)
    host = getattr(self.state_pool, "host", None) if self.state_pool is not None else None
    cursor = node
    while cursor is not None and cursor.parent is not None:
      end = self.node_end(cursor)
      if end <= matched_len:
        # L3 句柄可能已经不在了（淘汰/剪枝时被节点 pin 保护，但升级路径上仍要如实反映）：
        # 悬空句柄不能当作"有状态"，否则命中会去读一条不存在的记录。
        flash_slot = cursor.flash_snapshot_id
        if flash_slot is not None and host is not None and not host.has_flash(flash_slot):
          flash_slot = None
        if (
          cursor.snapshot_id is not None
          or cursor.host_snapshot_id is not None
          or flash_slot is not None
        ) and end > deepest[0]:
          deepest = (
            end,
            cursor.snapshot_id,
            cursor.host_snapshot_id,
            flash_slot,
            cursor,
          )
        if cursor.snapshot_id is not None and end > device_only[0]:
          device_only = (end, cursor.snapshot_id, cursor)
      cursor = cursor.parent
    return {"deepest": deepest, "device_only": device_only}

  def match_prefix(self, key: list[int]) -> tuple[torch.Tensor, "TreeNode"]:
    if len(key) == 0:
      return torch.empty((0,), dtype=torch.int64), self.root
    if self.page_size > 1:
      page_aligned_len = self._align_len(len(key))
      key = key[:page_aligned_len]
    node = self.root
    access_time = time.monotonic()
    node.last_access_time = access_time

    child_key = self.get_child_key_fn(key)

    value = []
    while len(key) > 0 and child_key in node.children:
      child = node.children[child_key]
      child.last_access_time = access_time
      # 命中价值信号：沿匹配路径累加（前缀被任何请求命中 ⇒ 它的状态更值钱，
      # 按组件淘汰时应该更晚被丢）
      child.hit_count += 1
      # KV 页组被换出的节点：先 materialize（新页 + 回填 + 改写 value）才能被引用。
      # 腾不出设备页就到此为止：用更短的前缀，剩余部分重算（而不是拿陈旧页号去读）。
      if child.kv_tier_handle is not None:
        if self._materialize_hook is None or not self._materialize_hook(child):
          self.kv_refusals += 1
          break
      prefix_len = self.key_match_fn(child.key, key)
      if prefix_len < len(child.key):
        try:
          new_node = self._split_node(child.key, child, prefix_len)
        except _TierBackedSplitRefused:
          self.kv_refusals += 1
          break
        value.append(new_node.value)
        node = new_node
        break
      else:
        value.append(child.value)
        node = child
        key = key[prefix_len:]

        if len(key):
          child_key = self.get_child_key_fn(key)
    if value:
      value = torch.cat(value)
    else:
      value = torch.empty((0,), dtype=torch.int64, device=self.device)
    return value, node

  def insert(self, key: list[int], value=None):
    # In paged mode we can only safely own full pages in radix cache.
    # Keep insert aligned with match_prefix semantics to avoid dangling refs.
    if self.page_size > 1:
      aligned_len = self._align_len(len(key))
      if aligned_len == 0:
        return 0
      if aligned_len != len(key):
        key = key[:aligned_len]
        if value is not None:
          value = value[:aligned_len]
    if value is None:
      # 优化：使用 torch.as_tensor 避免 CUDA 同步
      value_cpu = torch.as_tensor(key, dtype=torch.int64)
      value = value_cpu.to(self.device, non_blocking=True)
    return self._insert_helper(self.root, key, value)

  def evict(self, num_tokens: int):
    leaves = self._collect_leaves()
    eviction_heap = [(node.last_access_time, node) for node in leaves]
    heapq.heapify(eviction_heap)

    num_evicted = 0
    while num_evicted < num_tokens and len(eviction_heap):
      _priority, x = heapq.heappop(eviction_heap)

      # 已经换出的节点：设备页早还给分配器了，这里没有可释放的字节 —— 跳过它
      # （不删节点：它的前缀还在 L2 里，命中时 materialize 回来）。
      if x.kv_tier_handle is not None:
        continue

      before_available = self.token_allocator.available_size()
      # 先问 KV 页组层：值不值得把这一段「停」到 L2（页还给分配器、前缀仍可复用）。
      if self._offload_hook is not None and self._offload_hook(x):
        num_evicted += max(0, self.token_allocator.available_size() - before_available)
        self.kv_offloads += 1
        continue

      self.token_allocator.free(x.value)
      after_available = self.token_allocator.available_size()
      # Count net newly available token slots instead of inferred pages.
      # This avoids overcounting when stale/duplicate page refs exist.
      num_evicted += max(0, after_available - before_available)
      self._delete_leaf(x)

      if len(x.parent.children) == 0 and x.parent.lock_ref == 0:
        new_priority = x.parent.last_access_time
        heapq.heappush(eviction_heap, (new_priority, x.parent))
    # self.pretty_print()
    logger.debug(f"Evicted {num_evicted} tokens, requested {num_tokens}")

  def inc_lock_ref(self, node: TreeNode):
    delta = 0
    while node != self.root_node:
      if node.lock_ref == 0:
        self.evictable_size_ -= len(node.key)
        self.protected_size_ += len(node.key)
        delta -= len(node.key)
      node.lock_ref += 1
      node = node.parent
    return delta

  def dec_lock_ref(self, node: TreeNode):
    delta = 0
    while node != self.root_node:
      if node.lock_ref == 1:
        self.evictable_size_ += len(node.key)
        self.protected_size_ -= len(node.key)
        delta += len(node.key)
      node.lock_ref -= 1
      if node.parent is None:
        assert node is self.root_node, "This request holds the node from another tree"
      node = node.parent
    return delta

  def evictable_size(self):
    aligned = self.evictable_size_ // self.page_size * self.page_size
    if self.token_allocator is None:
      return aligned
    # Evictable cache must be bounded by currently used physical capacity.
    used = max(0, self.token_allocator.size - self.token_allocator.available_size())
    return min(aligned, used)

  def protected_size(self):
    # protected size refers to the size of the cache that is locked
    return self.protected_size_ // self.page_size * self.page_size

  def total_size(self):
    total_size = 0
    stack = [self.root]
    while stack:
      current_node = stack.pop()
      total_size += len(current_node.value) if current_node.value is not None else 0
      for child in current_node.children.values():
        if child.evicted:
          continue
        stack.append(child)
    return total_size

  def pretty_print(self):
    self._print_helper(self.root, 0)
    logger.debug(f"#tokens: {self.total_size()}")

  def _align_len(self, length: int) -> int:
    """向下取整到 page_size 的倍数"""
    return (length // self.page_size) * self.page_size

  @staticmethod
  def _mix_key(key: int, chunk: list[int]) -> int:
    """把一页 token 混进页哈希链（确定性 64-bit；与节点怎么切无关）。"""
    digest = zlib.crc32(array.array("q", chunk).tobytes(), key & 0xFFFFFFFF) & 0xFFFFFFFF
    return ((digest << 32) | ((key ^ digest) & 0xFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF

  def set_kv_tier_hooks(self, *, offload=None, materialize=None, release=None) -> None:
    """装 KV 页组的三个钩子（P2）：换出 / 回填 / 释放句柄。

    钩子都在**字节侧**（Python/CUDA）：radix 只负责「什么时候叫它们」与「调用后节点的
    ``value`` 是否还可用」——换出后 ``value`` 变成陈旧 id，命中时由 materialize 改写。
    """
    self._offload_hook = offload
    self._materialize_hook = materialize
    self._release_hook = release

  def page_chain(self, node: "TreeNode") -> list[int]:
    """节点覆盖的每一页的链值（页哈希链），长度 = 节点页数。

    ``tier_key(node)`` 就是它的最后一个元素。KV 页组换出需要**逐页**键：目录里
    ``batch_exists`` 的语义是「从头部连续命中」，缺一页就停。
    """
    cached = getattr(node, "page_chain", None)
    if cached is not None:
      return cached
    parent = node.parent
    if parent is None or parent.parent is None:
      key = 0
    else:
      chain = self.page_chain(parent)
      key = chain[-1] if chain else 0
    page = self.page_size
    values: list[int] = []
    for offset in range(0, len(node.key), page):
      key = self._mix_key(key, node.key[offset : offset + page])
      values.append(key & 0xFFFFFFFFFFFFFFFF)
    node.page_chain = values
    node.tier_key = values[-1] if values else 0
    return values

  def tier_key(self, node: "TreeNode") -> int:
    """节点边界的内容键 = 从 root 到该边界的**页哈希链**（末页的链值）。

    为什么按页链而不是「节点自己的 token 混进父键」：radix 的分裂会改变节点边界，
    而内容键必须对同一前缀保持不变（否则 L2/L3 里同一份状态会因为一次 split 而换键，
    命中不了、还会重复写）。节点边界都是页对齐的（insert 截断 + split 对齐），
    所以「按绝对页位置切」这件事是可做的：父节点在 start 处的链值就是本节点的起点。
    """
    chain = self.page_chain(node)
    return chain[-1] if chain else 0

  def _split_node(self, key: list[int], child: TreeNode, split_len: int):
    # new_node -> child
    new_node = TreeNode()
    new_node.children = {self.get_child_key_fn(key[split_len:]): child}
    new_node.parent = child.parent
    new_node.lock_ref = child.lock_ref
    new_node.key = child.key[:split_len]
    new_node.value = child.value[:split_len]
    child.parent = new_node
    child.key = child.key[split_len:]
    child.value = child.value[split_len:]
    new_node.parent.children[self.get_child_key_fn(key)] = new_node
    # 分裂改变了 parent 链：内容键缓存必须失效（否则同一前缀会因为一次 split 换键）。
    new_node.tier_key = None
    new_node.page_chain = None
    child.tier_key = None
    child.page_chain = None
    # 被换出的页组属于**整段**：分裂前必须先 materialize；钩子不在（或腾不出页）就拒绝分裂，
    # 让调用方用更短的前缀 —— 分裂开来的两半都无法单独从那一份换出记录里恢复。
    if child.kv_tier_handle is not None:
      if self._materialize_hook is None or not self._materialize_hook(child):
        raise _TierBackedSplitRefused()

    return new_node

  def _insert_helper(self, node: TreeNode, key: list[int], value):
    access_time = time.monotonic()
    node.last_access_time = access_time
    if len(key) == 0:
      return 0
    child_key = self.get_child_key_fn(key)
    logger.debug("Inserting key length %d", len(key))
    total_prefix_len = 0

    while len(key) > 0 and child_key in node.children:
      node = node.children[child_key]
      node.last_access_time = access_time
      prefix_len = self.key_match_fn(node.key, key)
      total_prefix_len += prefix_len
      key = key[prefix_len:]
      value = value[prefix_len:]

      if prefix_len < len(node.key):
        new_node = self._split_node(node.key, node, prefix_len)
        node = new_node

      if len(key):
        child_key = self.get_child_key_fn(key)
        logger.debug("Descending to child key length %d", len(key))

    if len(key):
      new_node = TreeNode()
      new_node.parent = node
      new_node.key = key
      new_node.value = value
      node.children[child_key] = new_node
      self.evictable_size_ += len(key)
      logger.debug("Created new node with key length %d", len(key))
    # self.pretty_print()
    return total_prefix_len

  def _collect_leaves(self):
    ret_list = []
    stack = list(self.root_node.children.values())

    while stack:
      cur_node = stack.pop()
      if len(cur_node.children) == 0:
        if cur_node.lock_ref == 0:
          ret_list.append(cur_node)
      else:
        stack.extend(cur_node.children.values())

    return ret_list

  def _print_helper(self, node: TreeNode, indent: int):
    """Prints the radix tree in a human-readable format."""
    stack = [(node, indent)]
    while stack:
      current_node, current_indent = stack.pop()
      logger.debug(
        f"{' ' * current_indent} {len(current_node.key)} {current_node.key[:10]} r={current_node.lock_ref}"
      )
      for key, child in current_node.children.items():
        stack.append((child, current_indent + 2))

        assert key == self.get_child_key_fn(child.key), (
          f"{key=}, {self.get_child_key_fn(child.key)=}"
        )

  def _delete_leaf(self, node):
    key = self.get_child_key_fn(node.key)
    v = node.parent.children.pop(key, None)
    assert v == node, f"parent does not have child key, {key}"

    self.evictable_size_ -= len(node.key)
    # 换出记录的句柄也要还：节点都没了，那些字节没人能再找到。
    if node.kv_tier_handle is not None:
      if self._release_hook is not None:
        self._release_hook(node.kv_tier_handle)
      node.kv_tier_handle = None
    # 节点同时可能持有设备槽、主机槽与 L3 句柄：三个都要还，否则池会把它回收给别的节点。
    if node.flash_snapshot_id is not None:
      host = getattr(self.state_pool, "host", None) if self.state_pool is not None else None
      if host is not None:
        host.release_flash(node.flash_snapshot_id)
      node.flash_snapshot_id = None
    if node.host_snapshot_id is not None:
      host = getattr(self.state_pool, "host", None) if self.state_pool is not None else None
      if host is not None:
        host.release(node.host_snapshot_id)
      node.host_snapshot_id = None
    if node.snapshot_id is not None:
      # The node owned the pool reference; dropping the pointer alone would let
      # the pool recycle the slot while some other node still advertises it.
      if self.state_pool is not None:
        self.state_pool.release(node.snapshot_id)
      node.snapshot_id = None


if __name__ == "__main__":
  tree = RadixCache(token_allocator=None, page_size=2)

  # Example token id sequences (as lists of ints)
  tree.insert([1, 2, 3])
  tree.insert([1, 2, 3])
  tree.insert([1, 2, 4, 5])
  tree.insert([1, 2, 4, 5, 6, 7])
  tree.insert([8, 9, 10, 11, 12])
  tree.pretty_print()

  logger.info(tree.match_prefix([1, 2, 3, 13, 14]))
  logger.info(tree.match_prefix([1, 2, 3]))
  logger.info(tree.match_prefix([8, 9, 10, 11, 12, 13]))

  tree2 = RadixCache(token_allocator=None, page_size=1)
  tree2.insert([1, 2, 3])
  tree2.insert([1, 2, 4, 5])
  tree2.insert([1, 2, 4, 5, 6, 7])
  tree2.insert([8, 9, 10, 11, 12])
  # tree2.pretty_print()
  logger.info(tree2.match_prefix([1, 2, 3, 13, 14]))
  logger.info(tree2.match_prefix([1, 2, 3]))
  logger.info(tree2.match_prefix([8, 9, 10, 11, 12, 13]))
