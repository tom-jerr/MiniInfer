# 统一池的分配管理：KV 按 token 分页 vs 状态按请求分槽

结论先说：**应该统一管理，但统一的是「字节预算 + 准入判定 + 前缀有效性」，不是分配器本身。**
KV 与状态的分配粒度、生命周期、共享语义都不同，硬塞进一个分配器只会把两者都弄坏；而把
"一份预算、两端生长、页/slot 各自分配、前缀要求两侧同时在场"这几件事放在一起，才是有价值的统一。
SGLang 就是这么做的，而且比我们多做了两件关键的事：**页主序布局**与**虚拟→物理 + 页搬迁**。

## 1. 两种资源为什么不能用同一种粒度

| | Full KV | GDN/线性状态（Mamba 类） |
| --- | --- | --- |
| 分配单位 | 页（`page_size` 个 token） | **slot（一个请求一份）** |
| 写入者 | 产出该 token 的那次 forward（写一次） | 该请求每一步都在改写（工作态） |
| 共享语义 | 页内容写一次后**只读可共享**（前缀命中） | 工作态**不可共享**；页边界快照写一次后只读可共享 |
| 生命周期 | 随请求释放 / 被 radix 节点钉住 | 快照被 radix 节点钉住（`snapshot_id`），工作态随请求 |
| 容量量纲 | 内存字节 ∝ token 数 × 每 token 字节 | 槽数 ∝ **并发请求数**（+ 少量每请求工作槽） |

所以容量旋钮的量纲本来就不同：一侧是"能给多少 token"，另一侧是"能给多少请求同时在跑"。
这也是为什么 SGLang 的状态容量最终落在 `max_running_requests` 上（见 §3.7）。

## 2. MiniInfer 现状（本文写作时的代码）

- 一条 `uint8` 缓冲 `UnifiedMemoryPool`：KV 页从**左端**向右发（`kv_capacity_bytes() == state_start`），
  状态槽**自右向左**锚定（`slot i` 地址 = `total − (i+1)·slot_bytes`），`state_start` 是动态边界。
- KV 张量是**层主序**的每层连续视图（`buffer.kv_view(...)`，`shape=(kv_row, heads, head_dim)`），
  因此**整个跨度必须 ≤ `state_start`**（构造期硬校验）；状态槽视图经 `state_slot_view(slot, within, ...)`。
- 切分是**静态**的：`plan_unified_split(total, kv_bytes_min, state_slot_bytes, state_slots_wanted)`
  ——先满足 KV 下限 `MINIINFER_UNIFIED_KV_MIN_MB`（默认 512MB），再把状态槽给到
  `MINIINFER_HYBRID_STATE_SLOTS`（默认 8），**剩下全给 KV**；预留 20% 给临时缓冲
  （`MINIINFER_UNIFIED_RESERVED_RATIO`）。
- 准入：KV 侧问 `token_allocator.available_size()`，状态侧问 `StatePool.free_slots` —— **两者互不知情**。
  淘汰：KV 走 `prefix_cache.evict()`；状态走 `StatePool.allocate()` 的 LRU + 引用计数 + `_evict_hook`
  （按组件丢状态，保留页）。
- 前缀复用规则是**联合**的：radix 只匹配到 `min(页命中, 状态快照边界)`，复用某长度必须
  两侧都在（`state_hit_len` 与 `pages` 一致），否则回退到更浅的快照边界。
- **运行时字节互借**：**单向（状态 → KV）已实现**——回收「边界侧空闲状态槽」（`StatePool.reclaim_tail_slots`）
  把边界上移，同一条缓冲里 KV 的**可分配容量**随之增长（`PagedTokenAllocator.grow_capacity` 只追加页号，
  已发出的页号不动），**零搬迁**、不重切视图、不失效图；容量上限是 KV 张量的声明跨度。
  准入侧由 `available_tokens()` 叠加 `yield_query()`（否则调度器不提交批次、钩子永远不触发 ⇒ 饿死）。
  反向（KV → 状态）**未实现**，需要「物理分配器」才能安全收缩虚拟 id 空间（见 Step 3b）。
  历史：layer-major 时代那条让位路径因跨度越界被删除过一轮，见
  `docs/统一池_前缀复用NaN_定位与修复.md`。
- **已经与 SGLang 对齐的部分**（不必再改）：
  - 组件语义：`drop_one_state()`「只丢状态、保留 Full KV 页」，与 SGLang
    `evict_states`/`ComponentType.MAMBA` 同义（`kvcache/radix_cache.py:207-225`）；
  - **级联**：节点被移除时同时归还设备槽与主机槽引用（`_delete_leaf`，`radix_cache.py:549-565`，
    注释明确"两个都要还，否则池会把它回收给别的节点"）；
  - 受害者选择：带快照 + `lock_ref == 0` + 命中次数少/最久未访问（`_state_priority`，:169-190）；
  - 边界查询：`state_boundary_candidates()` 给 deepest（含 L2）与 device-only 两档（:314-334）；
  - 每请求 checkpoint 上限 `snapshot_keep`（默认 2）≈ SGLang `mamba_max_states_per_path`。

## 3. SGLang 的 unified 是怎么做的（源码证据）

1. **一条物理缓冲，两端池**：`UnifiedKVPool` 的 docstring 写明
   "One physical `uint8` byte buffer shared by N sub-pools … Two END pools (one grow-up, one grow-down)
   … optional float MIDDLE pools live between their frontiers. Allocators keep byte ranges disjoint;
   no usage tracking here."（`mem_cache/unified_memory_pool.py:297-303`），缓冲是
   `torch.empty(total_bytes + view_tail_pad_bytes)` 且 **`self._raw.zero_()`**
   ——注释："unset slots must read as zeros (matches non-shared)"（`unified_memory_pool.py:353-366`），
   另有 `SGLANG_DEBUG_POISON_POOL` 用 bf16-NaN 填满来**确定性检测"读了未写字节"**（:357-363）。
   **缓冲大小 = 两侧名义容量之和（超分）**：`total_bytes = max_total_num_tokens × full_spec.entry_bytes()
   + max_mamba_cache_size × mamba_spec.entry_bytes()`（`unified_memory_pool.py:1343-1354`，三池版 :2045-2054），
   且 `unified_total_bytes = budget_bytes - (budget_bytes % 4096)`（`kv_cache_configurator.py:2406-2408`）。
2. **方向是 spec 的一部分**：`SubPoolSpec.grow_direction ∈ {"up","down","float"}`，构造时断言
   "exactly one grow-up and one grow-down END sub-pool"（`unified_memory_pool.py:78-104, 323-330`）。
   **具体分配与我们的相反**：Mamba hybrid 是 `[mamba(up, 低字节) | full(down, 高字节)]`，源码注释
   "full-attn at the high-byte end (grow-down), mamba at the low-byte end (grow-up)"
   （`unified_memory_pool.py:1330-1342`）。即**状态在低端向上、KV 在高端向下**；我们（KV 低端→高、
   状态高端→低）是它的镜像。合理性解释：会搬家的是 KV 页（page-major + v2p），把"会动的一侧"
   放在可移动的那一端，状态侧就能保持 `slot × entry_bytes` 的零换算寻址（[INFERENCE]）。
   注意**安全性不依赖方向**：页主序让每个页 envelope 自身紧凑，永不会跨边界。
3. **粒度按种类分开**：状态分配器 `UnifiedMambaSlotAllocator` 明确 `page_size == 1`，注释
   "Mamba state is per-request, orthogonal to paging."（`unified_memory_pool.py:995-1001`）；
   KV 侧仍是分页分配器（页级 alloc/free）。
4. **页主序（page-major）布局**：`UnifiedMHATokenToKVPool` 的外层 id 映射是
   `kernel_id(t) = (t // ps) * (ps * 2 * layer_num) + t % ps`，注释说明"layer- and K/V-independent,
   each view's storage_offset folding in its block origin"，并设 `kv_cache_layout="page_major"`
   （`unified_memory_pool.py:546-599`）。⇒ **一个页的各层 K/V 在字节上连续**，层张量是带 stride 的视图，
   页因此成为可整体搬迁的 atomic envelope（`move_kv_cache` 的注释："Relocate slots by whole page envelope"，
   `unified_memory_pool.py:611-621`）。
5. **虚拟→物理 + 页搬迁**：每个子池有自己的分配器（`MultiEndedAllocator`，
   `allocator/unified_sub_pool.py:267`）与 `virtual_to_physical` 表；`_flush`/`flush_for_allocation`
   把空穴挤出来（搬迁页），需要 forward 的 `done_event` 做栅栏，空闲时摊销且有单次搬移上限
   （`unified_sub_pool.py:198-210, 407-431, 495-542`）。上层（`HybridReqToTokenPool`）只存**虚拟 id**，
   地址换算经 `translate_mamba_indices`（`unified_memory_pool.py:1049-1063`）。
6. **准入按字节协调 + 跨侧折算**：`schedulable_available_size()` 会把对侧“可排空的洞”算进来（注释：
   "credits the peer's drainable holes since alloc flushes the peer before extending"，
   `unified_memory_pool.py:975-981`）；`alloc(N)` 在扩容前先 flush 对侧。调度侧还把**一个 mamba 槽
   折算成若干 Full token 的字节**（`_mamba_slot_cost = mamba_slot_full_token_cost()`，
   `managers/schedule_policy.py:700-718`），可用量 = `mamba_allocator.schedulable_available_size()`
   加上 `tree_cache.mamba_evictable_size()`（同处）——**把“可淘汰的对侧数据”也算成可用**。
7. **互借的两级机制**（仅 `--enable-unified-memory` 开时；静态路径是两块独立分配）：
   (a) **分配器级 peer compaction**：缺页时 `_relieve_for_alloc` 先 flush **生长方向上的邻居**
       （注释："own compaction trades one hole for one gap byte (net zero); only a NEIGHBOUR's
       compaction releases into the shared gap"，`allocator/unified_sub_pool.py:764-770`），
       邻居压缩并把 watermark 回退（`_absorb_boundary_holes`，:1737-1758）⇒ 中间间隙变大 ⇒
       缺的一侧得以生长；两个端池用 `bind_peer` 双向绑定（`unified_mamba.py:96-98`，低/高端由生长方向决定）。
   (b) **缓存级 donor**：`UnifiedRadixCache.evict_for_alloc` 目标为 MAMBA 时**先淘汰 Full 叶子**把字节让出来
       （注释："Full KV can supply bytes but cannot recycle Mamba virtual IDs"，`unified_radix_cache.py:604-666`），
       搬迁受 `moves_blocked()` 门控以免破坏 in-flight 的 disagg/HiCache 传输（`unified_sub_pool.py:722-740`）。
   单测覆盖：`test/registered/unit/mem_cache/test_multi_ended_allocator.py:3469-3542`（填满 Full →
   Mamba `alloc(1)` 失败 → `evict_for_alloc` 淘汰 Full 叶子 → 成功，且 `verify_byte_accounting() == []`）。

8. **容量各自推导，不是一个 byte ratio**：状态预算 = `total_rest_memory × mamba_full_memory_ratio / (1+ratio)`
   （`kv_cache_configurator.py:2536-2539`），再折成 `max_mamba_cache_size` 个 slot；同时用
   "每请求需要几个槽"做基数——`MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO = 3`，
   开 overlap 的 ping-pong 再加 1~2（`kv_cache_configurator.py:180-185, 2256-2285`）。KV 拿剩下的字节换算 token。
9. **前缀有效性按组件**：`UnifiedRadixCache` 用 `ComponentType`（`FULL` / `SWA` / `MAMBA`）记账，
   `ComponentType.MAMBA: MambaComponent`（`unified_radix_cache.py:130, 199`），淘汰时按组件分别设目标
   （`available_size_targets[ComponentType.MAMBA]`，`unified_radix_cache.py:623-664`）——
   即"可以只丢状态、保留页"。**池本身按名字字符串（'full'/'swa'/'mamba'）索引，ComponentType 只是
   radix 树的派发键**（`unified_memory_pool.py:349-352, 421-455`；`unified_cache/component_type.py:6-31`，
   成员为 FULL/SWA/MAMBA/C128/AUXILIARY_SWA）。
   淘汰是**每组件独立 LRU + 级联**：内部节点优先级 Full=2 > SWA=1 > Mamba=0，叶子一律 0 ⇒ 淘汰任意
   叶组件会级联到同节点其他组件，内部节点的 Full 淘汰会级联掉 SWA/Mamba
   （`unified_cache/components/base.py:494-518`、`unified_tree_core.py:2002-2045`）。
   另有一条我们值得抄的规则：**Full 命中可以比 Mamba 快照更深**，多出来的部分用
   `mamba_branching_seqlen` 表达（按 `lcm(mamba_cache_chunk_size, tree_page)` 对齐，
   `unified_cache/components/mamba.py:157-187`）——即"KV 命中了、状态边界更浅，就往深里重算一段"；
   每条路径的状态 checkpoint 还有上限 `mamba_max_states_per_path`（:248-304）。

> 说明：第 4 条"SGLang 用页主序换取**可搬迁性**"是从 `move_kv_cache` 的注释与其 envelope 语义推出的
> 因果解释（[INFERENCE]）；其**事实**部分（id 公式、`page_major`、整页搬迁）由源码直接支持。

## 4. 两边差异一览

| 维度 | MiniInfer（当前） | SGLang |
| --- | --- | --- |
| 缓冲 | 一条 `uint8`，两端生长 | 同 |
| KV 布局 | **层主序**（层连续视图） | **页主序**（页 envelope，层视图带 stride） |
| 地址映射 | 无（id 即物理偏移） | 每子池 `virtual_to_physical` + `kernel_id` 换算 |
| 运行时互借 | **不可用**（跨度必须 ≤ 边界） | 可用：`_flush` 搬迁页 + 空闲摊销 + done_event 栅栏 |
| 准入 | 两个池各自报可用量 | `schedulable_available_size`（把对侧可排空的洞算进来） |
| 状态粒度 | 每请求快照槽（同） | 每请求 slot（`page_size=1`，同） |
| 未写字节 | `torch.empty`（可能 NaN） | **`zero_()`**，另有 `SGLANG_DEBUG_POISON_POOL` 用 NaN 填来做确定性检测 |
| 预算切分 | 静态：KV 下限 + 槽数 + 剩余给 KV | unified 路径**按两侧名义需求之和超分**，实际切分由运行时 frontier 决定；静态路径才按 ratio 分字节 |
| 生长方向 | KV 低端→高、状态高端→低（本仓库约定） | **镜像**：mamba 低端向上、full KV 高端向下 |
| 状态淘汰 | LRU + 引用计数 + `_evict_hook`（按组件丢状态） | **每组件独立 LRU + 级联优先级**（Full=2 > SWA=1 > Mamba=0），另有 `mamba_evictable_size()` |

## 5. 建议路线（分片，每片可独立验证/回退）

**Step 1（现状，已完成）**：静态切分 + 跨度硬校验 + 联合前缀有效性 + KV 不足时淘汰前缀。
- 不变量：`kv_span ≤ state_start`；槽地址只依赖 `(total, slot_bytes, 槽号)`。
- 验证：`tests/unittests/test_unified_pool.py`（对向布局/边界/跨度校验）、`test_qwen35_engine_e2e.py`
  前缀复用 token 与 HF 一致；端到端 bench 与独立池持平。

**Step 2（已落地：布局可搬迁）** —— 本轮完成并实测：

| 环节 | 结果 / 证据 |
| --- | --- |
| 页主序视图 | `UnifiedMemoryPool.kv_page_major_views()`：一个 token 的 2L 行连续（层在 token 内交织），一页 = `ps·2L·row_bytes` 的紧凑 envelope；层视图 `as_strided`（`stride(0) = 2L·row_elems`，行内仍连续） |
| store 内核 | 目标块步长改为**从张量 `stride(0)` 推导**；`CheckContiguous` 放宽为 `CheckRowsContiguous`；CuTe 快路径仅在目标紧凑时启用，strided 目标走向量化/字节回退（`kernels/csrc/ops/store_kv_cache.cu`） |
| flashinfer | 实测接受 strided K/V：贪心 token 与连续布局**逐位一致** |
| 独立池 | `MHAKVCacheStorage` 支持页主序自分配（`MINIINFER_KV_LAYOUT=page_major|layer_major`，默认 `page_major`） |
| 正确性 | e2e **6/6**；四组合（统一/独立 × page_major/layer_major）前缀复用 token 逐位一致；内核单测 **165 passed** |
| store 延迟/带宽（每层 K+V 一次调用） | T=1：11.6 µs vs 42.7 µs；T=16：11.1 µs vs 49.4 µs；T=512：**8.5 µs / 124 GB/s** vs 14.6 µs / 72 GB/s（page-major 更快；小批量以调用/启动开销为主） |

收益：**已用 KV 字节从左端紧凑增长**（容量 c 占 `c·2L·row_bytes`），页成为可整体搬迁的 envelope ⇒
① "跨度伸进状态区"那类别名缺陷在结构上不再可能；② 为 Step 3 的超分 + frontier 浮动备好前提。

**Step 3a（已完成：状态 → KV 单向互借，零搬迁）** —— 页主序让已用字节从 0 连续，所以这一向
不需要 v2p/搬迁：

| 机制 | 做法 |
| --- | --- |
| 超分跨度 | 页主序时 KV 视图跨度 = `available − 最小状态保留`（`compact_kv=True` 放宽池的"跨度 ≤ 边界"硬校验）；**容量仍受当前边界 `state_start` 约束** ⇒ 已用字节 = 容量 × 每 token 字节 ⊂ [0, 边界) |
| 零搬迁让位 | 槽自右向左锚定 ⇒ 回收**下标最大**的空闲槽就是"把边界往上挪"，**其余槽地址不变**（`StatePool.reclaim_tail_slots` + `UnifiedMemoryPool.release_state_slots`）⇒ 不重切视图、不失效 CUDA Graph |
| 分配器扩容 | `PagedTokenAllocator.grow_capacity()` **只追加页号**：已发出的页（请求、radix 里的下标）不受影响 |
| 触发（缺页） | `KVCacheManager.set_reclaim_hook/_try_unified_reclaim` 在 `prepare_for_extend` / `prepare_for_decode` 空闲页不足时先让位，再走淘汰前缀 |
| 触发（准入） | **只挂缺页钩子不够**：调度器先按 `available_tokens()` 决定批次大小，物理页不够就根本不提交批次 ⇒ 钩子永远没机会触发，请求**饿死**（实测卡死 300 s）。因此 `available_tokens()` 现在叠加 `set_yield_query` 注册的"可让出量"（= 边界侧空闲槽 × 每槽 token，按页取整、受跨度余量约束）= SGLang `schedulable_available_size` 的对应物 |
| 不变量 | 账面与分配器都**按页对齐**（换不到一整页就干脆不动状态池）；扩容上限 = 视图跨度；活槽一律不碰；地址不变 ⇒ 图不失效 |

顺带修掉一个规划器 bug：`plan_unified_split` 会给出**非整槽**的状态字节（旧池默默浪费掉），
现在按整槽分配（`state_bytes = slot_bytes × slots`），池构造期的严格校验因此暴露了它。

**本步踩的三个坑**（都是"新代码与既有约定不一致"，且都被测试/断言逼出来）：

1. **准入必须先算入可让出量**：只挂"缺页"钩子不够——调度器按 `available_tokens()` 决定批次大小，
   物理页不够时批次根本不提交，钩子永远没机会触发，请求**饿死**（实测卡死 300 s）。现在
   `available_tokens()` 叠加 `yield_query`（上限抬到 `size + yieldable`）。
2. **页号是 1-based**：`PagedTokenAllocator.clear()` 用 `arange(1, num_pages+1)`（0 留 padding），
   所以 `grow_capacity` 必须从 `num_pages+1` 开始追加，否则重发最高页号、和 free 表撞车
   （`alloc_extend` 的唯一性断言会炸）。
3. **属性名**：引擎上是 `self.kv_cache_mgr`，写成 `kv_cache_manager` 会静默拿到 None
   （日志照样打"新增 N tokens"但分配器没扩）⇒ 让位看似成功、实际未生效。

**实测（强制稀缺：4 条 1509-token 请求 × 初始 KV 仅 1443 token）**：
`kv_tokens 1443 → 6259`（两次让位：+1600 / +3216，回收 3 个边界侧空闲槽），状态槽 15 → 12，
4/4 请求全部完成，输出 token 与宽预算基线**逐位一致**。

**Step 3b（未实现：需要「物理分配器」才能安全落地）**

目标：状态侧要字节时，把 KV 的**高地址页**腾空并交还给状态区（当前已实现的只有反向那一半：
状态 → KV）。按现有几何实现到一半时撞上一个**结构性阻塞**，记下来以免下次重走：

1. 让出字节 ⇒ 必须**收缩 KV 的页数**；
2. 但我们的**虚拟 id 空间 == 分配器空间 == 映射键**（`page_map[v] = p`）：收缩之后，被释放的
   虚拟页再次发放时，映射仍指向别的页占用的物理页 ⇒ **两个虚拟页共享同一物理页** ⇒ 静默损坏。
   搬运时把映射维持成**置换**（源/目标物理页的持有者互换，`migrate_pages` 已这么做）能修好
   「用→用、空闲→空闲」，但**仍无法把虚拟 id 空间收小**——那需要重映射所有持 id 方
   （`req_to_token_pool`、radix 节点里存的 loc），代价与风险都很大。
3. SGLang 之所以能做，是因为把它**放在同一个分配器里**：`MultiEndedAllocator` 同时拥有
   「虚拟 id 发放」与「物理放置」（`virtual_to_physical`），页搬迁只改物理侧，虚拟 id 永不变；
   收缩上限（`cap`）也就只是物理侧的事。

⇒ 正确的下一步是引入**物理分配器**（对齐 `MultiEndedAllocator`）：分配返回 (虚拟 id → 物理页)
的放置结果，`free` 回收物理页，搬迁只动物理侧；有了它，收缩/生长/水位回退才能安全实现。
本次已把这条方向的半成品接线**全部回退**，只保留**已被单测覆盖的映射原语**
（`page_map` / `translate_pages` / `translate_locs`（负值保留）/ `migrate_pages`）与已跑通的
**正向（状态 → KV）让位**，不留"看着能用、实际会损坏数据"的功能。
**与 SGLang 的两点差异**（都不影响正确性，属后续优化）：① 我们的搬页是**按需同步**（一次搬完所有高位在用页），SGLang 在 `on_idle()` 里摊销并设单次搬移上限；② 我们没有"邻居压缩 + 水位回退"的精细策略，只在需要时整体压缩。

**Step 3（可选）**：v2p 表 + 页搬迁 + 完成栅栏 ⇒ 真正的两端互借。
- 触发：`schedulable_available_size` 式的联合查询；搬迁在 `on_idle()` 里限额摊销
  （SGLang 的模式），栅栏必须用 forward 的完成事件（对齐我们契约里"逻辑空闲 ≠ 设备完成"）。

**不做**：在 Step 2 验证通过前不引入 v2p/搬迁；不把 admission 改成"借位"（现在没有可借的字节）。

## 6. 仍未定（留给讨论）

1. 未写字节是否恢复 `zero_()`：SGLang 明确零填充并额外提供投毒开关做测试（我们刚按你的意见回退了清零，
   这里给出上游证据供决策；注意我们的 NaN 缺陷根因是**地址重叠**，不是缺零填充）。
2. 状态槽数应该是"每请求几个"（SGLang 是 3 + ping-pong）还是现在的固定 8 个槽：
   固定槽数在并发高、快照多时会被 radix 抢光，按 `max_running_requests × ratio` 推导更贴合语义。
3. **生长方向**：我们按"KV 左→右、状态右→左"实现；SGLang 是镜像（状态低端向上、KV 高端向下），
   理由是"会搬家的资源拿可移动的那一端"。若将来做 Step 2/3，建议重新评估是否跟随 SGLang 的方向。
4. 是否值得为互借做 Step 2/3：取决于是否存在"KV 紧张而状态空闲"的真实负载；
   我们的 agent 多轮 workload 里状态 8 槽 × 18.8MB = 150MB，相对 KV（GB 级）占比很小，
   互借的收益可能低于搬迁带来的复杂度（[INFERENCE]，需用 workload 数据判断）。

## 7. 与 SGLang 的逐项对比（含差异与取舍）

| 维度 | SGLang | MiniInfer（当前） | 差异与取舍 |
| --- | --- | --- | --- |
| 缓冲 | 一条 `uint8`，多子池（1 个 grow-up + 1 个 grow-down + 可选 float 中间池） | 一条 `uint8`：KV（低端向上）+ 状态槽（高端向下） | 同骨架；我们没有 float 中间池（没有第三种资源） |
| 生长方向 | **mamba(up, 低字节) / full KV(down, 高字节)** | **KV(up, 低字节) / 状态(down, 高字节)** —— 镜像 | 取决于谁"会搬家"：搬页能力给了 KV，就把可移动的那一端留给 KV；SGLang 反之（其状态容量浮动） |
| 缓冲大小 | 两侧名义需求**之和**（超分），实际切分由 frontier 决定 | 预算内**跨度超分**（KV 跨度可越过当前边界，容量仍受边界约束） | 效果等价；我们受"预算 = 显存上限"约束 |
| KV 布局 | page-major（`kernel_id` 换算 + 层视图 stride） | page-major（**strided 视图**本身表达页内交织，不做 id 换算） | 我们省掉一层换算；代价是依赖后端按 stride 寻址（flashinfer 已实测 ✅；量化 KV 的 store 未 stride 化 ⇒ 自动退回层主序） |
| 分配粒度 | KV 页/token；状态 slot（`page_size == 1`） | 同 | 一致 |
| 虚拟→物理 | 每子池 `virtual_to_physical`，上层只存虚拟 id | `page_map` + `translate_locs`（负值保留） | 一致；我们恒等起步、搬迁时更新 |
| 搬页触发 | `_flush` / `_relieve_for_alloc`：先 flush **生长方向的邻居**，邻居压缩 + 水位回退（双向互借） | **未实现**（见 Step 3b）：阻塞点是"虚拟 id 空间 == 分配器空间"，收缩需要重映射所有持 id 方；SGLang 用独立物理分配器绕开 | 这是当前最大的一处差距，且是**结构性**的：要做就得先引入物理分配器 |
| 栅栏 | forward `done_event` + `moves_blocked()` 门控在飞传输 | 映射原语已注明栅栏要求（搬迁必须等前向读完旧地址）；正向让位不搬页，无需栅栏 | 反向实现时需要照抄这条 |
| 准入 | `schedulable_available_size()`（算入对侧可排空的洞）+ 一个状态槽折算成若干 Full token | `available_tokens()` 叠加 `yield_query()`；`_unified_yieldable_tokens` 把边界侧空闲槽按页折算成 KV token | 一致（这正是修掉"饿死"的那一环） |
| 状态容量 | `max_mamba_cache_size` **随并发推导**（ratio × max_running_requests + ping-pong）并浮动 | **按并发推导**（`plan_state_slots`：`ratio(默认 3) × max_num_seqs`，字节上限 25%/`MINIINFER_HYBRID_STATE_MAX_MB`，`MINIINFER_HYBRID_STATE_SLOTS` 可显式覆盖）；运行时可被 KV 借走 | 推导口径已对齐（基数 3 = 工作态 1 + 快照 2）；差异只剩"运行时回增"需要反向互借（见 Step 3b 的阻塞点） |
| 前缀有效性 | 全组件校验通过才推进匹配边界；`mamba_branching_seqlen` 表达"KV 命中比状态快照更深" | 匹配到 `min(页命中, 状态快照边界)`；`state_boundary_candidates` 给 deepest/device-only | 一致；我们还没做 `lcm(chunk, page)` 的 grid 对齐 |
| 淘汰 | 每组件独立 LRU + 级联优先级（Full=2 > SWA=1 > Mamba=0，叶子全 0） | 每组件独立（`drop_one_state` 保留 KV）；节点移除时设备槽 + 主机槽一起归还 | 一致（我们没有 SWA/C128 组件） |
| 未写字节 | 缓冲 `zero_()` + `SGLANG_DEBUG_POISON_POOL` 投毒检测 | 统一缓冲 `torch.empty`（按你的意见未清零）；别名风险由 page-major + 跨度约束消除 | 我们靠"地址不重叠"而非"零填充"保证安全；若要更保险可加投毒开关做测试 |

**结论**：一条缓冲、两端生长、页/slot 各自分配、**按并发推导的状态容量**、联合准入（含"可让出量"）、
组件化前缀有效性与淘汰 **已对齐**；**单向（状态 → KV）让位已实现并实测跑通**（agent bench 交错对照：
命中率 **0.602 → 0.628**、后续轮 TTFT **346 → 300 ms**、吞吐 182.1 → 186.0 tok/s，全项不劣）。仍有两处差距：

1. **反向（KV → 状态）互借未实现**，且不是"补几行"的事：需要先把「虚拟 id 发放」与「物理放置」
   合进一个分配器（对齐 SGLang `MultiEndedAllocator`）；
2. 精细度（水位回退 / 邻居压缩 / 空闲摊销）与"状态容量随并发自动浮动"的策略差异。