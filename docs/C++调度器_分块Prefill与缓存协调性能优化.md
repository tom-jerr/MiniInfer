# C++20 调度器分块 Prefill 与缓存协调性能优化

> 范围：`csrc/scheduler`（`Scheduler` / `CacheCoordinator` / `ForwardResources` / pybind11 绑定）及 Python 桥接层 `miniinfer/engine/cpp_control_plane.py`。
> 目标：消除分块 prefill（`tryScheduleNextChunk()`）与稳态 decode（`scheduleDecodes()`）热路径上的冗余分配检查、$O(P^2)$ 前缀重复发布、整表重复导出，以及 `canFitWithEviction()` 的二次方扫描，同时保持 Full / SlidingWindow / MambaState 多缓存组的原子协调语义不变。

---

## 1. 背景与问题拆解

在 TokenSpeed 风格的控制面里，分块 prefill 需要区分两件不同的事：

1. **安排下一个 prefill chunk**（必须每块执行）：推进 `pf.window`、发布已完成前缀、回收过期 SWA/Mamba 槽位、记录 `TrackForward()` 并写入 `ExecutionPlan`。
2. **确认缓存资源与导出块表**（存在大量冗余工作）：
   - Full attention 在首块 `tryScheduleFirstChunk()` 时已一次性预留 `prompt + decode_input_tokens + headroom`，后续 chunk 通常无需分配新块；
   - SWA / Mamba 在首块不会覆盖整个 prompt，仍需在后续 chunk 随 `chunk_end` 推进逐步扩展。

对照源码排查后，定位出 5 处耦合在一起的实际性能/记账问题：

| # | 位置 | 原实现问题 | 复杂度 / 后果 |
|---|---|---|---|
| 1 | `coordinator.h::Admit()` | 用 `plans[g].target_slots` 而非 `tables[g].NumSlots()` 计算 `available_tokens` | Full 组后续 chunk 会把首块预留的 `headroom` 记账清零或截断，导致 decode 阶段过早脱离快路径 |
| 2 | `scheduler.h::tryScheduleNextChunk()` | 无论是否需要新块，每块都构造 `GroupDemand` 并进入 `Admit()` | 对已预留充足的 Full-only（及未跨块的混合组）产生冗余堆分配与协调开销 |
| 3 | `coordinator.h::canFitWithEviction()` | 未对空闲块充足情况早退，且在 `for (id = 1..num_lcm_blocks)` 循环内重复调用 `index_.EvictableCount(*bg)` | 有缓存条目时每次 `Admit()` 退化为 $O(\text{num\_lcm\_blocks} \times \text{cached\_entries})$，实测单 chunk 可达 30–90 ms |
| 4 | `coordinator.h::Publish()` | 每次调用都从 `p = 0` 重扫到 `full_pages` 重新查表注册 | 长 prompt 分块与逐 token decode 下总计 $O(P^2)$ 次哈希表查询 |
| 5 | `scheduler.h::exportTables()` + `python_module.cpp` | 每块 / 每 decode 步重建完整 `std::vector<int32_t>`，跨 pybind11 再转 Python `list[list[int]]`，Python 侧再逐页循环拼 `kv_indices` | $O(P)$ 反复分配与拷贝，且在长上下文大 batch decode 时成为主要 CPU 瓶颈 |

---

## 2. 优化项与代码修改详解

### 2.1 修复 `Admit()` 的 `available_tokens` 记账

- **文件**：[csrc/scheduler/cache/coordinator.h](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L409-L410)
- **修改**：
  ```cpp
  // Before:
  const int32_t covered = plans[g].target_slots * groups_[g].block_granularity;
  tables[g].available_tokens = std::max(0, covered - demands[g].token_end);

  // After:
  const int32_t covered = tables[g].NumSlots() * groups_[g].block_granularity;
  tables[g].available_tokens = std::max(0, covered - demands[g].token_end);
  ```
- **原因与不变量**：
  - `Admit()` 只会扩张、不会收缩 `tables[g].slots`；`ReclaimExpired()` 和 `sparse_start_tok` 只会在头部留空洞，尾部 `[active_start, NumSlots())` 始终是已物化的有效槽位。
  - 因此 `tables[g].NumSlots() * block_granularity - token_end` 才是该组真实剩余可用 token 数。修复后，无论 Full-only 还是混合模型（SWA/Mamba 触发慢路径 `Admit()` 时），Full 组首块预留的 `headroom` 都不会再被后续 chunk 抹掉。

---

### 2.2 `tryScheduleNextChunk()` 跨组快路径与单一预留公式

- **文件**：[csrc/scheduler/scheduler/scheduler.h](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L397-L433), [L557-L601](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L557-L601)
- **修改**：
  1. 抽出 `continuationReserveTokens(uint32_t g, bool completes)`，由 `buildPrefillDemands()` 与 `tryScheduleNextChunk()` 共用，避免两处预留公式漂移：
     - 未完成 chunk（`!completes`）：所有组均为 `0`；
     - 尾块（`completes`）：`kMambaState` 为 `max(block_granularity, decode_input_tokens)`，其余为 `decode_input_tokens`。
  2. 在 `tryScheduleNextChunk()` 中加入与 `scheduleDecodes()` 对称的快路径检查：
     - 遍历所有缓存组，只要每组满足 `tables[g].NumSlots() * block_granularity >= chunk_end + continuationReserveTokens(g, completes)`，则原地更新每组 `available_tokens = covered - chunk_end`，直接跳过 `buildPrefillDemands()` 与 `Admit()`；
     - 只要任意一组容量不足，**不修改任何组的 `available_tokens`**，直接回退到 `Admit()` 执行多组原子分配。
- **语义等价性**：续块调用 `Admit()` 时 `first_chunk_probe == nullptr`，不会做前缀匹配；所有组需求为 0 时不触发驱逐、不产生 `fresh_block_ids`、不改 `slots`，唯一副作用即更新 `available_tokens`。

---

### 2.3 `canFitWithEviction()` 早退与按组缓存 `EvictableCount`

- **文件**：[csrc/scheduler/cache/coordinator.h](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L548-L577)
- **修改**：
  1. 对每个组先判 `if (need[g] <= pool_.FreeHoles(g)) continue;`，本地空洞满足时不扫描 `PrefixCacheIndex`。
  2. 计算完 `extra_parents_needed` 后，若 `extra_parents_needed <= pool_.NumEmptyLcmBlocks()` 立即 `return true`，跳过全池 `num_lcm_blocks` 扫描。
  3. 用局部 `evictable(groups_.size(), -1)` 懒缓存 `index_.EvictableCount(g)`，避免在 `for (id = 1..num_lcm_blocks)` 循环内对同一缓存组反复遍历整张 `PrefixCacheIndex`。
- **复杂度变化**：
  - 原实现：最坏 $O(\text{num\_lcm\_blocks} \times \text{cached\_entries})$，且无压力路径同样触发；
  - 修改后：慢路径降至 $O(G \cdot \text{cached\_entries} + \text{num\_lcm\_blocks})$（通常 $G \in \{1,2,3\}$），空块充足时跳过全池扫描。

---

### 2.4 `Publish` 增量水位线（$O(P^2) \to$ 均摊 $O(1)$）

- **文件**：
  - [csrc/scheduler/fsm/states.h](file:///home/lzy/MiniInfer/csrc/scheduler/fsm/states.h#L98)：`ForwardResources` 新增 `int32_t published_pages{0}`。
  - [csrc/scheduler/cache/coordinator.h](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L261-L281)：`Publish(..., int32_t start_page = 0)` 只遍历 `[start_page, full_pages)`。
  - [csrc/scheduler/scheduler/scheduler.h](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L338-L357), [L525-L527](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L525-L527)：
    - `tryScheduleFirstChunk()` 将 `res.published_pages` 初始化为 `hit_pages`（命中块已被当前请求持有 `CacheBlockRef`，引用计数 $\ge 2$，生命周期内不会被驱逐；同时避免把 cacheable SWA 命中点之前未计算的空槽误发布进索引）。
    - `publishRequest()` 开头判断 `if (full_pages <= res->published_pages) return;`，仅对新落盘页计算哈希并发布，完成后推进 `res->published_pages = full_pages`。
    - 请求被撤回（`Retracted`）或完成（`Finished`）时，`ForwardResources` 随状态机 RAII 销毁，重新接纳时自动重置水位线。

---

### 2.5 `exportTables` 增量镜像 + COW 快照 + 零拷贝 NumPy 导出

- **文件**：
  - [csrc/scheduler/cache/coordinator.h](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L33-L90), [L219-L231](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L219-L231), [L375-L411](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L375-L411)
  - [csrc/scheduler/scheduler/scheduler.h](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L44-L60), [L366-L372](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L366-L372)
  - [csrc/scheduler/bindings/python_module.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/bindings/python_module.cpp#L11-L27), [L80-L89](file:///home/lzy/MiniInfer/csrc/scheduler/bindings/python_module.cpp#L80-L89)
  - [miniinfer/engine/cpp_control_plane.py](file:///home/lzy/MiniInfer/miniinfer/engine/cpp_control_plane.py#L251-L324), [L390-L436](file:///home/lzy/MiniInfer/miniinfer/engine/cpp_control_plane.py#L390-L436)
- **核心设计**：
  1. `BlockTable` 内部维护 `std::shared_ptr<std::vector<int32_t>> exported_ids`，仅在唯二会修改 `slots` 的入口（`Admit()` 实际增长/写入槽位、`ReclaimExpired()` 实际回收过期槽位）做增量更新；
  2. 写前通过 `MutableExportedIds()` 检查 `use_count() > 1` 执行 Copy-on-Write：
     - 正常单步同步执行时，上一轮 `ExecutionPlan` 已析构，`use_count() == 1`，增量写入完全原地 $O(\Delta)$；
     - 若上层（测试或未来异步 `ForwardThread`）仍持有历史 `ExecutionPlan` 或 Python NumPy 视图，自动触发 COW 克隆，保证历史快照绝对不可变、无数据竞争；
  3. `ScheduledPrefill::block_tables` 与 `ScheduledDecode::block_tables` 改为 `std::vector<SharedBlockIds>`，`exportTables()` 从整表遍历拷贝变为每组一次 `shared_ptr` 拷贝（$O(G)$）；
  4. pybind11 侧通过 `exportBlockTablesAsNumpy()` + `py::capsule` 托管 `shared_ptr` 生命周期，零拷贝暴露只读 `np.ndarray[int32]`；
  5. `cpp_control_plane.py` 的 `_run_prefills` / `_run_decodes` 改为直接切片 `bt[:num_pages]` 后 `np.concatenate`（batch=1 时零拼接），消除 Python 侧逐页推导循环。
- **附带修复**：同步补齐了此前 `scheduler.h` 重命名遗留的两处编译不匹配（[test_scheduler.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/tests/test_scheduler.cpp#L240) 的 `ReqFinishedEvent` 与 [python_module.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/bindings/python_module.cpp#L118) 的 `BlockPoolSnapshot`）。

---

## 3. 单元测试覆盖与验证结果

新增 4 个针对性用例，覆盖所有新增分支与不变量：

| 测试用例 | 文件 | 验证目标 |
|---|---|---|
| `scheduler_incremental_publish_and_cow_block_table_snapshots` | [test_scheduler.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/tests/test_scheduler.cpp#L276-L324) | 96-token 3-chunk Full+SWA：Full 跨块共享同一 COW 指针；SWA 扩容与过期回收触发 COW 不污染旧快照；后续请求命中全部 96 token |
| `scheduler_next_chunk_fast_path_preserves_full_headroom` | [test_scheduler.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/tests/test_scheduler.cpp#L326-L361) | Full-only 3-chunk + 48 步 decode：续块与全部 decode 零新块分配、COW 指针不变，完整保留首块 headroom |
| `coordinator_admit_preserves_headroom_and_hybrid_slow_path_fallback` | [test_scheduler.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/tests/test_scheduler.cpp#L363-L420) | 直接断言 `Admit()` 在 `NumSlots() > target_slots` 时保留 `available_tokens`；Full+Mamba 续块回退 `Admit()` 扩展 Mamba 且 Full 零分配、headroom 完整延续到 decode |
| `test_cpp_scheduler_block_tables_readonly_cow_numpy` | [test_cpp_scheduler.py](file:///home/lzy/MiniInfer/tests/test_cpp_scheduler.py#L158-L209) | 验证 pybind11 导出为只读 `np.ndarray[int32]`，Full 零拷贝共享同一地址，SWA 过期回收触发 COW 不改写 Python 侧旧数组 |

**执行结果**：
- `build/cpp/miniinfer_scheduler_tests`（`-fsanitize=address,undefined`）：**23/23 通过，0 failed checks**
- `.venv/bin/pytest -q tests/test_cpp_scheduler.py`：**5/5 通过**

---

## 4. Benchmark 对比与归因分析

- **测试条件**：`clang++ -std=c++20 -O3 -DNDEBUG`，单线程纯 C++ `Scheduler::NextExecutionPlan()` 耗时（含 1 轮预热，取 7–9 次中位数，消费 `block_tables[0]` 防止死代码消除）。
- **三组消融对照**（用于把 `canFitWithEviction()` 的二次方 bug 与其余优化的纯收益拆开观察）：
  - **HEAD**：优化前基线；
  - **MID**：在 `HEAD` 上**仅**合入 `canFitWithEviction()` 早退与循环外缓存修复；
  - **OPT**：完整合入全部 5 项优化。

| 场景 | HEAD (μs) | MID：仅修 `canFit` (μs) | OPT：全量优化 (μs) | OPT vs MID | OPT vs HEAD |
|---|---:|---:|---:|---:|---:|
| **S1** Dense 16k（64 chunks × 256）+ 128 decode，池 4096 / 预热 8×2k | prefill 5,225,389.6<br>decode 639,289.5<br>total 5,945,246.8 | prefill 1,461.8 (22.84/chunk)<br>decode 2,652.8 (20.89/step)<br>total 4,289.2 | **prefill 693.2 (10.83/chunk)**<br>**decode 25.6 (0.20/step)**<br>**total 723.0** | **2.11×**<br>**103.6×**<br>**5.93×** | **7,538×**<br>**24,972×**<br>**8,223×** |
| **S2** Dense 4k（16 chunks × 256）+ 128 decode，池 4096 / 预热 8×2k | prefill 554,192.4<br>decode 251,063.0<br>total 805,255.4 | prefill 216.5 (13.53/chunk)<br>decode 702.4 (5.53/step)<br>total 887.7 | **prefill 143.2 (8.95/chunk)**<br>**decode 24.8 (0.20/step)**<br>**total 167.9** | **1.51×**<br>**28.3×**<br>**5.29×** | **3,870×**<br>**10,123×**<br>**4,796×** |
| **S3** Hybrid Full+SWA(1024) 8k（32 chunks × 256）+ 64 decode，池 4096 / 预热 4×2k | prefill 3,030,430.6<br>decode 302,511.1<br>total 3,326,788.8 | prefill 3,326.2 (103.94/chunk)<br>decode 934.2 (14.83/step)<br>total 4,235.5 | **prefill 2,190.9 (68.47/chunk)**<br>**decode 104.2 (1.65/step)**<br>**total 2,339.3** | **1.52×**<br>**8.97×**<br>**1.81×** | **1,383×**<br>**2,903×**<br>**1,422×** |
| **S4** 稳态 Decode batch=16 @ 4k × 64 steps，池 8192 | —（旧预热脚本混入分块，未单独计入） | decode 7,896.9<br>(123.39 /step) | **decode 137.4**<br>**(2.15 /step)** | **57.5×** | — |

**结果解读**：
1. **`canFitWithEviction()` 修复消除量级悬崖**：有数千缓存条目时，`HEAD` 单次 `Admit()` 耗时 30–90 ms（足以直接拖垮整个控制面）；修复后回到微秒级。
2. **剔除该项后的纯收益（OPT vs MID）**：
   - **长上下文 Dense 分块 prefill**：提升 **1.51×–2.11×**（16k / 64 chunks 从 22.84 μs/chunk 降至 **10.83 μs/chunk**），主要来自 `tryScheduleNextChunk()` 快路径 + `Publish` 水位线 + COW `exportTables`。
   - **稳态 decode**：提升 **28.3×–103.6×**（batch=16 @ 4k 从 123.39 μs/step 降至 **2.15 μs/step**），来自 `Publish` $O(1)$ 早退 + COW 零拷贝导出 + `available_tokens` 记账修复避免了 decode 阶段每 16 步误入 `Admit()`。
   - **Hybrid Full+SWA**：prefill 提升 **1.52×**、decode 提升 **8.97×**；SWA 续块每块仍需走 `Admit()` 扩容，耗时高于 Dense 属预期行为（同时见下方 Review 第 1 条进一步优化空间）。

---

## 5. Code Review 收口记录与剩余限制（Ponytail Review）

复查本次全部改动及关联调用方后，已直接收口以下 4 项 review 发现：

1. **【已修复】`canFitWithEviction()` 空父块充足时跳过 `EvictableCount(g)`**（[coordinator.h](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L533-L542)）：在循环前先算 `raw_parents_needed = sum(ceil(max(0, need[g] - FreeHoles(g)) / packing[g]))`，满足 `raw_parents_needed <= pool_.NumEmptyLcmBlocks()` 直接 `return true`，避免非拥塞路径扫描整张 `PrefixCacheIndex`。
2. **【已修复】`SharedBlockIds::begin()` / `end()` 判空安全**（[coordinator.h](file:///home/lzy/MiniInfer/csrc/scheduler/cache/coordinator.h#L40-L41)）：改为返回 `data()` 与 `data() + size()`，对默认构造的空 `SharedBlockIds{}` 安全可迭代。
3. **【已删除】死代码 `BlockTable::ExportIds()`**：已无任何调用方，删除净减 14 行。
4. **【已加固】`exportBlockTablesAsNumpy()` 异常安全**（[python_module.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/bindings/python_module.cpp#L16-L23)）：在 `py::capsule` 接管前改用 `std::unique_ptr` 托管 `holder` 再 `.release()`。

**剩余已知限制**：
- `exportBlockTablesAsNumpy()` 通过 `py::detail::array_proxy` 清除写标志依赖 pybind11 内部符号，升级 pybind11 版本时需留意编译兼容性；
- Python 侧 `pf.block_tables[g]` / `dc.block_tables[g]` 已从 `list[int]` 变为只读 `np.ndarray[int32]`，外部脚本若假设 `isinstance(..., list)` 或原地修改将抛异常；
- 实测中暴露出 `Scheduler::NextExecutionPlan()` 一处既有边界死锁：当 `waiting_requests == 0`、`empty_lcm_blocks == 0` 且所有 `Decoding` 请求都因无空闲块而 stall 时，由于 `maybeRetractAndGrant()` 仅由 `schedulePrefills()` 的 `capacity_blocker` 触发，调度器会持续返回空计划（本轮未改该语义，建议后续在 `scheduleDecodes()` 全部 stall 且 `active_decodes == 0` 时触发 victim 撤回）。

---

## 6. 与 vLLM 0.31.0 端到端 GPU 对照（Qwen3-0.6B，RTX 4060 8 GB）

### 6.1 实验环境与特性差异声明

- **硬件与模型**：NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB），`/home/lzy/models/Qwen3-0.6B`，`bfloat16`，`block_size / page_size = 16`，`max_model_len = 2048`，`gpu_memory_utilization = 0.85`，`temperature = 0.0`，`ignore_eos = True`（确保两端生成完全相同的 token 数）。
- **软件版本**：
  - MiniInfer：`.venv`（`torch 2.10.0+cu128`，`flashinfer`，C++20 `miniinfer_scheduler`）；
  - vLLM：独立环境 `/home/lzy/venvs/vllm`（`vllm 0.31.0`，`torch 2.13.0+cu130`，`flashinfer-python 0.7.0.post1`）。
- **特性对等性说明**：
  - MiniInfer C++ 控制面目前支持 **同步调度 + decode Full CUDA Graph**（`enforce_eager=False`），尚未实现 overlap 调度（Phase 2b）、mixed prefill+decode 批处理与 piecewise/breakable CUDA Graph；
  - vLLM 0.31.0 完整测了 `sync + eager`、`sync + FULL_DECODE_ONLY`（与 MiniInfer 最接近的公平基线）、`sync + PIECEWISE`、`sync + FULL_AND_PIECEWISE`、`async + FULL_AND_PIECEWISE`（overlap + full/breakable CUDA Graph）。
- **压测过程中顺手修复的一处既有 bug**：[cuda_graph_runner.py](file:///home/lzy/MiniInfer/miniinfer/engine/cuda_graph_runner.py#L326-L378) 在使用 C++ 原生 ragged `native_kv_indices` 时仍会调用 `kv_cache_mgr.get_page_table()`，导致满 batch 时 1-based `req_pool_index` 越界且每步多一次无用 gather/copy；已加 `use_native_ragged` 门禁跳过，并消除了 [cpp_control_plane.py](file:///home/lzy/MiniInfer/miniinfer/engine/cpp_control_plane.py#L102) 对只读 NumPy 数组的 `UserWarning`。

### 6.2 Workload A：32 并发离线批处理（无共享前缀）

> 32 条随机 prompt（128–512 tokens，总计 8,679 in），输出 128–256 tokens（总计 6,024 out），`enable_prefix_cache = False`，`max_num_batched_tokens = 2048`。

| 引擎 | 模式 | Wall (s) | Out tok/s | Tot tok/s | 相对 MiniInfer Graph |
|---|---|---:|---:|---:|---:|
| MiniInfer (C++20 调度) | `sync + eager`* | 23.228 | 259.3 | 633.0 | 0.21× |
| **MiniInfer (C++20 调度)** | **`sync + decode_cudagraph`** | **4.993** | **1,206.4** | **2,944.6** | **1.00×** |
| vLLM 0.31.0 | `sync + eager` | 4.365 | 1,380.1 | 3,368.6 | 1.14× |
| vLLM 0.31.0 | `sync + PIECEWISE` | 3.618 | 1,664.9 | 4,063.5 | 1.38× |
| vLLM 0.31.0 | `sync + FULL_AND_PIECEWISE` | 3.511 | 1,715.7 | 4,187.6 | 1.42× |
| vLLM 0.31.0 | `sync + FULL_DECODE_ONLY` | 3.499 | 1,721.5 | 4,201.8 | 1.43× |
| vLLM 0.31.0 | `async + FULL_AND_PIECEWISE` | **3.330** | **1,808.8** | **4,414.8** | **1.50×** |

- **MiniInfer C++ 调度器实测开销**：246 步总计 **17.50 ms**（**71.1 μs/step**，仅占总墙钟 **0.35%**）。

### 6.3 Workload B：16 并发共享前缀分块 Prefill + Decode

> 16 条 prompt（共享 1024 前缀 + 512 独有 = 1536 tokens，总计 24,576 in），输出 128 tokens（总计 2,048 out），`enable_prefix_cache = True`，`max_num_batched_tokens = 512`。

| 引擎 | 模式 | Wall (s) | Out tok/s | Tot tok/s | 相对 MiniInfer Graph |
|---|---|---:|---:|---:|---:|
| MiniInfer (C++20 调度) | `sync + eager`* | 11.318 | 181.0 | 2,352.4 | 0.44× |
| **MiniInfer (C++20 调度)** | **`sync + decode_cudagraph`** | **4.994** | **410.1** | **5,330.8** | **1.00×** |
| vLLM 0.31.0 | `sync + eager` | 3.048 | 671.9 | 8,734.7 | 1.64× |
| vLLM 0.31.0 | `sync + PIECEWISE` | 3.042 | 673.3 | 8,753.1 | 1.64× |
| vLLM 0.31.0 | `sync + FULL_AND_PIECEWISE` | 2.942 | 696.2 | 9,050.7 | 1.70× |
| vLLM 0.31.0 | `sync + FULL_DECODE_ONLY` | 2.896 | 707.1 | 9,192.7 | 1.72× |
| vLLM 0.31.0 | `async + FULL_AND_PIECEWISE` | **2.848** | **719.0** | **9,346.9** | **1.75×** |

- **MiniInfer C++ 调度器实测开销**：145 步总计 **11.52 ms**（**79.4 μs/step**，仅占总墙钟 **0.23%**）。

> `*` 注：MiniInfer `sync + eager` 为 `max_extend_len=8192` 口径；MiniInfer `sync + decode_cudagraph` 已与 vLLM 严格对齐 `max_extend_len = max_num_batched_tokens`（A=2048，B=512）。

### 6.4 结论归因：C++ 调度器本身是否够快？端到端差距在哪？

1. **C++20 调度器已完全不是瓶颈**：在真实 GPU 推理中，`next_execution_plan()` + `advance()` 合计仅 **71–79 μs/step**，占总时间 **0.23%–0.35%**（整批 32/16 请求总调度时间仅 11–18 ms）。
2. **MiniInfer 与 vLLM 的 1.43×–1.75× 端到端差距来自数据面与 Python 桥接，而非调度器**：
   - 仅看 `sync + eager`，vLLM（4.37 s）就比 MiniInfer（23.23 s）快 **5.3×**，说明单步 Python 算子发射与融合度差距很大；MiniInfer 开启 decode CUDA Graph 后把差距从 5.3× 收窄到 **1.43×**（对标 vLLM `sync + FULL_DECODE_ONLY`）。
   - 剩余差距主要来自：(a) MiniInfer prefill 未图化且无 `torch.compile` 算子融合；(b) `CppControlPlane` 每步仍有 Python 元数据拼装与 `sampled.tolist()` 同步回传；(c) 尚未支持 mixed prefill+decode 混批。
3. **vLLM 内部特性收益拆解**：在 0.6B + RTX 4060 上，`FULL_DECODE_ONLY`（3.499 s / 2.896 s）已覆盖绝大部分 CUDA Graph 收益（甚至略快于纯 `PIECEWISE` 的 3.618 s / 3.042 s）；在此基础上叠加 `async_scheduling`（overlap）带来 **+3.3% ~ +5.4%** 的额外吞吐提升。

---

## 7. Phase 2b 落地：Decode 缺块撤回 + 单线程 ZOS Overlap + Nsight Systems 实证

按设计文档 [2026-12-03-cpp-scheduler-decode-retract-and-zos-overlap-design.md](file:///home/lzy/MiniInfer/docs/superpowers/specs/2026-12-03-cpp-scheduler-decode-retract-and-zos-overlap-design.md) 完成全部实现，并顺手用 `MINIINFER_DATA_PLANE_SYNC_DEBUG=error` 揪出并消除了 `FlashInferBackend.update_native_cuda_graph_metadata` 在 `actual_bs < padded_bs` 时回退 `block_table[mask]`（触发 `nonzero` 全流同步）的隐藏同步点。

### 7.1 代码改动摘要
- **Part 1（Decode 缺块撤回防死锁）**：[scheduler.h](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L470-L535), [L732-L785](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L732-L785) — `scheduleDecodes()` 接出 `decode_blocker`，整轮零推进时通过 `maybeRetractForDecode()` 优先撤回静默（`results_in_flight == 0`）victim 并在同轮重试，绝不强杀在途请求，兜底放宽豁免彻底消除 `waiting==0 && empty==0` 僵死。
- **Part 2（C++ `overlap_depth=1` 契约）**：[states.h](file:///home/lzy/MiniInfer/csrc/scheduler/fsm/states.h#L98-L102)、[scheduler.h](file:///home/lzy/MiniInfer/csrc/scheduler/scheduler/scheduler.h#L250-L300)、[python_module.cpp](file:///home/lzy/MiniInfer/csrc/scheduler/bindings/python_module.cpp#L51-L90) — 增加 `overlap_depth`、`speculative_tokens`、`finishing`（延迟释放不变量）与 `ScheduledDecode::input_from_inflight`。
- **Part 2（Python 单线程 ZOS + NVTX）**：[cpp_control_plane.py](file:///home/lzy/MiniInfer/miniinfer/engine/cpp_control_plane.py#L432-L648)、[llm_engine.py](file:///home/lzy/MiniInfer/miniinfer/engine/llm_engine.py#L772-L781) — 静态 GPU `future_token_buf[max_running + 1]` + 双槽 pinned D2H + `cuda.Event`，发射第 $N+1$ 步后再 `_commit_pending()` 回收第 $N$ 步，并支持 `MINIINFER_NVTX=1` 埋点。
- **零同步 Padded Native CSR 修复**：[flashinfer_backend.py](file:///home/lzy/MiniInfer/miniinfer/layers/attention_backend/flashinfer_backend.py#L298-L330) — `actual_bs < padded_bs` 时直接在 CPU 侧补齐 `indptr` / `last_page_len`，彻底消除 `block_table[mask]` 隐式同步。

### 7.2 Nsight Systems（`/usr/local/bin/nsys`）定量验证 ZOS 生效

测试条件：`Qwen3-0.6B`，16 并发 × 256 prompt + 64 decode tokens，Decode CUDA Graph，`MINIINFER_NVTX=1`，`nsys profile --trace=cuda,nvtx` 导出 SQLite 统计：

| Nsight Systems 指标 | SYNC (`overlap=False`) | ZOS (`overlap=True`) | 变化 / 结论 |
|---|---:|---:|---|
| `PROFILE_WINDOW` 总耗时 | 812.00 ms | **763.35 ms** | **-48.65 ms（1261.5 → 1344.8 tok/s，+6.6%）** |
| 纯 Decode 窗口耗时（扣除 prefill） | 597.4 ms | **554.4 ms** | **-43.0 ms（+7.8%）** |
| 每步同步等待（`sync::d2h_tolist` vs `zos::commit_prev`） | 8,088.7 μs | **7,188.4 μs** | **每步精准隐藏 ~900 μs CPU 发射开销** |
| `cudaMemcpyAsync` 总耗时 | 675.97 ms | **162.90 ms** | **-513 ms**（同步 pageable `.tolist()` 替换为异步 pinned D2H + `cudaEventSynchronize`） |
| `pack_and_launch` 内阻塞 CUDA 同步次数 | 0 | **0** | 数据面零隐式同步 |

### 7.3 更新后与 vLLM 0.31.0 端到端对照（RTX 4060 8 GB，`Qwen3-0.6B`）

| 场景 | MiniInfer（修复前 `sync`） | MiniInfer（修复后 `sync`） | **MiniInfer（修复后 `ZOS`）** | vLLM 0.31.0 (`sync + FULL_DECODE_ONLY`) | vLLM 0.31.0 (`async + FULL_AND_PIECEWISE`) |
|---|---:|---:|---:|---:|---:|
| **Workload A**（32 并发，6,024 out） | 4.993 s (1,206.4 tok/s) | 3.300 s (1,825.2 tok/s) | **3.083 s (1,954.0 tok/s)** | 3.499 s (1,721.5 tok/s) | 3.330 s (1,808.8 tok/s) |
| **Workload B**（16 并发共享前缀，2,048 out） | 4.994 s (410.1 tok/s) | **2.241 s (913.8 tok/s)** | 2.287 s (895.4 tok/s) | 2.896 s (707.1 tok/s) | 2.848 s (719.0 tok/s) |
| **Workload A-64**（64 并发满池撤回，12,351 out） | 死锁挂死 | — | **6.308 s (1,957.9 tok/s)** | — | — |

**验证结论**：
- C++ ASAN+UBSAN 单测 **25/25 通过**，Python + GPU e2e（`tests/csrc/test_cpp_scheduler.py` + `tests/csrc/test_cpp_engine_e2e.py`，含 `MINIINFER_DATA_PLANE_SYNC_DEBUG=error` 与 `overlap=True` vs `False` token 逐字一致）**8/8 通过**；
- 修复 padded native CSR 隐式同步并叠加单线程 ZOS 后，MiniInfer 在 **Workload A 超过 vLLM 0.31.0 `async + FULL_AND_PIECEWISE` +8.0%**（1,954.0 vs 1,808.8 out tok/s），在 **Workload B 领先 +24.5%~27.1%**，且此前必死的 64 并发满池撤回场景稳定跑通。
