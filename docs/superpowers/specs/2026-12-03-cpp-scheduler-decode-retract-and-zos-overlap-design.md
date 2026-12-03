# C++20 调度器 Decode 缺块撤回与 Phase 2b ZOS Overlap 调度设计

- **日期**：2026-12-03
- **状态**：待审阅（Approved Approaches: Part 1 统一撤回 + Part 2 方案 A + 选项 1）
- **涉及模块**：
  - `csrc/scheduler/fsm/states.h`
  - `csrc/scheduler/scheduler/scheduler.h`
  - `csrc/scheduler/bindings/python_module.cpp`
  - `miniinfer/engine/cpp_control_plane.py`
  - `csrc/scheduler/tests/test_scheduler.cpp`、`tests/test_cpp_scheduler.py`、`tests/test_cpp_engine_e2e.py`

---

## 1. 背景与目标

### 1.1 为什么要做
1. **消除既有死锁**：在 RTX 4060 8 GB 上跑 64 并发离线批处理时，所有 64 条请求被接纳进入 `Decoding` 后，KV 池耗尽（`empty_lcm_blocks == 0`），此时 `waiting == 0`。由于 `Scheduler::NextExecutionPlan()` 的 `maybeRetractAndGrant()` 仅在 `schedulePrefills()` 产生 `capacity_blocker` 时触发，全部 decode 请求陷入永久 stall，引擎死循环。
2. **补齐 C++ 控制面 Phase 2b Overlap 调度**：当前 [cpp_control_plane.py](file:///home/lzy/MiniInfer/miniinfer/engine/cpp_control_plane.py#L490-L492) 为单步同步 FIFO（每步阻塞等待 `sampled.tolist()` 后再 `scheduler.advance()` 并规划下一步），导致每步 CPU 调度与 Python 元数据打包、H2D 上传直接暴露在 GPU 关键路径上（形成气泡）。

### 1.2 目标（Goals）
- **Part 1（C++ 调度器）**：任何 KV 压力场景下（包括 `waiting == 0` 且全 decode stall），调度器均能在遵守在途静默保护的前提下完成撤回与恢复，绝不僵死。
- **Part 2（Phase 2b Overlap）**：在 `CppControlPlane` 实现 `overlap_depth = 1` 的单线程 ZOS 流水线：发射第 $N+1$ 步 GPU forward 后再回收第 $N$ 步 D2H 结果，数据面发射路径通过 `MINIINFER_DATA_PLANE_SYNC_DEBUG=error` 零隐式同步校验。
- **正确性不变量**：`overlap=True` 与 `overlap=False` 在相同贪婪请求下产出的 token 序列完全一致，且在 EOS / `max_new_tokens` / `Abort` / `Retract` 边界零显存泄漏、零块表泄漏。

### 1.3 非目标（Non-Goals）
- 本轮不引入独立的 Python 后台 `ForwardThread` 或多卡 TP/DP Gloo 同步。
- 本轮不实现 mixed prefill+decode 混批（仍保持同构 `EXTEND` / `DECODE` 批）与 piecewise CUDA Graph。
- 本轮不修改 `ModelRunner` / `CudaGraphRunner` 核心图捕获接口（仅复用其现有 `input_ids` 张量输入）。

---

## 2. 方案对比与最终选型

### 2.1 Part 1：Decode 缺块撤回
- **备选 1（DeepInfer 内联 LCFS 抢占）**：在 decode 循环内直接抢占；简单但缺少 `results_in_flight == 0` 静默保护与 `ReserveCoversGeneration()` 防抖动豁免。
- **选定方案（TokenSpeed `capacity_blocker` + DeepInfer 永不僵死兜底）**：
  - `scheduleDecodes()` 接出 `Request*& decode_blocker`；
  - 整轮零推进（`!prefill_progressed && active_decodes == 0`）且存在 `decode_blocker` 时触发 `maybeRetractAndGrant()`；
  - 优先撤回 `results_in_flight == 0 && !ReserveCoversGeneration()` 的 victim 并在同轮重试；若所有候选都在途则安全返回空计划等待下一轮；若只剩豁免/自身静默请求则放宽豁免允许撤回打破死锁。

### 2.2 Part 2：Phase 2b Overlap
- **方案 A（已选定）**：DeepInfer ZOS 单线程流水线 + `future_token_buf[max_batch_size + 1]`（按 `req_pool_index` 直寻址）+ TokenSpeed `results_in_flight` 静默护栏 + `MINIINFER_DATA_PLANE_SYNC_DEBUG=error`。约 150–200 行，无线程切换与 GIL 争抢，零改动兼容 `CudaGraphRunner`。
- **方案 B（未选）**：完整移植 TokenSpeed 双线程 `EventLoop` + `ForwardThread` + `DeviceHandle`（400–600 行，单进程 TP=1 下受 GIL 限制且过重）。
- **EOS / `max_new_tokens` 边界策略（已选定选项 1）**：对所有在途 decode 统一允许 `depth=1` 推测；若提交第 $N$ 步时发现请求已结束（命中 EOS 或达到 `max_new_tokens`），直接丢弃第 $N+1$ 步对应槽位的采样结果并在 `Advance()` 中正常释放物理块。

---

## 3. 详细设计

### 3.1 Part 1：C++ 端 Decode 缺块撤回（`scheduler.h`）

1. **记录 `decode_blocker`**：
   - `scheduleDecodes(plan, token_budget, active_decodes, decode_blocker, now_ns)`：当 `coordinator_.Admit(...)` 返回 `std::nullopt` 时，若 `decode_blocker == nullptr`，记录 `decode_blocker = &req`。
2. **触发时机**：
   - 在 `NextExecutionPlan()` 第 4 步（`maybeRetractAndGrant`）及第 5 步（non-mixed decode fallback）之后，若 `!prefill_progressed && active_decodes == 0`：
     - 若 `capacity_blocker != nullptr`：按原逻辑为 prefill blocker 撤回并重试；
     - 否则若 `decode_blocker != nullptr`：为 `decode_blocker` 撤回 victim 并在同轮调用 `tryScheduleSingleDecode(*decode_blocker, plan, token_budget, active_decodes, now_ns)` 重试。
3. **静默与防死锁规则**：
   - `chooseVictim(exclude, allow_exempt)` 默认 `allow_exempt = false`（只选 `results_in_flight == 0 && !ReserveCoversGeneration()`）；
   - 当 `chooseVictim(decode_blocker, false)` 为空时：
     - 若系统中存在任何 `results_in_flight > 0` 的请求，说明在途 forward 落地后（可能 finish 释放块，或变为静默可撤回）局势会改变——本轮直接返回空计划，**绝不强杀在途请求**；
     - 若所有活跃请求均静默（`results_in_flight == 0`）仍无可用 victim，放宽 `allow_exempt = true` 再选一次（必要时允许撤回 `decode_blocker` 自身），保证永不死锁。

---

### 3.2 Part 2：C++ 端 Overlap 契约（`scheduler.h` / `states.h` / `python_module.cpp`）

1. **配置与输出字段**：
   - `SchedulerConfig` 新增 `int32_t overlap_depth{0};`（允许 `0` 或 `1`）。
   - `ScheduledDecode` 新增 `bool input_from_inflight{false};`（指示该请求本步的输入 token 尚在 GPU 在途缓冲区 `future_token_buf[req_pool_index]` 中，Python 侧不得用 CPU 侧旧 `last_token_id` 覆盖）。
2. **在途深度与推测推进**：
   - `ForwardResources` 已有 `int32_t results_in_flight{0}`，新增 `int32_t speculative_tokens{0}`（当前尚未落地到 `req.tokens` 的在途生成 token 数）。
   - 在 `scheduleDecodes()` 中：
     - 跳过 `res->results_in_flight > cfg_.overlap_depth`（即 `depth=0` 时只允许 `0` 在途；`depth=1` 时允许 `0` 或 `1` 在途）。
     - 若 `res->results_in_flight > 0`，本步推测序列长度 `effective_seq_len = req.TotalTokens() + res->speculative_tokens`（注：`PrefillDone` 首步若仍走同步边界，则 `Decoding` 首次进入时 `speculative_tokens == 0`，发射第 $N$ 步后 `speculative_tokens` 变为 `1`，发射第 $N+1$ 步时 `effective_seq_len = req.TotalTokens() + 1`、`input_from_inflight = true`）。
     - `publishRequest` 与 `ReclaimExpired` **严格只使用已确认的 `req.NumComputedTokens()`**（绝不发布未确认的推测 token）。
     - 块表容量检查与 `Admit()` 使用 `effective_seq_len`（确保第 $N+1$ 步写入的 KV 槽位已提前分配）。
     - 首块预留 `reserve_tokens` 与 `CapacityModel::SingleRequestGroupBlocks` 纳入 `(1 + cfg_.overlap_depth) * cfg_.decode_input_tokens` 边际。
3. **`Advance()` 落地与推测丢弃**：
   - 当第 $N$ 步的 `ForwardResultEvent` 落地时：`res->LandForward()`、`res->speculative_tokens = std::max(0, res->speculative_tokens - 1)`，将 `sampled_tokens` 追加到 `req.tokens`。
   - 若判定 `done == true`（EOS 或 `generated >= max_new_tokens`）：
     - 若 `res->results_in_flight == 0`：立即 `publishRequest` 并转 `fsm::Finished{}` 释放资源；
     - 若 `res->results_in_flight > 0`（说明第 $N+1$ 步已在 GPU 上发射，正在读写这些物理页！）：**不可立刻释放物理页**，标记 `res->finishing = true`（`scheduleDecodes` 跳过 `finishing == true` 的请求），等第 $N+1$ 步的 `ForwardResultEvent` 落地后丢弃其 `sampled_tokens`、执行 `publishRequest`（只发布到确认长度）并转 `fsm::Finished{}` 释放全部物理块！
   - **这条延迟释放不变量极其关键**：否则第 $N$ 步释放的块可能在第 $N+1$ 步 GPU kernel 执行完之前被复用清零，导致静默数据损坏。

---

### 3.3 Part 2：Python 端单线程 ZOS 流水线（`cpp_control_plane.py`）

1. **静态 GPU 缓冲与双槽 pinned D2H**：
   - `self._future_token_buf = torch.zeros(max_running + 1, dtype=torch.int64, device=self.device)`（按 1-based `req_pool_index` 索引）。
   - `self._pending: _PendingStep | None = None`（保存上一步在途元数据：`kind`、`plan_items`、`pinned_tokens`、`done_event`）。
2. **单步 `advance(overlap=True)` 流程（深度 = 1）**：
   ```text
   1. 调用 plan = scheduler.next_execution_plan(now_ns)
      - 若 plan 为空：
        - 若 self._pending is not None：先 _commit_pending()（同步 ev_{N-1} 并调 scheduler.advance()），再重新 plan 一次；
        - 仍为空则返回 None。
   2. 若 plan 非空：
      - 若 plan 含 prefill（且 self._pending is not None）：为保持同构批与状态边界清晰，先 _commit_pending() 再发射 prefill（prefill 期间本身已吃满 GPU，无需与上一步 decode 复杂交叉）；
      - 若 plan 为 decode：
        a. 构造 ForwardBatch（CPU 侧上传 `req_pool_indices`、`cpu_input_ids`、`inflight_mask` 等，经单次 `upload_packed` 非阻塞 H2D）；
        b. 在 GPU forward stream 上执行：
           `input_ids = torch.where(inflight_mask, self._future_token_buf[req_pool_indices], cpu_input_ids)`；
        c. 调用 `model_runner.forward(fb)` + `model_runner.sample(...)`（全程在 `_data_plane_sync_guard()` 下，禁止任何 `.tolist()` / `.item()`）；
        d. 在 GPU 上原地 scatter：`self._future_token_buf[req_pool_indices] = sampled`；
        e. 发起非阻塞 D2H：`pinned_buf[:bs].copy_(sampled, non_blocking=True)`，记录 `ev = torch.cuda.Event(); ev.record()`；
        f. **现在才**对上一步 `prev_pending` 执行 `_commit_pending()`（`prev_pending.ev.synchronize()` -> 读 pinned CPU 缓冲 -> 构造 `ForwardResultEvent` -> `scheduler.advance(events)` -> 产出 `StepResult`）；
        g. 把当前步记为 `self._pending`。
   ```
3. **收尾 Drain**：
   - `idle()` 需同时检查 `self._pending is None` 且 `scheduler.telemetry()` 活跃/等待/撤回请求均为 0。
   - `cancel(client_id)` / `close()` 前先 `_commit_pending()`（避免取消在途请求导致块提前释放）。

---

## 4. 验证与测试计划

1. **C++ 单元测试（ASAN+UBSAN，`test_scheduler.cpp`）**：
   - `scheduler_decode_stall_retract_breaks_deadlock_when_waiting_empty`：复现 64 并发满池 `waiting == 0`、`empty == 0` 场景，验证自动撤回静默 victim 并全部完成无泄漏。
   - `scheduler_overlap_depth1_speculative_decode_and_deferred_finish`：验证 `overlap_depth=1` 下 `results_in_flight=1` 允许推测调度、`input_from_inflight=true`、EOS 命中时延迟释放直到第 $N+1$ 步落地，且期间 `chooseVictim` 绝不撤回在途请求。
2. **Python 单元测试（`test_cpp_scheduler.py`）**：绑定层测试 `overlap_depth` 与 `input_from_inflight` 导出。
3. **GPU 端到端一致性 + 性能验证（`test_cpp_engine_e2e.py` + `Qwen3-0.6B` benchmark）**：
   - `MINIINFER_DATA_PLANE_SYNC_DEBUG=error` 下验证 `overlap=True` 与 `overlap=False` 贪婪输出 token 100% 一致（覆盖正常结束、EOS 提前结束、多请求不同 `max_tokens`）；
   - 复测 Workload A（32 并发 & 64 并发！）与 Workload B，对比 `overlap=False` vs `overlap=True` 以及 vLLM 0.31.0 `async + FULL_AND_PIECEWISE`。
