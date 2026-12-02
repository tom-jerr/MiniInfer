# 统一池 + 前缀复用：decode 读到 NaN（定位与修复）

> 结论先行：统一池把 **KV 张量的「声明跨度」按整段预算 `available` 切**，而状态槽区占用同一条
> 缓冲区的高端尾部。K/V 按层顺序排布（层 `i` 的 K 在 `2i·per_kv`、V 在 `(2i+1)·per_kv`），
> 跨度一大，**后面几层的 K/V 切片地址就落进了状态区里面**。于是"写状态快照"等于"覆盖那几层
> 的 KV"：前缀复用那次 extend 结束时落一份快照，紧接着的 decode 读到被覆盖/未初始化的 V，
> 最终 norm 输入 NaN，argmax 恒取 0 —— 表现就是**首 token 正确、之后一直吐 token 0**。
> 修复：KV 视图按**它自己那份预算** `kv_bytes` 切（跨度必然 ≤ `state_start`），并在
> `UnifiedMemoryPool` 里把"跨度不得越过状态区起点"变成硬校验。

## 1. 几何：KV 从左向右，状态槽从右向左

```
[0 ....................... state_start ..................... total)
 Full KV 页（低地址→高地址增长）        状态槽（slot 0 在最右，向左排）
```

- `state_start = total − num_state_slots × slot_bytes` 是**动态边界**：槽数一变，边界随之移动；
- 槽地址 = `total − (slot + 1) × slot_bytes`，只取决于 `(total, slot_bytes, 槽号)`。
  因此**在边界侧回收槽**（下标最大、地址最低的那个）时，其余槽不搬家、视图不用重切、
  冻结了地址的 CUDA Graph 也不会失效；
- 两端共用同一份预算：槽要多占，边界就下移，KV 可用字节随之减少（初始切分由
  `plan_unified_split()` 决定）。

**KV 张量的「声明跨度」必须 ≤ 边界**（`UnifiedMemoryPool` 构造期硬校验）。原因见 §3：
K/V 是按层顺序排的（层 `i` 的 K 在 `2i·per_kv`、V 在 `(2i+1)·per_kv`），跨度一旦越过边界，
后面几层的切片地址就落进状态区——这正是本缺陷。

## 2. 现象与最小复现

`MINIINFER_UNIFIED_POOL=1`（其余默认）跑引擎 e2e，**确定性**失败：

```bash
MINIINFER_UNIFIED_POOL=1 pytest -q tests/unittests/test_qwen35_engine_e2e.py
# → 1 failed, 5 passed：test_prefix_reuse_matches_hf
#   assert [64700, 0, 0, 0, ...] == [64700, 198, ...]   # 首 token 对，之后全是 0
```

触发需要同一进程内**先跑过几个请求**（快照槽位滚动 + 地址落到请求要读的 KV 行上）。最小序列
（14 s）是这四条：

```bash
T=tests/unittests/test_qwen35_engine_e2e.py
MINIINFER_UNIFIED_POOL=1 pytest -q \
  "$T::test_engine_greedy_matches_hf" "$T::test_engine_second_round_recycles_pool_slot" \
  "$T::test_wrapper_forward_batch_semantics" "$T::test_prefix_reuse_matches_hf"
```

判别实验（都为确定性结果）：

| 运行 | 结果 |
| --- | --- |
| `MINIINFER_UNIFIED_KV_MIN_MB=99999`（强制回退独立池） | 6 passed |
| 默认（部分引擎用统一池） | 1 failed / 5 passed |
| `MINIINFER_HYBRID_DECODE_CG=0`（关 decode 图） | 仍失败 |
| `MINIINFER_HYBRID_BATCHED_PREFILL=0`（关批量 prefill） | 仍失败 |
| `MINIINFER_HYBRID_POOLED_DECODE=0`（退回逐请求状态） | 仍失败 |

⇒ 与图化、批量 prefill、池化 decode 都无关，**是统一池自己的问题**。

不带 pytest 的等价复现脚本（本仓库外，属于排查脚手架）依次做：
`generate(PROMPTS)` → `generate([PROMPTS[0]])` → 再跑一次 `PROMPTS[0]` → 跑
`PROMPTS[0] + first_tokens`（命中前缀 48 token）。最后一步在独立池下得到
`[64700, 198, 262, 348, 256, 31819, 25, 10776]`，在统一池下得到 `[64700, 0, 0, 0, ...]`。

## 3. 排查链（每步都做了判别实验）

1. **先怀疑性能/内存**：`torch.profiler` 显示统一池下 `aten::cat`(639 次) 9573 ms vs 独立池
   281 ms。这是**另一件事**（预算没留白导致的显存贴顶换页），已单独修复（预算留白 20%），
   与本缺陷无关；但它一度掩盖了本缺陷的真实症状（NaN 只在部分运行里表现成"慢"）。
2. **状态侧**：快照槽内容、恢复后的工作缓冲、extend 之后 active 池行（18 个 rank）逐一查
   `isnan/isinf` —— **全部干净**。
3. **KV 侧**：读的 loc 全部落在已分配页内、页表无负值/越界；decode 读的 6 层 KV 里
   **第 6 层（最后一个 full-attention 层）的 V 有 55/65 行是 NaN**，K 干净。
4. **写入侧**：监听 `set_kv_buffer`，源数据从未含 NaN/inf；再记录"写过哪些 loc"，发现
   **读的 loc 全部写过** —— 也就是说"写进去了、读出来却是 NaN"。
5. **内存映射**：打印统一缓冲里的区间：
   ```
   state_start   = 1016541184
   KV 跨度       = 1174536192   ← 比 state_start 大：KV 视图伸进了状态区
   KV 实际容量   = 1016537088   ← 容量本身没问题
   状态视图覆盖 = [1016541184, 1174614016)
   层 5 的 V 起点 = 11 × 97.9MB = 1.077GB  ← 落在状态区里（且正是快照槽 3 的地址范围）
   ```
   ⇒ 写快照（状态区高端）与写 KV（层 5 的 V 切片）是**同一段物理内存**。

### 为什么之前没被发现

- 独立池的 KV 是 6 个**独立张量**（`torch.zeros`）⇒ 不存在重叠，也不会读到未初始化内存；
- 统一池那条缓冲是 `torch.empty` ⇒ 未写区域可能是 NaN，被 KV 读到时立刻炸；
- 症状依赖**地址落到请求要读的 KV 行上**，所以要"先跑几个请求把快照槽滚到那一段"才出现
  —— 这解释了"单跑这条用例通过、整文件跑才失败"。

## 4. 修复

`miniinfer/engine/llm_engine.py::_init_unified_hybrid_pool`：

```python
# 之前：按整段 available 切
#   span_tokens = max(available // bytes_per_token - page_size, 1)
#   kv_row = (available // (2*kv_layers*per_row_bytes)) // page * page
# 现在：按 KV 自己那份预算 kv_bytes 切（kv_bytes ≤ state_start，跨度必然在状态区之下）
span_rows = max(kv_bytes // (2 * kv_layers * per_row_bytes), 1)
kv_row = max(span_rows // page * page, page * 2)
```

并且把不变量写进 `miniinfer/kvcache/unified_pool.py`（构造时直接拒绝）：

```python
if self.kv_span_bytes > self.state_start:
    raise ValueError("KV 视图跨度越过状态区起点：两者会在同一条缓冲区里地址重叠")
```

**关于"让位"（已删除）**：早期还实现过一条"KV 缺页 → 回收空闲状态槽 → 扩容 KV"的路径
（`KVCacheManager.set_reclaim_hook` + `LLMEngine._unified_reclaim_kv`）。在修正后的几何下它
**无法成立**：KV 跨度必须 ≤ 边界，边界上移腾出的字节不能直接给 KV——除非按新跨度重切全部
KV 视图、重建 flashinfer 封装并失效图。该路径连同 `StatePool.reclaim_tail_slots` /
`PagedTokenAllocator.grow_capacity` 一并删除（避免留一个看起来能用、实际会越界的功能）；
KV 不足时仍走原有的"淘汰前缀"回退。要做真正的两端互借，需要页式（page-major）KV 布局
或运行时重切 —— 见 §6 教训最后一条。

## 5. 验证

| 项目 | 结果 |
| --- | --- |
| 上述最小复现（统一池） | `[64700, 198, 262, 348, 256, 31819, 25, 10776]`，与独立池逐位一致 |
| `tests/unittests/test_qwen35_engine_e2e.py`（统一池开启） | **6 passed**（修复前 1 failed / 5 passed） |
| `tests/unittests/test_unified_pool.py` | **8 passed**（含新增"跨度用满不得扩容"断言） |
| KV 容量 | 82726 → 82704 token（跨度变小只影响声明尺寸，容量几乎不变） |
| 前缀命中长度 | 48，与独立池一致 |

性能不受影响：

- 单引擎 cache_off 探针（交错两轮）：修复后统一池 113.1 / 109.9 tok/s、独立池 109.4 / 109.4；
  无留白对照仍是 31.1 / 18.0（那是"预算留白"那条修复负责的，与本缺陷无关）。
- 端到端 bench（8 会话 × 3 轮，交错两轮，跑前 `nvidia-smi` 门禁）：

  | 轮次 | 配置 | cache_on tok/s | 命中率 | 后续轮 TTFT | 后续轮 decode | cache_off tok/s |
  | --- | --- | --- | --- | --- | --- | --- |
  | 1 | 统一池（现默认） | 181.4 | 0.602 | 354 ms | 45.4 | 116.2 |
  | 1 | 独立池 | 181.4 | 0.602 | 345 ms | 45.0 | 117.0 |
  | 2 | 统一池（现默认） | 181.2 | 0.602 | 354 ms | 45.5 | 113.5 |
  | 2 | 独立池 | 179.5 | 0.602 | 364 ms | 44.8 | 115.7 |

  逐项在噪声内 ⇒ 统一池**默认开启**（`MINIINFER_UNIFIED_POOL=0` 可退回两个独立池）。

回归保护：`UnifiedMemoryPool` 构造期拒绝"跨度越过状态区起点"（新增单测），
`tests/unittests/test_qwen35_engine_e2e.py::test_prefix_reuse_matches_hf` 在默认（统一池）
配置下就是这个缺陷的端到端回归测试——修复前必失败、修复后必通过。

## 6. 教训

- **"声明跨度"必须与服务端容量同源**：容量算得对（`kv_bytes // bytes_per_token`）不代表
  张量切片都安全——分层排布时是**最后几层切片的位置**决定安全边界。
- **静默算错胜过报错**：这次没有任何异常/警告，只有 NaN 与 token 0。现在把它变成构造期的
  `ValueError`。
- **排查工具本身要对称**：只查 `isnan` 会漏掉 `inf`；把 hook 挂在"层"上会漏掉直接调用子模块
  的路径（pooled decode）；`swap 状态池"看起来修好了"其实是地址变了导致重叠落在无害区域——
  判别实验要配合内存映射这类**直接证据**才能定案。
- 与"预算留白"那条修复合起来看：统一池的两个坑都不是"统一池本身慢/不安全"，而是
  **同一条缓冲区里两套布局的边界假设**没有写成代码里的不变量。
