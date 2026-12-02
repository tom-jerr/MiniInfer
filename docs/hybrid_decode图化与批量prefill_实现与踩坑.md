---
title: hybrid decode 图化与批量 prefill：实现记录与踩坑
created: 2026-10-03
tags:
  - LLMInference
  - CUDA
  - Debugging
description: 把 Qwen3.5（gated DeltaNet）hybrid 的 decode 整段进 CUDA Graph、prefill 的逐序列卷积合并成一次带前缀的 depthwise 卷积，并冲 llama.cpp 16-bit 对拍线的全过程：每一步的 A/B 数字、五个真正踩到的坑（状态池行继承、假回放、wrapper 混用、静态 buffer 视图、profiler 放大）以及判断瓶颈的方法论。
---

# hybrid decode 图化与批量 prefill：实现记录与踩坑

本文只记**做过的事、量到的数、踩到的坑**。设计口径见
[对齐 SGLang：hybrid radix、CUDA Graph 与 Rust 默认前端](SGLang对齐_hybrid_radix与图化_Rust默认前端.md)。

## 0. 结果速览（同窗口背靠背 A/B，8 会话 × 3 轮 × 32 token，agent 多轮 bench）

| 配置 | cache_on out tok/s | cache_off out tok/s | decode 步时 p50 | TTFT 后续轮 |
| --- | --- | --- | --- | --- |
| 起点（本轮前） | 97.7 | 74.6 | 34.6 ms | 777 ms |
| + 池化 active 状态池（G3） | 90.3 ※ | 70.0 ※ | 32.7 ms | 828 ms |
| + decode 整段 CUDA Graph（G5） | **127.6** | **90.0** | **13.4 ms** | 758 ms |
| + prefill 合并卷积 | **169.8**（3 次：170.3/157.4/169.8） | **98.5**（94.2/100.8/98.5） | ~13.9 ms | **364–388 ms** |
| llama.cpp（16-bit 权重 + f16 KV，同 bench） | 179.1 | 123.1 | ~19.8 ms | 98 ms |

※ 池化那一行是另一次同窗口对照（同窗口对比组是 88.9 → 90.3 / 66.6 → 70.0）；本机 GPU 漂移 ±12%，
**表格里跨窗口的数字不可直接比较**，只认每对背靠背。

⇒ 与 llama.cpp 的差距：cache_on **1.05×**（169.8 vs 179.1）、cache_off **1.25×**、wall 4.5 s vs 4.29 s。

## 1. 瓶颈判定：先证明是主机受限，再动手

三种方法互相印证（**不要用 profiler 的 stage 时间下结论**，见坑 ⑥）：

| 方法 | 结果 |
| --- | --- |
| `torch.cuda.utilization()` 采样（未挂 profiler） | p50 38%、p90 55% |
| CUDA-only profiler：设备 kernel 求和 vs 步时 | 11.8 ms vs 50 ms（GPU busy 23%） |
| 修完之后的端到端证据 | 步时 34.6 → 13.4 ms（只改了执行方式，设备工作量不变） |

设备侧分项（CUDA-only，每步）：gemm 7.9 ms（cutlass bf16，0.8B 权重 1.6 GB ÷ ~150 GB/s 就是这个量级）、
other 3.2、FLA delta rule 0.6、norm 0.03。⇒ 设备侧已经没有便宜可捡，**唯一方向是把逐层 Python + ~1146 次
launch 换成一次图 replay**。

## 2. 实现

### 2.1 按槽位的 active 状态池（G3）

- 每层 `recurrent [slots+1, Hv, Dk, Dv]`、`conv [slots+1, C, k]`；槽位 = `req_pool_index`。
  `Qwen35Cache` 里的两个状态张量只是池行视图；`_bind_cache_to_pool()` 在请求拿到槽位时绑定，
  `_store_conv_state/_store_recurrent_state` 对池化张量走 `copy_`（**不重新绑定**，否则地址就不稳了）。
- **多留一个哨兵槽**：图 padding 的槽位指向它。padding 的 delta-rule 更新会写进哨兵，
  绝不能落在真实请求的槽位上（两份状态叠加 = 静默算错）。
- 前向只吃 `forward_batch.req_pool_indices` 张量：conv 用 `conv_pool.index_select/index_copy_`，
  recurrent 用 `rec_pool.index_select/index_copy_`，全程张量操作 ⇒ 可捕获。
- 开关：`MINIINFER_HYBRID_POOLED_DECODE=0` 回退。

### 2.2 hybrid decode 整段图（G5）

`miniinfer/engine/hybrid_decode_graph.py`，与 dense 的 `CudaGraphRunner` 同构：

1. 每个 batch size（1,2,4,…）一组静态 buffer：`input_ids/positions/out_cache_loc/req_pool_indices`
   + flashinfer 图 metadata 需要的 `block_table/cache_seqlens` + 输出 `output_logits`。
2. `attn_backend.init_cuda_graph_metadata(...)` 建 `use_cuda_graph=True` 的 decode wrapper。
3. 捕获对象是 `Qwen35ForCausalLMWithState.forward_decode_graph`（池化前向 + lm_head）——
   图内**不允许** `.item()/.tolist()`、按请求的 Python 分支；快照与 `seq_len` 记账留在 replay 之后的主机侧。
4. replay：拷静态输入 → 用 `max_seq_len`（CPU 侧，避免 `.item()` 同步）更新 attention metadata →
   `graph.replay()` → `output_logits[:bs].clone()`。

接线：`ModelRunner._init_hybrid_decode_graph()`（`enforce_eager=False` 且池已装配时捕获），
`_forward_engine` 的 decode 分支优先走 `runner.replay()`，失败回落池化 eager。

### 2.3 prefill：一次带前缀的 depthwise 卷积

`forward_batched_extend` 原来对每个序列各做一次 `cat + F.conv1d + slice`。现在把整批拼成一个缓冲、
**一次卷积**、再切回来：

```
blocks = [ [前缀 blob] [段 blob] ] × N      前缀 blob：有状态 = conv_state(k)；新序列 = 全零(k)
joined = cat(blocks)                        # 段短于 k 时按老做法左补 k-1 个零
out    = causal_conv1d_fn(joined, w, silu)  # 一次 depthwise 卷积
pieces = split(out, [blob 长度])
每序列取段 blob 的最后 L 个输出；状态取**输入** blob 的最后 k 个
```

**为什么必须在块之间留前缀/零前缀**：拼接后第 i 块的卷积输出在块内下标 < k-1 处会看到第 i-1 块的
尾部。段首那 k-1 个输出我们**丢弃**，所以有状态的块之间天然隔离；但**新序列**没有前缀块时，
被看到的就是别的序列的数据 ⇒ 必须补一个全零前缀块（等价于 `causal_conv1d_fn` 自己的左侧补零）。

## 3. 踩坑记录（按发现顺序）

### 坑 ①：新请求继承了池行里的残存状态（最贵的一个）

- **症状**：图路径下 4 条请求里只有 1 条 token 流与 eager 一致，另外 3 条退化成同一串重复
  （`[220,15,25,220,15,25,…]`）。
- **根因**：池化后 `_state_for` 复用了上一个请求/图捕获 warmup 写过的池行；而
  `_forward_engine` 的 extend 分支只在 `cache.seq_len != reuse_len` 时调 `reset()`，
  新 cache 的 `seq_len=0 == reuse_len` ⇒ **不会 reset**。
- **修法**：`_bind_cache_to_pool()` 绑定后立刻 `cache.reset()`（原地清零池行）。
- **教训**：把「运行态状态」从逐请求张量换成共享池之后，**「拿到槽位」与「状态为零」必须显式绑定**，
  不能依赖旧路径的 `is None` 判定。

### 坑 ②：假回放——图根本没跑，数字却像「图没收益」

- **症状**：`replay` 计时 0.07 ms（真回放是 ~1 ms），步时与 eager 一样。
- **根因**：`replay` 里 `forward_batch.native_block_table is None` 时**直接 return None**，
  而 Python scheduler 的 batch 恰好没有这个字段 ⇒ 每步都早退，走 eager。dense 跑器在这种情况下
  会自己用 `kv_cache_mgr.get_page_table()` 建页表。
- **修法**：照 dense 跑器自建页表；并加 `skips` 计数（`no_bucket` / `no_cpu_seq_lens` 等），
  **早退必须有可见理由**。
- **教训**：任何「命中就用、否则回落」的加速路径都要能回答「这一步到底命中了吗」。

### 坑 ③：图与回落 eager 混用同一个 `use_cuda_graph=True` wrapper

- flashinfer 的 cg wrapper 在 `use_cuda_graph=True` 下固定 batch size，且其内部 buffer/plan 只允许
  图路径碰。dense 路径从不混用（图开着就不会走 eager decode），所以这个约束一直没暴露。
- **修法**：`init_cuda_graph_metadata` 给 metadata 打 `graph_bs` 标记，`forward_decode` 只有
  当前 metadata 属于该 batch size 的图时才用 cg wrapper，否则用普通 `decode_wrapper`。

### 坑 ④：返回的 logits 是静态 buffer 的视图

`output_logits[:bs]` 是视图；overlap 或下一步 replay 会覆盖它。dense 跑器一直是 `.clone()`，
抄的时候漏了。**修法**：`.clone()`。

### 坑 ⑤：图内 batch 的 `seq_lens` 指向静态 buffer，replay 必须填

捕获时 `ForwardBatch.seq_lens` 绑的是静态 `seq_lens_int64`；replay 只填 `cache_seqlens`
（flashinfer 用的那份）而忘了它 ⇒ 模型侧读到捕获期的 stale 值。**修法**：两份都填。

### 坑 ⑥：profiler 的 stage 时间会把热点放大 40 倍，导致误判方向

- 同一段代码：`record_function("model::attention.core")` 在 torch profiler 下报 **128.7 ms / 18 次
  （7.2 ms/次）**，去掉 profiler 直接计时是 **0.15–0.2 ms/次**。
- **教训**：瓶颈判定只用 (a) 未挂 profiler 的端到端步时、(b) GPU 利用率采样、(c) 端到端 A/B；
  profiler 只用来做**相对排序**，且要意识到它会给每个被标注的区间加固定开销。

### 坑 ⑦：本机漂移 ±12%，跨窗口比较会得出错误结论

同一个「非池化」配置，今天 13:5x 测 101.9 tok/s、17:xx 测 88.9 tok/s。**所有性能结论只认同窗口
背靠背 A/B**；本文表格里每行都注明是同一对。

### 坑 ⑧：prefill breakable graph 的显存（上一轮的坑，仍然有效）

每个捕获桶的激活常驻 0.6–1.6 GB（0.6B 模型、CuTe GEMM 路径）。默认桶阶梯会把 8 GB 卡吃光，
于是**回落到 eager 的那些步**每步重新分配 ⇒ 同一 20 题从 6.7 s 劣化到 105 s。现在
`piecewise_cuda_graph.py` 在每桶捕获前检查可用显存下限并在不足时跳过剩余桶（有日志）。

## 4. 当前差距与下一步

| 指标 | 我们（中位） | llama.cpp 16-bit | 差距 |
| --- | --- | --- | --- |
| cache_on out tok/s | 169.8 | 179.1 | 1.05× |
| cache_off out tok/s | 98.5 | 123.1 | 1.25× |
| wall（cache_on） | 4.5 s | 4.29 s | 1.05× |
| TTFT 后续轮 | 371 ms | 98 ms | 3.8× |
| decode 步时（8 会话） | ~13.9 ms | ~19.8 ms | **我们更快** |

下一步（按杠杆）：

1. **cache_off 的 prefill 吞吐**（98.5 vs 123.1）：extend 一轮 ~620 ms 里设备 ~260 ms、
   其余是主机/空转。已排除的：attention 后端调用（0.2 ms/次）、合并卷积（省 ~1.7 ms/轮 device）。
   还没做的：`forward_batched_extend` 里 8 次 `linear()`/层 的 Python 包装开销、
   逐序列状态 gather/scatter（可像 decode 一样改成池化下标形式）、以及 FLA chunk 的小形状效率。
2. **TTFT 后续轮**（371 vs 98 ms）：前缀命中后的 extend 仍走 `_linear_attn_batched_extend` 逐层 Python；
   图化 prefill（piecewise BCG 覆盖 hybrid）是终局方案，但需要 `forward_batched_extend` 也可捕获
   （cu_seqlens 与 per-request 长度目前是 Python 列表 ⇒ 要变成静态张量）。
3. **overlap**：hybrid + `--enable-overlap` 实测无收益（159.7 vs 169.8，噪声内），暂不启用。

## 5. 复现命令

```bash
# 瓶颈判定（未挂 profiler 的利用率采样）
python /tmp/util_probe.py 8

# decode 图 vs eager：逐 token 一致 + 步时（探针见正文；两者同一进程外背靠背）
MINIINFER_HYBRID_DECODE_CG=0 python /tmp/hybrid_graph_probe.py   # eager
MINIINFER_HYBRID_DECODE_CG=1 python /tmp/hybrid_graph_probe.py   # graph

# agent 多轮对拍（同窗口背靠背；llama.cpp 侧见 results/llama_cpp_*）
MINIINFER_GEMM_BACKEND=int8 python benchmark/bench_agent_multiturn.py \
    --model /home/lzy/models/qwen3.5-0.8B --sessions 8 --turns 3 --max-new 32 --max-seqs 8 --cuda-graph

# 回归
pytest -q -s tests/unittests/test_qwen35_engine_e2e.py
```

## 6. 算子级优化与 SGLang `UnifiedKVPool`/`UnifiedRadixCache` 对齐状态（第三轮）

### 6.1 融合 DeltaNet 投影：4 次 GEMM → 1 次

`Qwen35GatedDeltaNet` 原先有 `in_proj_qkv / in_proj_z / in_proj_b / in_proj_a` 四个 `nn.Linear`，
每层每步 4 次 GEMM。现在合并成一个 `in_proj_fused`（输出维 = `conv_dim + value_dim + 2·Hv`），
加载时按 HF 的四份权重的顺序切片拷入，前向一次 GEMM 后 `torch.split` 回四份
（`_in_proj_split`）。int8 权重路径不受影响（`quantize_weight_in_place_` 遍历 `nn.Linear`，
融合后的权重同样是 `nn.Linear`，显存不翻倍）。

**效果（同窗口背靠背，agent 多轮 bench）**：cache_on 169.8 → **179.2/181.4**、cache_off 98.5 →
**116.2/116.9**、TTFT 后续轮 371 → 349 ms。**cache_off +18%** 是这一轮最大的一笔——
prefill 从「每层 4 个 GEMM + 4 次 Python 包装」压到 1 次。

### 6.2 extend 的状态访问改池化下标

`forward_batched_extend` 原来按 `seq_slices` 里的请求对象逐序列 gather/scatter 状态（2N 次
Python 拷贝）。现在与 decode 一致改成池化下标：`conv_pool.index_select/index_copy_` +
`rec_pool.index_select/index_copy_`，2N → 2 次 index 操作。**池行在绑定时已清零**，
所以「新序列 = 零前缀」自动成立，不再需要 `_conv_zero_prefix` 特例分支（保留为无池回退）。
效果：cache_off 117.2/117.5（+0.5%），主要价值是与 decode 共用同一套状态寻址语义。

### 6.3 与 SGLang 统一池的对齐状态

按 SGLang 提交 `5916999` 的口径（`UnifiedKVPool` 统一显存、`UnifiedRadixCache` 统一前缀/生命周期，
两种数据各自形状、只共享预算并挂同一棵树）：

| 语义 | 我们当前 | 状态 |
| --- | --- | --- |
| 同一棵 radix 同时挂 Full 页与状态槽，命中终点要求**组件合意** | `snapshot_id`/`state_boundary` + `min(页命中, 状态边界)` | ✅ 已有（`radix_cache.py`、`state_pool.py`） |
| 状态 CoW（命中后各请求持有自己的槽位） | 命中后把快照拷进请求自己的 active 池行 | ✅ 已有 |
| 检查点插入/请求结束交接/重复前缀释放 | `_capture_state_snapshot` + `attach_snapshot` + radix 插入 | ✅ 已有（粒度只按 page） |
| Full 与状态各自的淘汰计数/策略；**内部节点可只淘汰状态保留页** | 单池 LRU + 节点引用计数 | ⚠️ 缺（只能整体淘汰） |
| `full_kv_hit_length` 与可复用长度**分开记账** | `prefill_page_hit_lens` / `prefill_state_hit_lens` 分开统计，但**没有 branching 回填** | ⚠️ 缺 `mamba_branching_seqlen` 等价物 |
| **统一字节预算**：一个缓冲区、两端分配器、虚拟↔物理映射 | KV 与状态池各自独立预算（KV 按 `gpu_memory_utilization`，状态池按 `MINIINFER_HYBRID_STATE_SLOTS`） | ❌ 未做（容量轴，非速度轴） |
| 主机层（HiCache） | 无 | ❌ 未做 |

**判断**：统一池解决的是**容量**（状态槽与 Full 页互相借用，避免一侧满另一侧空），
而当前与 llama.cpp 的差距在**吞吐**（cache_off 4.9%、TTFT 后续轮 3.5×），所以本轮先把算子/主机
开销压下去；统一池按上表顺序补（先 per-component 淘汰与 branching 回填——它们不改内存布局，
收益是命中率与容量；再做单缓冲区 + 虚拟映射）。

### 6.4 与 llama.cpp 16-bit 的当前对拍（同窗口背靠背）

| 指标 | 我们（两次/三次中位） | llama.cpp 16-bit | 比值 |
| --- | --- | --- | --- |
| cache_on out tok/s | **181.1** | 179.1 | **1.011×（已超）** |
| cache_off out tok/s | 117.4 | 123.1 | 1.049× |
| wall (cache_on) | **4.24 s** | 4.29 s | **1.012×（更快）** |
| TTFT 后续轮 | 348 ms | 98 ms | 3.6× |

剩余两处差距的原因与下一步：
- **cache_off 4.9%**：prefill 从头算时设备侧以 GEMM 为主（一轮 8×660 token：gemm ≈161 ms 于
  bf16 张量核上已接近本机峰值）。要再快只有换更宽的数据类型：**W8A8 的 prefill GEMM** 目前不存在
  （`int8` 后端只有 decode 用的 W8A16 GEMV，prefill 回落 fp16）。这是内核工作，不是调度工作。
- **TTFT 后续轮 3.6×**：这是**一个请求在前缀命中后到首 token**的时间，含调度（`_get_new_batch_prefill`）、
  快照装载（18 层 × 2 张量 × copy）与该请求的 extend（~900 token × 18 层）。要压下去需要：
  (a) 把 hybrid 的 prefill 也进 piecewise breakable graph（前提：`cu_seqlens` 与逐请求长度变成静态张量）；
  (b) 快照装载改「登记 + forward 流内拷贝」（见设计文档 §3.1 M4）。

## 7. 缓存系统：按组件淘汰、branching 回填、L1/L2 分层与代价模型（第四轮）

### 7.1 按组件淘汰（只丢状态、保留页）

`RadixCache.drop_one_state()`：挑「带快照、`lock_ref == 0`、最久未访问」的节点，
`state_pool.release` 它的快照、把 `snapshot_id` 清空——**`value`（Full KV 页）不动**。
此后该位置不再是 hybrid 命中终点，`state_boundary_candidates` 自然向上回退到更浅的有效边界
（与 SGLang「内部节点可以只淘汰 Mamba 状态而保留 Full KV」同语义）。
池满时的减压顺序是 **spill 到 L2 > 按组件淘汰**（`relieve_state_pressure`），
`StatePool.allocate()` 在所有槽位都被钉住时回调它；连一个可腾的都没有就**如实返回 None**
（"honest out-of-slots"），而不是悄悄丢掉别的请求正在用的状态。

### 7.2 branching 回填（SGLang 的 `mamba_branching_seqlen`）

页命中比状态边界更深的那一段，就是「将来在这里补一份状态就能多复用」的分叉深度：
`KV manager` 记到 `req.state_branching_len`；请求跑到该深度时**一定**留一份快照
（不受 `MINIINFER_HYBRID_SNAPSHOT_STRIDE_PAGES` 网格限制），且这份快照在
`MINIFER_HYBRID_SNAPSHOT_KEEP` 的裁剪里是**粘性的**（它是下一次吃更深命中的唯一依据）。
实测可见：命中 `page_hit=176 / state_hit=0` 时 `branching=176`（§7.5 的探针输出）。

### 7.3 L1/L2 分层 + 带宽代价模型

- **L1**：设备 `StatePool`（原有）。
- **L2**：`StateHostPool`——pinned 主机 DRAM 槽，每槽存全部 linear 层的一份状态；
  用 **uint8 字节缓冲**做 D2H/H2D，对 fp32/fp16/bf16/fp8 一视同仁（也不依赖 pinned 分配器认识 fp8）。
  开法：`MINIINFER_HYBRID_HOST_STATE_SLOTS=N`（默认 0）。所有权规则与 L1 相同：
  节点持引用（`host_snapshot_id`），被引用就不能被复用；spill 是**所有权转移**
  （设备池 release + 主机池 acquire——本轮在这里抓到一个真 bug：只做了前者，槽位会被二次分配）。
- **L3（设计）**：本地 SSD 层，接口与 L2 相同（`spill/restore` 换成文件 + 句柄），
  参与同一代价模型，额外加 SSD 读带宽与写放大；未实现。
- **代价模型**（`miniinfer/kvcache/prefetch.py`）：拉取时间 `bytes / bandwidth` vs
  重算时间 `tokens / prefill_tokens_per_s`，只有前者更便宜才拉。
  状态快照的字节数与深度无关 ⇒ 判据是「拉一次 vs 重算 (deep_len − device_len) 个 token」，
  并给出 `min_saved_tokens`（这份数据至少要省多少 token 才值得拉）便于日志解释；
  KV 页按 token 计价 ⇒ `best_prefetch_tokens()` 给出「预取到多深仍然划算」的深度上限
  （`bytes_per_token/bandwidth < 1/prefill_tokens_per_s` 时等于可用深度，否则一个 token 都不拉）。
  命中路径里的落点：`prefix_for_waiting_req` 发现「最深边界只在 L2」时问模型要不要拉，
  不划算就退到 `device_only` 边界重算（并把原因写进 debug 日志）。

### 7.4 本轮抓到的两个真 bug（都不是新功能本身）

1. **host 槽所有权只做了一半**：`spill_one_state` 做了 `pool.release` 却漏了 `host.acquire`
   ⇒ 主机槽 refcount 为 0、会被二次分配（单测 `test_pressure_spills_to_host_before_dropping_state` 抓到）。
2. **混合命中批里 `torch.cat` 混设备**（既有 bug，非本轮引入）：`prepare_for_extend` /
   `prepare_for_mixed` 用 CPU 占位符表示「没有前缀」，而真实切片在 CUDA ⇒ 一个批里同时有
   命中与未命中时直接报 `Expected all tensors to be on the same device`。
   修法：占位符与真实切片同设备（`device=self.device`）。

另外 `llm_engine` 里新增的 `os.environ` 读取缺模块级 `import os`（探针立刻抓到 NameError）——
**新增 env 读取一定要跑一次真实引擎**。

### 7.5 验证与尚未触发的路径

- 单测：`test_state_pool.py` 12 项（含 L2 round-trip、引用计数、int8/`none` 两种存储）、
  `test_radix_state_boundary.py` 12 项（含按组件淘汰、spill>drop 顺序、honest out-of-slots、
  host 句柄在 insert/split 后仍然有效）——**24/24 通过**。
- 引擎级：`MINIINFER_HYBRID_STATE_SLOTS=1 MINIINFER_HYBRID_HOST_STATE_SLOTS=8` 跑三轮互不相同的
  prompt，实测 **host_spills=2、按组件淘汰=0**（全部靠 spill 减压），树里带 host 句柄的节点
  形如 `{"end":192,"host":7}`（spill 日志）。
- **尚未在引擎里触发的路径**：L2 → 设备的 *restore*（拉回）。条件是「某次命中的最深边界
  **恰好**是只剩 L2 的那个节点」；上面探针里共享前缀的边界（176）与 spill 到的深度（192）错开，
  所以匹配根本没看到 L2 边界。组件级已验证（round-trip 单测 + `state_boundary_candidates`
  返回 `(176, None, 3)`），引擎级需要造一条「共享前缀的页边界状态在 turn 0 落盘、被 spill、
  turn 2 再命中同一前缀」的用例；这是下一步第一件事。
- 顺带记录：`state_drops` 计数原本把「靠 spill 腾出」也算进去了，已改名 `pressure_reliefs`
  （真正的丢状态数量看 `radix.state_evictions`）。

### 7.6 仍未做（按用户给的顺序）

| 项 | 状态 |
| --- | --- |
| 按组件淘汰 | ✅ 本轮（spill > drop；honest out-of-slots） |
| branching 回填 | ✅ 本轮（`state_branching_len` + 粘性快照） |
| L2 主机层 | ✅ 本轮（pinned 状态槽 + spill/restore + 代价模型；引擎级 restore 待用例） |
| L3 SSD 层 | ❌ 设计已定，接口同 L2 |
| 统一字节预算（单缓冲 + 两端分配器 + 虚拟↔物理映射） | ❌ 未做。当前仍是「KV 与状态池各自独立预算」，容量不会互借 |
| per-component 淘汰 **计数/策略**（SGLang 的 per-component LRU + 优先级级联） | ⚠️ 部分：有 spill/drop 两档，没有按组件的独立 LRU 列表与优先级 |

## 8. L2 restore 打通、per-component 优先级（第五轮）

### 8.1 引擎级 restore：触发条件与收益

**触发条件**（上一轮没打通的四个必要条件，缺一不可）：

1. 命中的边界落在**页网格**上（`page_size` 对齐）；
2. turn0 在那条边界上**落了盘**，而且这份快照**没被 `SNAPSHOT_KEEP` 裁掉**
   （默认 2 ⇒ 多跑几步就把它挤掉；用例里给 8）；
3. 它被 **spill 到 L2**（设备池要有压力，或像用例那样显式 `spill_one_state()`）；
4. 之后有**同前缀**请求命中该边界（匹配必须正好走到那个节点）。

**用例**：`tests/unittests/test_qwen35_host_tier.py`（建议单独跑；显存不足时优雅 skip）。
流程：turn0 页对齐前缀 → `tree.spill_one_state()`（此刻只有它带设备状态，受害者唯一）
→ turn2 同前缀命中 ⇒ 断言 `state_host_snapshot 非空`、`state_hit == page_hit`、
`host.restores == before + 1`。

**收益量化**（1200-token 前缀，同窗口背靠背；`state_slots`/`host_slots` 为环境变量）：

| 配置 | 设备槽 | 主机槽 | spills | restores | 按组件淘汰 | turn2 复用 | turn2 TTFT |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 大 L1 池（基线） | 8 | 0 | 0 | 0 | 0 | 1200/1200 | 186.9 ms |
| **小池 + L2** | 1 | 8 | 2 | **1** | 0 | **1200/1200** | **130.1 ms** |
| 小池无 L2 | 1 | 0 | 0 | 0 | **1** | **0/1200** | 214.5 / 244.9 ms（两次） |

⇒ 设备池不足时，**L2 把状态复用率从 0 拉到 100%**，turn-2 TTFT **−40~47%**。
（基线那一行是三次中的第一次，含冷启动，别当精确对照；结论只看「有 L2 vs 无 L2」这对
背靠背，而且无 L2 那档跑了两次都在 215–245 ms。）

### 8.2 per-component 独立 LRU / 优先级

- 节点新增 `hit_count`（`match_prefix` 时沿匹配路径累加）：命中次数多的前缀状态更值钱。
- 两层的受害者选择统一用 `(hit_count 升序, last_access_time 升序)`：**命中少 + 更久未访问的先丢**。
- **三级减压**（损失从低到高）：① spill 到 L2；② 主机层满时丢**最低优先级的主机副本**
  腾出主机空间再 spill；③ 主机层没有可丢的，才真正丢**设备**状态。
  **Full KV 页与页 LRU 全程不动** —— 这就是「per-component」。
- 新 API：`evict_states(count)`（只淘汰状态，供联合预算用）、`state_lru_snapshot()`
  （两层各自按优先级排序，便于观测/测试）、计数 `host_state_drops` / `state_evictions`。
- 单测覆盖：优先级压过纯 LRU（命中多的留下）、级联顺序（先丢主机副本、设备状态最后才丢、
  页始终保留）。旧的「主机满就不该再 spill」断言随级联升级为「先丢低优先级主机副本再 spill」。

### 8.3 测试基础设施踩坑

- **一个 pytest 进程里两个 0.8B 引擎在 8GB 卡上会互抢显存**：引擎最重的用例拆到单独文件
  （`test_qwen35_host_tier.py`）并在显存不足时 `skip`；同文件里的 fixture 预算从 0.4 提到 0.5
  （桌面占 1GB 时 0.4 连权重都塞不下）。
- **引擎级用例要确定性**：靠「用别的请求施压、指望受害者正好是目标节点」不可靠——
  受害者由优先级决定，策略一改就飘。做法是显式 `spill_one_state()` 造前置状态，
  把「选择策略」交给 radix 单测，引擎用例只验「L2 → 设备」这条集成路径。

### 8.4 统一池（第三步）——已实现的部分

- **`miniinfer/kvcache/unified_pool.py`**：一条 `uint8` 缓冲区。KV 张量按**最大尺寸**切在低端，
  真正可变的是**容量边界** `state_start`（只有地址低于它的页会发给分配器）⇒ 张量不重建、
  地址稳定、**CUDA Graph 不受影响**；状态区在高端，可用
  状态槽**自右向左**锚定：`slot i` 地址 = `total − (i+1)·slot_bytes`，只取决于
  `(total, slot_bytes, 槽号)` ⇒ 在动态边界 `state_start` 一侧回收槽时不搬数据、不重切视图、
  CUDA Graph 地址不失效。KV 张量**声明跨度必须 ≤ 边界**（构造期硬校验）。
- **KV 布局默认改为页主序**（`MINIINFER_KV_LAYOUT=page_major|layer_major`）：一个 token 的 2L 行连续
  （层在 token 内交织）⇒ 一页 = `ps·2L·row_bytes` 的紧凑 envelope、可整页搬迁，已用字节从左端紧凑
  增长。`store_kv_cache` 的目标块步长改为从张量 `stride(0)` 推导（`CheckContiguous` → `CheckRowsContiguous`；
  CuTe 快路径只在目标紧凑时启用），flashinfer 按 stride 寻址（实测 token 逐位一致）。详见
  `docs/统一池_分配管理_KV分页与状态槽.md` §5 Step 2。
- **`plan_unified_split()`**：一份预算两端分配——先满足 KV 下限，再把状态槽给到目标个数，
  其余字节**全部给 KV**（不再是两个各自拍脑袋的预算）。实测 0.8B / 8GB：
  `total=3.77GB -> KV span 3.77GB（初始容量 322,656 tok）+ 状态 4 槽 x 18.8MB`。
- **接线**（`MINIINFER_UNIFIED_POOL=1`，默认关）：`MHAKVCacheStorage(kv_views=…)` 与
  `StatePool(views=…)` 接受外部视图；引擎统一规划后**跳过** `calc_max_total_tokens` 的二次估算
  （预算已一次性分配完，再估只会算出 0）。
- **验证**：`tests/unittests/test_unified_pool.py`（单缓冲 + 视图不重叠、**对向布局与边界移动**、
  槽号/跨度校验、联合预算、KV 页映射与搬迁）；
  引擎级：统一池 vs 独立池**逐请求 token 完全一致**，decode 步时 p50 13.13 → 13.25 ms（噪声内）。
- **之前记录的「统一池慢 ~20%」是真实存在的，不是测量噪声**（前一轮把它归给机器漂移是错的：
  噪声确实很大，但它掩盖了一个可复现的 3.3× 退化）。根因是**预算没有留白**：统一池此前吃掉
  `available`（`= gpu_util*total - used`）的 **100%**，而独立池走 `calc_max_total_tokens`，
  那里有 `reserved_ratio=0.20` 的留白。少了这 20%，prefill 的临时缓冲（conv-join 的
  `torch.cat` 输出、int8 GEMM 输出、激活）只能往已经排满的 arena 里挤，进程由此贴住物理上限，
  WSL2/Windows 驱动开始迁移页面——**先碰这些新缓冲的内核就慢一个量级**（cache_off 半场，
  同一份工作、同一构建）：

  | 指标 | 独立池 | 统一池（无留白） |
  | --- | --- | --- |
  | `aten::cat`（conv-join，639 次调用） | 281 ms | **9573 ms** |
  | 其中 `CatArrayBatchedCopy`（1998 次） | 未进前列 | **9564 ms** |
  | cat 有效带宽 | 56 GB/s | **1.7 GB/s**（≈ PCIe / 换页量级） |
  | `W8A8Kernel`（684 次） | 621 ms | **5486 ms** |
  | `DequantGemmKernel`（12479 次，decode 稳态） | 1475 ms | 1494 ms（不变） |
  | 调用点 / 形状 / 元素总数 | 逐位相同 | 逐位相同 |

  调用点、形状、元素总量逐位相同而 decode 稳态内核不变 ⇒ 不是代码路径或算法差异，是内存驻留：
  显存采样里慢的那次 p50 7713 MiB、峰值 7943 MiB（8 GB 卡），快的那次 p50 6269–7025 MiB；
  同一个「灾难模式」也能打到独立池（采样那轮独立池 13.6 tok/s、TTFT 27.8 s）。

- **修复**：统一池按同一口径留白（`MINIINFER_UNIFIED_RESERVED_RATIO`，默认 0.20），并把预算按
  4096 字节向下对齐。对齐不是小事：`available × 0.8` 会让 `state_start = total - state_bytes`
  不再是 4 的倍数，fp32 状态视图直接抛 `storage_offset must be divisible by 4`，统一池**静默
  回退**成独立池（现在 `UnifiedMemoryPool` 显式校验 16 字节对齐、视图偏移按 dtype 对齐，不靠运气）。
  修复后（单引擎 cache_off 探针，交错两轮，跑前 `nvidia-smi` 门禁等显存归还）：

  | 配置 | r1 | r2 | 池 / KV 容量 |
  | --- | --- | --- | --- |
  | 独立池（默认路径） | 108.9 | 109.1 | 4.9 GB / 305 760 tok |
  | 统一池 `reserved_ratio=0`（修复前） | **34.0** | **31.3** | 4.52 GB / 382 506 tok |
  | 统一池 `reserved_ratio=0.20`（修复后） | **110.0** | **109.4** | 3.62 GB / 303 432 tok |

  代价是开局容量：留白后统一池的 KV 容量与独立池持平（303k vs 306k tokens）。两端运行时互借
  （把状态字节让给 KV）在当前层序 KV 布局下不成立，见 §8.5。

- **测量教训（这台机器）**：背靠背 A/B 不可信，且两种偏置都系统性偏袒「先跑的那个」：
  (1) WSL2/Windows 回收上一个进程的显存有秒级延迟——同一份日志里 `Available for KV Cache`
  在 11 秒内 4.52GB → 0.44GB → 2.40GB → 0.05GB 跳变，出现过只规划出 1824 / 3296 token 的废池，
  而 bench 的**第二个引擎（cache_off 半场）**正撞在这个窗口上；(2) 建池时 `available` 多大，
  决定这次运行离显存天花板多近，同一配置两次运行可差 3–6×。所以：先门禁等显存归还再启动、
  交错多轮报中位数、并以设备侧（`torch.profiler` CUDA 活动）为准而非墙钟。

- **运维细节**：初始化失败时引擎会释放缓冲并回落独立池（`gc` + `empty_cache`，否则回退估算按
  `mem_get_info` 会看到 0 而直接起不来）；`MINIINFER_UNIFIED_POOL=1` 在 util 0.4/0.5 的共卡场景下
  仍可能只规划出很小的池——小 util 就别打开这个开关。

**这一步踩的三个坑**：

1. **行数必须按 `page_size` 对齐**：flashinfer 会把 KV buffer view 成
   `[num_pages, page_size, heads, head_dim]`，行数不整除直接 `shape '[-1, 16, 2, 256]' is invalid`。
2. **统一池占满预算后不能再二次估算 KV**：`calc_max_total_tokens` 按「剩余显存」算，必然算出 0。
3. **「声明 ≠ 分配」是错的（已证伪）**：早期以为"KV 张量声明得比容量大没关系，只要分配器
   不发那一部分页"。但 K/V 按层顺序排，跨度一大会让**最后几层切片的地址本身**落进状态区
   ——写快照就覆盖那几层 KV。现在 `UnifiedMemoryPool` 构造期硬校验「跨度 ≤ 状态区起点」。

### 8.5 统一池的几何（对向生长）与让位

- **几何**：Full KV 从缓冲区左端向右增长；状态槽**自右向左**锚定（`slot 0` 在最右端），
  中间的动态边界 `state_start = total − num_state_slots × slot_bytes`。槽地址只取决于
  `(total, slot_bytes, 槽号)` ⇒ 在边界侧回收槽时不搬数据、不重切视图、图地址不失效。
- **跨度约束**：KV 张量声明跨度必须 ≤ 边界（构造期硬校验）。K/V 按层顺序排（层 `i` 的 K 在
  `2i·per_kv`、V 在 `(2i+1)·per_kv`），跨度越界会让最后几层的切片落进状态区——写快照等于覆盖
  那几层 KV，前缀复用时 decode 读到 NaN（首 token 对、之后一直吐 token 0）。完整记录见
  `docs/统一池_前缀复用NaN_定位与修复.md`。
- **让位（已删除）**：早年的"KV 缺页 → 回收空闲状态槽 → 扩容 KV"
  （`KVCacheManager.set_reclaim_hook` + `LLMEngine._unified_reclaim_kv`）在修正后的几何下不成立：
  跨度必须 ≤ 边界，边界上移腾出的字节不能直接给 KV，除非重切全部 KV 视图并重建 flashinfer
  封装、失效图。该路径与配套的 `StatePool.reclaim_tail_slots`、`PagedTokenAllocator.grow_capacity`
  一并删除（不留"看起来能用、实际越界"的功能）；KV 不足仍走"淘汰前缀"回退。
- **真正的两端互借**：需要页式（page-major）KV 布局（每页含各层 K/V，已用字节从左侧紧凑增长），
  或运行时重切 KV 视图 + 重建后端。
- **KV 侧虚拟→物理**（保留）：`MHAKVCacheStorage.page_map`（默认 `None` = 恒等零开销）+
  `translate_pages/translate_locs/migrate_pages`；写入与读侧（flashinfer block table）都经翻译。
  `translate_locs` **保留负值**：`-1` 是 padding/null 标记，`-1 // page_size` 与
  `-1 % page_size` 会把 padding 翻成合法位置，注意力就不再 mask 它。

**前缀复用 NaN（已修复，开关已默认开启）**：曾出现"复用前缀后首 token 对、随后一直吐
token 0"。根因是统一池把 **KV 张量跨度按整段 `available` 切**，后面几层的 K/V 切片地址因此
落进高端状态区——写状态快照等于覆盖那几层 KV，decode 读到被覆盖/未初始化的 V ⇒ 最终 norm
输入 NaN ⇒ argmax 恒 0。修复：跨度按 KV 自己的预算 `kv_bytes` 切（必然 ≤ `state_start`），
并在 `UnifiedMemoryPool` 构造期硬校验"跨度不得越过状态区起点"。
修复后 `tests/unittests/test_qwen35_engine_e2e.py` 在统一池下 **6/6 通过**，端到端
bench（8 会话 × 3 轮）与独立池**逐项持平**（cache_on 181.4 vs 181.4 tok/s、命中率 0.602、
后续轮 TTFT 354 vs 345 ms）。完整复现/定位/修复记录见
`docs/统一池_前缀复用NaN_定位与修复.md`。

1. 单 `uint8` 缓冲区 + 两套 dtype/stride 视图：Full 页从低地址、状态槽从高地址生长，
   保留 slot 0 作哨兵；分配器保证已分配物理区间不重叠，容量可动态互借。
2. 上层（`req_to_token`、radix 节点）只存**虚拟 ID**；读写前经各自的 `virtual_to_physical` 翻译，
   页搬迁只改映射、不动树节点。
3. **搬迁前置栅栏**：搬迁前必须确认前向读写与 H2D/D2H 已完成（复用现有 `device_fence` 语义），
   否则会把「逻辑空闲」当「设备完成」。
4. **索引入口审计清单**（任何一处把虚拟 ID 当物理 ID 用都会静默算错）：
   attention（flashinfer paged KV 的 block_table）、GDN/线性注意力状态（state pool 的 slot 下标）、
   **CUDA Graph（图里冻的是地址：映射一变必须置图失效或重建 —— 最大风险点）**、
   主机传输（L2 的 host slot 与页搬迁的 pinned staging）、以及统计/`StepOutput` 里的下标口径。
5. 联合准入：admission 按「新增 Full 页字节 + 新增状态槽字节」记账；命中要锁住依赖的数据；
   组件淘汰后重新判断另一侧是否已有足够容量。
