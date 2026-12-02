# prefill / decode / chunked prefill 的 profile 与 offload、overlap 设计（2026-10-15）

本文是"**先测量、再设计**"的那一半：先给出生产路径三个阶段（prefill、decode、chunked prefill）
以及 overlap 的实测画像，再据此列出**已经实施**的优化与**仍未实施**的设计，并给出每一项的验收口径。
所有数字都来自本机实测（0.6B dense / 0.8B hybrid、RTX 4060 Laptop 8 GB、bf16），
复现命令写在每一节里；没有测量支撑的推论一律标为设计假设。

## 1. 工具与方法

新增 `benchmark/profile_phases.py`：驱动**生产** `LLMEngine`（`add_requests` + `step_overlap`），
每个阶段一份报告，包含

* wall、输出 token、steps、prefill/decode 步数、每步中位/p99；
* GPU busy/idle/utilisation 与最大的几个空闲窗口（`torch.profiler`），
  以及 `cudaStreamSynchronize` / `cudaMemcpyAsync` / `aten::item` 的每步计数；
* host 侧 `runner.forward`（发射）、`init_forward_metadata`（每步元数据打包）、`sample` 的耗时；
* 一次性编译成本（`Lazy Function Loading` / `cudaFuncSetAttribute`）的 **CPU 父调用链**，
  直接指出预热该覆盖哪个调用点；
* 引擎自己的 `hit_tokens`/`extend_tokens`，于是同一份报告里能同时看到 cache 命中列的变化。

历史工具 `benchmark/profile_rust_overlap.py` 仍然以**冻结的 Python 参考引擎**构建 runner，
因此它的数字不代表当前生产路径；两者用途不同，不要混用。

```bash
.venv/bin/python benchmark/profile_phases.py --phase prefill --requests 8 --prompt-len 512 --max-new 4
.venv/bin/python benchmark/profile_phases.py --phase decode  --requests 4 --prompt-len 64  --max-new 96 --cuda-graph
.venv/bin/python benchmark/profile_phases.py --phase chunked --requests 8 --prompt-len 1024 --chunked-prefill-size 256 --max-new 4
.venv/bin/python benchmark/profile_phases.py --phase prefill --warmup 0        # 冷启动画像
.venv/bin/python benchmark/profile_phases.py --phase decode --depth 1 --cuda-graph   # overlap
```

## 2. 实测画像（dense 0.6B, bf16；原始 JSON：`results/profile_phases.json`）

| 工作负载 | wall | GPU busy | GPU idle | util | steps | tok/s |
| --- | --- | --- | --- | --- | --- | --- |
| prefill 8×512（预热后） | 329 ms | 230 ms | 70 ms | 76.7% | 5 | 97.3 |
| prefill 8×512（**冷启动**） | 986 ms | 235 ms | **709 ms** | 24.9% | 5 | 32.4 |
| decode 4×(64→96) graph depth0 | 984 ms | 616 ms | 135 ms | 82.0% | 97 | 390.4 |
| decode 同上 **depth1（overlap）** | **925 ms** | 662 ms | **42 ms** | **94.0%** | 98 | **415.3** |
| chunked 8×1024，chunk 256 | 638 ms | 500 ms | 88 ms | 85.0% | 9 | 50.2 |
| chunked 8×1024，chunk 8192 | 692 ms | 526 ms | 136 ms | 79.5% | 6 | 46.2 |

补充读数：

* prefill 预热后 **`cudaStreamSynchronize` 0/step**、host 发射 112 ms/4 wave（≈28 ms 落在那一个
  prefill 步上）——早前"每层 plan + 每步 host 同步"的病态已经在上一轮修掉，本轮 profile 复核没有复发。
* decode 的 GPU 时间 **84% 集中在两个 tiny-M GEMM**（`cutlass_80_wmma_..._16x16_128x1/x2`，合计 517/616 ms）：
  batch 4 时权重流是带宽瓶颈，解码吞吐的杠杆是**每步行数**（并发/批），不是换 GEMM kernel。
* chunked prefill 用小 chunk（256）时 util 85%、wall 638 ms，优于单 chunk（8192）的 79.5% / 692 ms；
  小 chunk 让后续 decode 与其它请求的 prefill 交错，减少了长 prefill 独占。
* 冷启动的一次性成本有**明确归属**：`cudaFuncSetAttribute` ×348 在 `aten::mm` 之下（cuBLAS 按 shape 懒加载
  模块）+ ×168 在 flashinfer 的 decode kernel 之下（CuTe kernel 属性设置）。

## 3. 已实施的两项优化（都带门禁）

### 3.1 冷启动的一次性成本：**测量了，但没有作为引擎默认实现**（原因在下面）

§2 的冷启动画像（709 ms 纯 GPU 空闲）指向一个诱人的优化：在 init 阶段预热。两条路都试过、都有实测：

| 方案 | 效果（同一 8×512 prefill 负载，独立进程） | 结论 |
| --- | --- | --- |
| **请求式预热**（走 `generate`，2×256 合成 prompt） | eager 首个请求 1101 → **360 ms**；配 `--warmup 0` 的 10 区组配对：T0 TTFT **0.389 CI[0.349,0.404]**、wall 0.795、吞吐 1.257 | **不能采用**：它改变页分配顺序，**逐 token 门禁失败**——每个区组里同一批 session（`airline-0005#0` 等）在 near-tie 上翻转。这不是噪声，是"预热与否决定输出"的正确性坑 |
| **kernel 级预热**（直接对模型权重形状调 `linear()` + flashinfer `plan/run`，完全不碰调度器/radix/KV） | eager 首个请求 1113 → 1026 ms（−8%）；graph 模式 283 → 279 ms（≈0） | 安全但覆盖不足：真正的成本是 cuBLAS 按**真实调用形状/stride**懒加载模块，合成的连续张量复现不出来；graph 模式本来就在 capture 时付掉了 |

因此**本轮不把预热放进引擎**（宁可不做，也不做一个会改变输出的"优化"）。可用的做法是：
冷启动敏感的场景由调用方先发 1–2 个预热请求——`benchmark/bench_agent_multiturn.py --warmup N`（默认 2）
一直就是这么做的；这也是上面第一行的数字能拿到 3× 首请求加速的原因。

### 3.2 overlap depth 1：把 TTFT 换成 TPOT（两种口径都测了）

profile（同一 decode 负载 depth 0 → 1）：GPU util **82.0% → 94.0%**、idle **135 → 42 ms**、
wall **984 → 925 ms**、tok/s **390.4 → 415.3**。这与早前"depth1 与 depth0 在噪声内"的结论不矛盾：
那时瓶颈是每步 host 同步，现在那个成本已经不在了；本轮测的是**纯 decode 形状**，overlap 能把
H2D/D2H 与下一批的发射叠起来。

端到端配对门禁（`benchmark/run_host_ab.py --group decode_heavy`，4 秒会话 × 1 轮 × 96 新 token，
两臂固定 `--max-total-tokens 8192`，12/20 个 ABBA 区组）：

| 端点 | 12 区组（现树实现） | 20 区组（prefill 先提交的变体，已回退） |
| --- | --- | --- |
| TPOT p50 / p99 | **0.966 CI[0.957,0.985]** | **0.961 CI[0.951,0.967]** |
| TTFT p50 = T0 | **1.079 CI[1.065,1.310]** | 1.055 CI[1.044,1.161] |
| wall | 0.996 CI[0.986,1.059] | 0.986 CI[0.978,1.008] |
| 输出 tok/s | 1.004 CI[0.948,1.016] | 1.014 CI[0.994,1.023] |
| 逐 token 一致 | 是 | 是 |

也就是说 **depth 1 是"TTFT 换 TPOT"**：稳态 decode 的行间延迟明确变好，而新请求的首 token 要晚
5.5% 左右（launch-ahead 让第一批先发射、后提交）。试过的补救（"prefill 批先提交、只对纯 decode
批次 launch-ahead"）**没有消除这个代价**（20 区组仍 1.055），并且它改变了 `advance()` 的既有契约
（`test_rust_reservation.py` 两个用例依赖"发射后处于未提交态"），因此**已回退**。
裁决：**保持 opt-in**（`enable_overlap`/`--enable-overlap`），按负载选择；不作为默认。

## 4. 仍未实施的设计（按证据排序）

### 4.1 P-C：让 host 恢复不再依赖静态 frame 映射（offload 的真正瓶颈）

`results/host_ab_report.md` §4 的四组配对测量把 offload 的代价定位到**为恢复而启用的物理 placement**：
接入写过滤后回退从 −13% 收到 −7%；pinned 预算缩到 8 页、一个字节都不搬仍是 TPOT p50 1.039；
只开 placement、不开 tier 的对照臂同样 TPOT p50 1.055 / 吞吐 0.970。
所以规划顺序是：

1. **恢复目标改为分配器的新页 + 把映射更新放进 packet**（而不是要求一张静态 frame 表）：
   记录 `(virtual page, frame)` 的变更作为 action 的一部分，让 packer 在同一批里看到新映射；
   `device_fence`/lease 语义按现有三层账本（page id → frame → byte-range lease）复用。
   验收：dense 真实组 3% 非劣通过（当前为 −13%），且 e2e token 与 HF 一致。
2. **host 侧满预算回收 + 复用价值选择**：目录已有 `evict_candidates`/`write_filter`，
   目前只接了后者的"装不下就不写"；还要 (a) 满时按 LRU 回收未 pinned 对象，
   (b) 备份对象按"是否命中过/复用距离"选，而不是每个 epoch 先到先得。
   验收：32×6 组的 `no_boundary 964 / capacity 134` 显著下降，且 restore 次数 > 0。
3. **restore 的帧余量记账**：要么给 restore 预留 slack，要么允许为它驱逐设备缓存页；
   现状是只从 allocator 空闲表取，稳态下常常拿不到。

### 4.2 P-D：chunked prefill 的共享边界（命中率杠杆，但要过 token 差分门禁）

既有证据（`AGENTS.md` 2026-10-13）：把 `chunked_prefill_size` 钉在共享前缀长度（1264 = 79 页）
并配小步预算，hybrid 的 T0 命中 0 → 0.711、整体 0.632 → 0.844、wall −25%；但相对不分块
**3/8 会话 token 分歧**（chunk 边界的浮点累加顺序）。本轮 profile 又补了一条：小 chunk 的
GPU util 更高（85% vs 79.5%）。设计上仍然是 AGENTS.md 记的"通用形式"：
让 Rust 准入**从等待集的最深共享页前缀选 chunk 边界**（它本来就把每个请求与树匹配），
再用 `benchmark/check_config_tokens.py` 做 token 差分门禁；不通过就不作为默认。

### 4.3 P-E：hybrid 的联合事务（与 P-C 绑定）

同一精确 P 上 FullKV+GDN 的联合预约/单次 ACK；现状 preflight 直接拒绝
（`joint FullKV+GDN`）。它与 P-C 绑定：若恢复仍需静态 frame 表，那么 hybrid 的联合恢复会同时继承
placement 的代价（§4.1），先做 P-C 才有意义。

## 4.4 本轮顺带修好的测量工具缺陷

1. **retract 后的记账**：`bench_agent_multiturn` 原来假设 "首个 prefix_len + Σextend == prompt"，
   在请求被容量压力 retract 后重算时会误报（实测 `hit(0) + extend(1347) != prompt(1298)`：
   同一个 prompt 被算了两遍）。根因是驱动面每步只给"本步的 prefix（且 CONTINUE 行不更新）"
   与"本行的 extend"，无法区分"一次 prefill 的第二个 chunk"和"第二次 incarnation"。
   现在 `StepOutput` 增加 `prefill_cold_ids`（本步开始新 incarnation 的请求，即
   `state_action != CONTINUE`），harness 据此按 **incarnation** 记账：校验
   `该次 incarnation 的 prefix + 该次已算 extend == prompt`，并把跨 incarnation 重复计算的 token
   单列为 `recomputed_tokens`，不再算进命中率。两种情形（分块续算 / retract 重算）现在都能准确判定。
2. **`--max-total-tokens`**：两臂必须用同一个显式 KV 预算，否则池大小差异会变成 retract 差异，
   把要测的 overlap 对比冲掉（这次 decode-heavy 组就是 8192 token 固定预算）。

## 4.5 本轮试过、并按门禁如实淘汰的调度类优化（重要负面结果）

把"能提高 GPU 利用率"的调度类改动逐个送进配对门禁后，出现一个一致的结论：
**在这台机器与这套模型上，凡是改变"一步里算哪些 token、以什么顺序算"的改动，
都可能翻转 near-tie 的采样。** 逐 token 一致是硬门禁，因此这一类改动整体不可作为默认。

| 改动 | 画像/短测 | 逐 token 门禁 | 延时/吞吐门禁 | 裁决 |
| --- | --- | --- | --- | --- |
| host KV offload（placement 版） | 备份 3、恢复 4（加驱逐后）、H2D 1.0 GB | 通过 | 真实组吞吐 0.871 CI[0.858,0.910]（−13%）；写过滤后 −7%；零拷贝仍 −4% | **不默认**（preflight 关闭） |
| 引擎内运行时预热（请求式） | eager 首请求 1101 → 360 ms | **失败**（每个区组同一批 session 翻转） | T0 0.389 CI[0.349,0.404]、wall 0.795 | **不采用** |
| kernel 级预热（不碰 cache） | eager −8%、graph ≈0 | 通过 | 收益小于噪声 | **不采用**（收益不足） |
| 准入预算 `max_extend_len` 8192→2048 | hit **+1.0 pp**、T0 TTFT 0.825 | **失败** | TPOT p50 1.543、wall 1.036、吞吐 0.966 | **不默认** |
| chunked prefill chunk 4096→256 | util 79.5%→85%、wall 692→638 ms | **失败**（8 请求中 2 个在第 13/28 token 分歧） | — | **不默认** |
| overlap depth 1 | util 82%→94%、idle 135→42 ms | 通过 | TPOT −3.4% CI[0.957,0.985]，但 TTFT +8% | 见 §3.2（先修 TTFT，再谈默认） |

这条结论也解释了为什么仓库里此前的同类实验总在"命中率/利用率变好但 token 可能变"之间摇摆：
它不是实现 bug，而是 fp 累加顺序对调度形状敏感；任何要动调度形状的优化，
都必须先证明它不改输出，或者被接受为"近似等价"（当前仓库不接受，本轮的裁决也照此办理）。

## 5. 门禁与状态

| 项 | 状态 | 门禁 | 证据 |
| --- | --- | --- | --- |
| 运行时预热 | **不实施**（证据：token 门禁失败，见 §3.1） | 若将来要上：先让恢复/预热不扰动分配顺序，再要求逐 token 一致 | `results/host_ab_cold_eager/`（10 区组，token 不同）、§3.1 |
| overlap depth1 默认化（3.2） | 待门禁 | 同上，decode-heavy 组 | `results/host_ab_overlap/` |
| P-C host 恢复去 placement 依赖 | 设计 | dense 真实组 3% 非劣 + token 一致 | `results/host_ab_report.md` §4 |
| P-D chunk 边界共享前缀 | 设计 | token 差分门禁 | `AGENTS.md` 2026-10-13 |
| P-E hybrid 联合事务 | 设计 | joint e2e + HF oracle | 设计文档 §5 |

> 口径提醒：延时/墙时看配对 CI 的**上界** < 1.03（非劣）以及 < 1.0（改进），吞吐看**下界**；
> 分析器本身有测试（`tests/test_host_ab_analysis.py`），不允许只看点估计。

## 5. 附：graph bucket 杠杆（profile 的直接产物，opt-in）

§2 的 decode 结论是"杠杆在每步行数"，其中**不需要改准入**的那一半是回放桶：解码图按 2 的幂 +
`max_num_seqs` 捕获并向上取桶，12 行批在 `max_num_seqs=16` 下白付 33% 的 GEMM/attention 工作。
`miniinfer/engine/graph_buckets.py`（`MINIINFER_GRAPH_BUCKET_STEP`，默认 0）让两个解码图 runner
（dense `CudaGraphRunner`、hybrid `HybridDecodeGraph`）共用一套桶策略：8 行以上按 step 细化，
数量/行数双上限，且只在细化集比 2 的幂更省时才采用。

实测（16 区组，12 会话 × 3 轮，`--max-seqs 16`）：**TPOT p50 −9.2% CI[0.884,0.958]、wall −6.3%、
吞吐 +6.7%**，命中率不变，TTFT 中位 0.989。代价：逐 token 不再与 2 的幂桶集一致
（单轮最简设置 1/12 分歧），而**同样的敏感性用默认桶集改 `max_num_seqs` 就已存在**（12 vs 16：
1/12 分歧）。因此默认不变、fine step 为 opt-in；细节与门禁见
`docs/性能优化裁决_继续_停用与冻结.md` §7。
