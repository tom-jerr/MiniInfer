---
title: MiniInfer 性能优化复盘：从接缝到 Roofline
created: 2026-10-01
tags:
  - LLMInference
description: 把本轮七项优化放进同一张性能地图——pinned 接缝、KV 租约与栅栏、按页驱逐、per-step plan 缓存、Rust 面的 CUDA Graph、融合 RoPE，以及在 1k/1k、2k/1k、20k 长上下文下对硬件 roofline 的实测对照与仍未做的方向。
---

# MiniInfer 性能优化复盘：从接缝到 Roofline

接缝那条线的设计与实现细节在 [Rust 接缝设计](Rust_接缝设计_设备侧FutureMap与Overlap驱动.md) 里，本文回答的是另一类问题：**这一轮到底改了哪些东西、每一处的证据是什么、数字多少，以及什么时候它们不再起作用。** 所有结论都对应这台机器上的实测（RTX 4060 Laptop 8 GB + Qwen3-0.6B fp16），复现命令在文中。

## 结论速览

| # | 优化 | 症状（证据） | 结果 |
| --- | --- | --- | --- |
| 1 | pinned arena 接缝（P2）：Rust 直写字节，不走 JSON | 旧路径每步 97.8 µs 在 JSON 往返、103 µs 在重建张量 | 接缝退到墙钟的 1.9%，且端到端逐 token 一致 |
| 2 | KV 租约与 staged 释放栅栏（P4） | "逻辑空闲"不等于"设备完成"，单流掩盖、多流/offload 立刻暴露 | 页在 `device_fence(batch_id)` 回执后才回 free list，`generation` 在那一刻才 +1 |
| 3 | device future_input_map + 结果槽 + arena 环（P3） | decode 输入要先回主机才能规划下一步 | 「先 launch 下一步、再读回上一步」成立，commit 等待只占 0.3–0.5% |
| 4 | 参考引擎按页预判驱逐 | 1319 题全量跑到中途抛 `Failed to allocate KV cache for decode batch` | 全量跑通；回归用例修复前失败、修复后通过 |
| 5 | flashinfer plan 收敛到每步一次 | profile：GPU 利用率 11.9%，每 forward 60.9 次 stream 同步、30.9 次 `.item()` | eager 159.8 → 209.1 tok/s，同步 60.9 → 6.1 |
| 6 | Rust 面接上 CUDA Graph decode | `CudaGraphRunner.replay` 强制 copy `req_pool_indices`，Rust 面无此字段 → `TypeError` | GPU 利用率 11.9% → 70.0%，16 并发短序列 209 → **797 tok/s** |
| 7 | 融合 RoPE：改用仓库里闲置的 triton kernel | 每层 q/k 各一次「chunk + 4 次算术 + cat」，decode 时约 10 个小 kernel | 1k/1k decode **11.84 → 10.93 ms/step（−7.7%，同窗口 A/B）**；每步 elementwise kernel 由 231 个降到 ~5 个 |
| 11 | 算子微基准：逐算子 vs 基线、eager 与 CUDA Graph 两档 | 「自家 kernel 是否更快」在三种算子上答案不同 | store 全区间 1.07–4.76×、rope eager ≤5.8×/graph 内靠省节点、**gemm 0 胜**（0.05–1.00× cuBLAS）→ 默认策略见「算子微基准」一节 |
| 9 | 线性层 GEMM 换成自家 CuTe 算子（小 M 流式 GEMV + 大 M CUTLASS collective） | cuBLAS 在 decode 尺寸更快，自家张量核路径在 M≥1024 时为其 0.83–0.92× | `auto` 与 cuBLAS 基线在噪声内（GSM8K 精度逐题一致）；`MINIINFER_GEMM_BACKEND=cuda` 全切自家内核代价 −6.7% |
| 10 | hybrid（Qwen3.5 DeltaNet）decode 去逐序列化：FLA 融合算子 + 批量 decode + 手写 conv | 8 会话 decode 步 8,760 次 launch，`delta_rule` 占 39% device 时间；conv 的 k=4/宽度1 深度卷积走 cuDNN NCHW general，1.8 ms/层/步 | decode 步 p50 153 → **48 ms**、launch/步 8,760 → **1,146**、8 会话聚合 52 → **166 tok/s**（agent 多轮 bench：26.6 → 70.1 tok/s） |
| 13 | hybrid 批量 prefill（FLA chunk + `cu_seqlens`）+ FLA 内核启动期预热 | prefill 逐序列 torch chunk：agent 场景 wall 由 prefill 主导；FLA chunk kernel 首次长 prefill 现编译 ~10 s 全部落在首轮 TTFT | cache_on 65.8 → **101.9 tok/s**、cache_off 50.4 → **77.0**、后续轮 TTFT 1815 → **747 ms**；与 llama.cpp(16-bit) 差距 2.7× → **1.76×** |
| 11 | KV cache 8 bit（fp8 e4m3 + flashinfer 反量化） | KV 显存是长上下文的硬约束；存储 dtype 原先只能跟模型 dtype | 同 2.47 GB 预算 token 容量 23136 → **46288**；GSM8K-100 精度代价见下节 |
| 8 | 把 cuda_learn 的 kernel 收进 TVM-FFI 子项目：CuTe `rope` + `store_kv_cache` 行宽分派 | triton 路径每次调用 118–272 µs（eager），且 launch 数随层数翻倍 | 微基准 9.6 µs/层（bs=1，12.4×）；16×704/256 graph 下 decode **15.77 → 15.11 ms/step（−4.2%，3 组同窗口 A/B）** |

## 评测方法与测量卫生

工具是 `benchmark/profile_rust_overlap.py`，一次运行输出：墙钟、TTFT、prefill/decode 拆分、`torch.profiler` 的 GPU busy/idle 与最大空闲窗口、host 三阶段耗时（`init_forward_metadata` / `model.forward` / sampler）、同步症状计数（`cudaStreamSynchronize`、`cudaMemcpyAsync`、`aten::item`、`aten::to_copy`）、`.item()` 的调用栈，以及 `--top-kernels` 的 kernel 排行。`benchmark/bench_gsm8k.py` 负责精度 + 端到端吞吐。

先量本机 roofline 作为对照基线（不是性能宣称）：**fp16 GEMM 峰值 22.8 TFLOP/s；显存带宽 205 GB/s**（256 MB copy 与读求和一致）。

四条踩过的测量坑，自己复现时会用到：

- **笔记本 GPU 会降频，跨时间窗的绝对值不可比。** 同一份代码同一配置，GSM8K 100 题在状态好的时候是 22.0 s，负载几小时后再测是 27.6 s。**所有 before/after 都必须同窗口**——本文用 `git stash` 在同一窗口交替重跑（例如 1k/1k 的 A/B/A/B/A 五次），只用这些数字下结论。
- **profiler 会显著拉长墙钟。** 1k 输出的请求每步约 500 个 kernel，逐 kernel 记录让 11 ms/step 变成 15–20 ms/step。**步时/吞吐用 `--no-profile` 测，profiler 只用于 kernel 归因**（kernel 时长由 CUDA event 给出，本身可信）。
- **warmup 不能用同一 prompt。** 否则 radix cache 命中把 20000-token 的 prefill 变成「命中 19984 + extend 16」，TTFT 从 3.4 s 掉成 102 ms。
- **CUDA Graph 与 eager 的 token 不逐位可比。** graph 把 batch 补到 2 的幂，GEMM 形状不同：同一组 prompt 逐 token 一致 88/100，但**正确性判定 100/100 一致**。要复现指定 token 序列就固定走同一条路径。

## 场景实测

### 短上下文（16 请求 × 64 prompt / 32 输出，depth 1）

| 指标 | 改动前 | plan 每步一次 | 再开 graph decode |
| --- | --- | --- | --- |
| 墙钟 | 3204 ms | 2449 ms | **642 ms** |
| 输出吞吐 | 159.8 tok/s | 209.1 tok/s | **797.3 tok/s** |
| GPU 利用率 | 11.9% | 15.5% | **70.0%** |
| host `model.forward` | 2341 ms | 1768 ms | 60 ms |
| `cudaStreamSynchronize`/forward | 60.9 | 6.1 | — |
| `Tensor.item()`/forward | 30.9 | 2.2 | — |

### GSM8K 100 题（5-shot，greedy，page 16，max_seqs 16，max_new 256）

| 配置 | 墙钟 | 吞吐 | 精度 |
| --- | --- | --- | --- |
| Python 引擎，eager | 89.5 s | 285.9 tok/s | 38/100 |
| Rust 面，eager，d=1 | 80.9 s | 316.6 tok/s | 38/100 |
| **Rust 面，graph，d=1** | **22.0 s** | **1161.5 tok/s** | 38/100 |
| Rust 面，graph，d=0 | 21.7 s | 1181.1 tok/s | 38/100 |
| Python 引擎，graph | 24.4 s | 1047.6 tok/s | 38/100 |

（这组数字取自状态较好的一次窗口；同窗口的 RoPE A/B 见下。跨窗口只能看比例，不能看绝对值。）

### 1k/1k 与 2k/1k（单请求，graph，`--no-profile`）

RoPE 融合的前后对比（同窗口交替重跑）：

| 配置 | torch RoPE | triton RoPE（当前） | 变化 |
| --- | --- | --- | --- |
| 1 × 1024 / 1024 | 11.85 / 11.83 ms/step | 11.04 / 10.79 / 10.97 | **−7.7%** |
| 1 × 2048 / 1024 | 12.43 ms/step | 11.52 / 11.54 | −7% |
| 4 × 1024 / 1024 | 15.28 ms/step | 14.74 / 14.47 | −4% |
| 16 × 704 / 256（GSM8K 形状） | 21.47 ms/step | 20.91 | −3% |
| GSM8K 100 题 | 27.3–28.4 s | 27.6 / 27.6 s | 噪声内 |

1k/1k 单请求（triton RoPE）的每步 kernel 分解，28 层合计：

| kernel | 每步 | 说明 |
| --- | --- | --- |
| `gemvx`（84 次） | 2.71 ms | 权重侧 GEMM，L2 辅助 |
| `cutlass_80_wmma` A（28 次） | 1.80 ms | 投影 |
| `cutlass_80_wmma` B（1 次） | 1.38 ms | `lm_head`：311 MB / 1.38 ms ≈ 225 GB/s |
| `BatchDecodeWithPagedKVCacheKernel`（28 次） | 0.77 ms | 1k 上下文的 KV 只有 0.115 GB |
| RMSNorm / silu / merge（155 次） | 0.26 ms | 已融合的 triton/cuda kernel |
| elementwise（~5 次） | 0.04 ms | **RoPE 融合前是 231 次 / 0.67 ms** |
| 合计（top 表） | ≈7.0 ms | 实测 10.93 ms/step，余下是启动/依赖间隙与未列出的小 kernel |

### 长上下文（20k，= `prompt_len 20000`，KV pool 上限）

| 配置 | TTFT | prefill | decode ms/step | decode ms/token | GPU 利用率 |
| --- | --- | --- | --- | --- | --- |
| 1 × 20000，graph | 3.44 s | 5820 tok/s | 30.4 | 30.4 | **96%** |
| 1 × 20000，eager | 3.50 s | 5709 tok/s | 84.2 | 84.2 | 74% |
| 4 × 5000，graph | 0.47 s | 10612 tok/s | 52.2 | 13.0 | 89% |
| 8 × 2500，graph | 0.23 s | 10771 tok/s | 52.0 | 6.5 | 85% |

20k 的 kernel 归因：prefill attention `BatchPrefillWithPagedKVCacheKernel` 78.5 ms/层 × 28 = 2.20 s → 4.6e13 FLOP / 2.20 s = **21.0 TFLOP/s（峰值 92%）**；decode attention 428 µs/层 × 28 = 12.0 ms/步 → KV 2.24 GB / 12 ms = **187 GB/s（带宽 91%）**；prefill 线性层 GEMM 0.79 s ≈ 22 TFLOP/s ≈ 峰值。

## 瓶颈地图

| 场景 | 瓶颈 | 依据 | 还能做什么 |
| --- | --- | --- | --- |
| 1k/1k 单请求 decode | **权重带宽** | kernel 里 ~5.9 ms 在读约 1.19 GB 权重/`lm_head`，≈200 GB/s（上限 205） | 并发摊销；权重量化 |
| 4 × 1k/1k decode | 同上，但被摊薄 | 3.6–3.7 ms/token（KV 只增 0.46 GB/步） | 提高并发 |
| 20k prefill | **attention 算力** | 21.0 / 22.8 TFLOP/s = 92% | 无（已贴峰值） |
| 20k decode | **KV 带宽** | 187 / 205 GB/s = 91% | 无（已贴带宽） |
| 任意 batch 1 decode | 小 kernel 间隙 | RoPE 融合前 elementwise 231 次/步 → 融合后 ~5 次 | 继续融合剩余小 kernel（模型级） |

一句话：**engine 侧的结构性空间已经用完**——剩下的要么是硬件 roofline，要么是模型级 kernel 数。

## 优化 8：把 cuda_learn 的 kernel 收进 TVM-FFI 子项目

`kernels/csrc/` 本来就有 TVM-FFI 接缝（`store_kv_cache`、`vector_add`），这一轮把 cuda_learn 里可复用的
kernel 收进来，并按 shape 做模板实例分派：

| 移植对象 | 来源 | 现在的实现 |
| --- | --- | --- |
| `rope` | cuda_learn `src/rope.cu::rope_neox`（FP16、GQA 感知、cos/sin 查表、支持部分旋转） | `kernels/csrc/ops/rope.cu`：CuTe 张量词汇 + `AutoVectorizingCopyWithAssumedAlignment<16>` 的 gmem↔rmem 拷贝，q/k 就地旋转 |
| `store_kv_cache` CuTe 快路径 | cuda_learn `examples/kv_cache/simple.cu`（语义参考） | `kernels/csrc/ops/store_kv_cache.cu`：按 KV 行宽选实例，原有 uint4/字节路径保留为回退 |

### 分派表（shape → 模板实例）

- **rope**：dtype{fp16,bf16} × head_dim{64,128,256} × 风格{NeoX,GPT-J} × 索引{int32,int64}；
  `rotary_dim == head_dim` 走向量化实例（工作项扁平映射成 token × head × 16B 块），更小走通用实例。
- **store_kv_cache**：16-bit dtype + K/V 行等宽 + 行宽 ∈ {256,512,1024,2048,4096,8192} 元素 +
  行首 16B 对齐 → CuTe 实例（每线程一条连续段、最宽 16B 访存）；命中不了就回退 uint4/字节内核。

### 数字

微基准（每次调用 = 每层，eager，head_dim=128）：

| tokens | CuTe `rope` | triton 路径（index_select + chunk + 2×kernel） |
| --- | --- | --- |
| 1 | 9.6 µs | 118.6 µs（12.4×） |
| 16 | 7.2 µs | 189.0 µs（26×） |
| 256 | 21.1 µs | 175.0 µs（8.3×） |
| 2048 | 126.8 µs | 271.9 µs（2.1×） |

引擎级（16 并发 × 704 prompt / 256 输出、graph、同窗口 3 组交替 A/B）：

| 指标 | CuTe rope | triton rope |
| --- | --- | --- |
| decode ms/step | 15.46 / 14.71 / 15.16（均 **15.11**） | 15.95 / 15.55 / 15.80（均 15.77） |

→ **−4.2%**，三组里每一组 CuTe 都更快。

### 诚实的边界

- 微基准的 12–26× 主要来自 **eager 下 Python/triton 的启动开销**；decode 整个 step 在 CUDA Graph 里
  replay，这部分本就被摊掉，所以引擎级只有 ~4%。收益最多的是 **prefill**（走 eager，28 层 × ~145 µs
  是实打实的；TTFT 单次噪声太大，没有单独下结论）。
- 一次 `rope` 调用同时处理 q 与 k（GQA 下同一个 block 覆盖两者），所以是 28 次调用/步而不是 56 次。
- 数值：24 个组合（dtype × head_dim × 风格 × 部分旋转）与 torch 参考**逐位相等**；kernel 单测 51 项通过；
  eager/graph 两条引擎路径的逐 token 一致性用例 5 + 3 项通过。
- `store_kv_cache` 的 CuTe 路径是结构整理，原有 uint4 路径本来就在带宽上，不宣称提速。
- CUTLASS 解析：`$MINIINFER_CUTLASS_DIR` → `third_party/cutlass` → `~/cuda_learn/third_party/cutlass`；
  架构由 `torch.cuda.get_device_capability()` 探测后显式 `-gencode`。`MINIINFER_DISABLE_CUDA_ROPE=1`
  可回退 triton/torch 路径（A/B 与回滚用）。

### attention 为什么不在这个子项目里

试过：`kernels/csrc/ops/paged_attention.cu` 里实现过 decode 与 extend 两个 paged GQA kernel
（page 16、head_dim 128、fp32 在线 softmax，与 flashinfer 的数值差 1.2e-4 / 2.0e-3）。
结果是 **decode 696 vs 299 µs（慢 2.3×）、extend 27.6 vs 1.67 ms（慢 16.5×）** —— 两者都没有
张量核：decode 是 128 个 warp 的串行链打不满带宽，extend 更是计算受限（SIMT 约 1.2 TFLOP/s，
flashinfer 的张量核约 19 TFLOP/s）。既然引擎两条路径都得继续用 flashinfer，这两份代码就是
负资产，**已删除**。要重做的话前提是先把 QK/PV 换成 `SM80_16x8x16` mma（整组 q head 进同一个
mma tile）、decode 加按页 split-K + 归约、K/V 走 cp.async 双缓冲；否则不建议再写第三遍。

## 优化 9：线性层 GEMM 换成自家 CuTe 算子

`kernels/csrc/ops/gemm.cu` 把线性层收进同一个 TVM-FFI 模块（`kernels.ops.gemm`，
契约是 nn.Linear 的 `x[M,K] @ w[N,K]^T`，w 的归约轴连续，累加 fp32）：

| 分支 | 实现 | 适用 |
| --- | --- | --- |
| 小 M | `GemvKernel<Element,kRows,kCols>`：每线程占 1–4 列、一次 16B 读权重向量、对 M 行做外积；激活按 K 块进 shared memory | decode（M ≤ 32） |
| 大 M | CUTLASS 3.x collective（`MainloopSm80CpAsync<3>`、TileShape 128×128×32、`SM80_16x8x16_TN`、坐标谓词残块、无 workspace） | prefill / 长 batch |

分派在 host 做（`gemv_max_rows` 由 Python 传），两条路径都支持 fp16/bf16 与
`K % 8 == 0 && N % 8 == 0` 的任意 M/N/K，重启后 `linear()` 即通过
`MINIINFER_GEMM_BACKEND` 选择后端。

### 微基准（Qwen3-0.6B 形状，RTX 4060 Laptop）

| M | 形状 | 自家 tiled | cuBLAS | 比值 |
| --- | --- | --- | --- | --- |
| 128 | qkv 4096×1024 | 197.8 µs | 51.5 µs | 0.26× |
| 512 | qkv 4096×1024 | 216.9 | 169.9 | 0.78× |
| 1024 | lm_head 151936×1024 | 18490 | 17040 | 0.92× |
| 3520 | lm_head 151936×1024 | 61166 | 53133 | 0.87× |
| 3520 | gate_up 6144×1024 | 2659 | 2225 | 0.84× |

M ≥ 1024 时两条路径分别是 16.3–18.2 与 19.6–21.0 TFLOPs：**差 10–15%，输在 cuBLAS 的
scheduler 与尾块处理**，残块正确性我们靠坐标谓词拿到，不额外付 padding 的钱。

decode 段（M ≤ 32）cuBLAS 用分块 GEMV + split-K，我们手写的 GEMV 只有 9–200 GB/s
（模型形状，M=1 时 62 GB/s 跑 lm_head，M=16 时 o_proj/down_proj 掉到 9 GB/s），
**比 cuBLAS 慢 1.6–50×**。SASS 证据：权重加载仍有标量化残留（16 行变体 57 条 LDG 里
48 条 `LDG.E.U16`，1 行变体 64 条里 25 条），把全部索引改成 16B 向量单位也没消掉。
这是一次明确的负结果：要追上 cuBLAS 需要 split-K 加真正的向量化 staging，本轮不做。

### 引擎级 A/B（GSM8K 100，python backend，graph，max_seqs 16）

| `MINIINFER_GEMM_BACKEND` | 精度 | wall | tok/s |
| --- | --- | --- | --- |
| `torch`（cuBLAS 基线） | 0.3800（38/100） | 28.9 s | 885.0 |
| `auto`（默认：M ≥ 512 走自家） | 0.3800（38/100） | 28.9 s | 886.7 |
| `cuda`（全部自家） | 0.3800（38/100） | 31.0 s | 825.7 |

三点：精度**逐题一致**（连 last-match 与 unparsed 都相同）；`auto` 与 cuBLAS 基线在噪声内
（+0.2%）；强制全部自家内核的代价是 **−6.7%**，正好等于 lm_head 在 M=16 时自家 GEMV
比 cuBLAS 多花的那 ~1 ms/步 × 1794 步。所以默认 `auto`（prefill 自家、decode 保留 cuBLAS），
`MINIINFER_GEMM_BACKEND=cuda` 可以一键全切。

### 为什么没有自研 attention

cuda_learn 的 CuTe FA（`flash_attn_cute.cu`）是**稠密、MHA、head_dim=64、q_len==kv_len**
的（K/V 的 base 与 Q 共用 `blockIdx.y`，没有 block_table / cache_seqlens，也没有 GQA 映射），
对 MiniInfer 的 paged（page 16）+ GQA（16/8）+ head_dim 128 只剩参考价值。自己写了 paged 的
decode 与 extend 两版之后（数值与 flashinfer 差 1.2e-4 / 2.0e-3），结论是**没有张量核就是不够快**：
decode 慢 2.3×、extend 慢 16.5×，于是这两份代码**已删除**，引擎继续用 flashinfer。
要重做的前提写在上面的「算子微基准」一节。

## 算子微基准：什么情况下自家算子有收益

`benchmark/bench_cuda_ops.py` 把三个算子各自与「引擎里它替代的那条路」对拍，并且每个 shape
都测两档：**eager**（launch 开销可见，prefill 步的形态）与 **CUDA Graph 内**（decode 步的形态，
launch 开销被摊掉）。每档取 30 次的中位数，同时校验与基线的逐位一致。

### `store_kv_cache` vs `index_copy_`（24 组全胜）

| dtype | 行宽 | tok=1 | tok=16 | tok=256 | tok=3520 |
| --- | --- | --- | --- | --- | --- |
| fp16 | 8×128 | 3.20× | 1.77× | 3.30× | 1.42× |
| fp16 | 8×256 | 3.52× | 4.76× | 1.99× | 1.11× |
| fp16 | 16×128 | 3.27× | 3.38× | 2.03× | 1.10× |
| bf16 | 16×128 | 2.60× | 3.24× | 1.82× | 1.07× |

**边界：全区间有收益，1.07–4.76×**，而且 24 组全部 `exact=True`。两条来源不同：
小 shape（1–16 token）赢在把两次 torch 调用压成一次 FFI 调用；大 shape（256–3520）赢在 kernel
本身——8×128 行宽下 3520 token 时 **151 vs 107 GB/s**（CuTe 行宽实例一次 16B 起步的连续段）。

### `rope` vs `RotaryEmbedding` 的 torch 回退（逐位一致）

| eager（基线/自家） | tok=1 | tok=16 | tok=256 | tok=3520 |
| --- | --- | --- | --- | --- |
| fp16 d=64 | 1.56× | 0.91× | 1.00× | 1.03× |
| fp16 d=128 | **5.79×** | 2.21× | 1.25× | 1.01× |
| fp16 d=256 | 2.54× | 0.94× | 0.99× | 1.08× |
| bf16 d=256 | 1.76× | 1.67× | 1.05× | 1.11× |

**边界：eager 下 0.58–5.79×，token 越少越赚**（省掉 index_select/chunk/算术/cat 的一串调用）；
**token 大时趋近 1×**（两边都是带宽受限），个别小 shape 反而略负（d=64、tok=16 的 0.91×/0.58×）。

**进 CUDA Graph 后单算子比值落到 0.5–1.5×，基本是噪声**：小 shape 的 graph replay 本身要约
3–5 µs，比被测 kernel 还大，这个粒度测不出真收益。真正的收益在**节点数**——每层从 ~10 个
elementwise 节点降到 1 个，28 层就是每步少 280 个 graph 节点，这正是引擎级 A/B 里
**decode 15.77 → 15.11 ms/step（−4.2%）** 的来源，单算子微基准看不到。

### `gemm` vs cuBLAS（0 胜）

| M | ours 赢 | 典型比值 | 最好/最差 |
| --- | --- | --- | --- |
| 1 | 0/5 | 0.20–0.90× | lm_head 0.33× / down_proj 0.20× |
| 16 | 0/5 | 0.05–0.52× | lm_head 0.52× / down_proj 0.05× |
| 65 | 0/5（1 平） | 0.57–0.95× | lm_head 0.95× |
| 128 | 0/5 | 0.42–1.00× | lm_head 1.00×（平） |
| 512 | 0/5 | 0.65–0.79× | lm_head 0.93× |
| 3520 | 0/5 | 0.76–0.89× | lm_head 0.89× |

**边界：没有 M 让自家 GEMM 稳定赢过 cuBLAS**。大 M 只是把差距缩到 10–25%（20.2–21.6 vs
24.2–26.5 TFLOP/s），小 M 的 GEMV 差 2–20×。所以 `auto` 默认只在 M ≥ 512 走自家算子是
**工程取舍而不是性能选择**：引擎级 GSM8K A/B 里它与 cuBLAS 基线在噪声内（886.7 vs 885.0 tok/s），
真要压 prefill TTFT 就 `MINIINFER_GEMM_BACKEND=torch`；`cuda`（全切自家）代价 −6.7%。

### 一句话结论

| 算子 | 收益区间 | 引擎默认 |
| --- | --- | --- |
| `store_kv_cache` | **全区间**（1.07–4.76×，大 shape 也真快 40% 带宽） | 启用 |
| `rope` | eager 明显（≤5.8×），graph 内靠省节点（−4.2% ms/step） | 启用 |
| `gemm` | 无（0.05–1.00×） | 仅 M ≥ 512，且可一键切回 cuBLAS |


## 优化 10：hybrid（Qwen3.5 gated DeltaNet）decode 去逐序列化

**症状**。Qwen3.5-0.8B 的 18 个 linear-attention 层走 `_linear_attn_engine` 的逐序列 Python 循环。
8 会话 decode 稳态步时 p50 265 ms，5 步 43,800 次 kernel launch（8,760/步），
`model::linear_attn.delta_rule`（torch 参考实现）占 39% device 时间——端侧 decode 被 launch
开销主导，而不是算力。

**依赖**：`flash-linear-attention`（本轮新增的可选依赖；未安装或 `MINIINFER_HYBRID_FLA=0`
时 hybrid 自动回退到原有 torch 参考路径，功能不受影响）。

**三层改动**（每层都能单独回退）：

1. **融合算子**（可选依赖 `flash-linear-attention`；`MINIINFER_HYBRID_FLA=0` 关闭，导入失败自动回退 torch 路径）。
   `fused_recurrent_gated_delta_rule` 把 `gate=-exp(A_log)*softplus(a+dt_bias)`、`beta=sigmoid(b)`、
   q/k 的 l2norm、GQA 展开与状态更新压成每层 1 个 kernel；`FusedRMSNormGated` 把 gated-RMSNorm
   （原 ~8 个逐元素 kernel）压成 1 个。**先对拍再启用**：与 `torch_recurrent_gated_delta_rule`
   在相同输入上的差为 out max|Δ|=2.4e-4 / state max|Δ|=1.8e-3（bf16 噪声级），再由
   `tests/unittests/test_qwen35_engine_e2e.py` 守住与 HF 的逐 token 一致（5 项全过）。
2. **批量 decode**（`Qwen35GatedDeltaNet.forward_batched_decode`）。decode 时每个序列各 1 token，
   把 B 条序列的 conv/recurrent 状态 stack 成批量张量，投影 / conv / delta rule / norm / out_proj
   各算一次。顺带消掉「M=1 的 GEMM 把同一层权重读 B 遍」的带宽浪费——这是 batch=8 时最贵的一项。
   状态仍逐请求保存（进入 stack、结束 `copy_` 回各自 layer_cache），快照语义不变。
3. **手写 fp32 深度可分离卷积**。k=4、s=1 的 depthwise conv 在 cuDNN 里落到 NCHW general 分支，
   实测 1.8 ms/层/步（**占整步 40%**，比它算的 6144×4 MACs 高出三个数量级）；改成
   「最近 k 个输入的内积 + fp32 累加」后只剩 2 个逐元素 kernel。

**数字**（Qwen3.5-0.8B，8 会话 × ~1.3k prompt，RTX 4060 Laptop 8 GB，`benchmark/profile_qwen35_hybrid.py`）：

| 指标 | 改动前 | 改动后 |
| --- | --- | --- |
| decode 步时（无 profiler，min / p50） | 153.1 / — ms | **48.3 / 68.9 ms** |
| kernel launch / 步 | 8,760 | **1,146** |
| 8 会话聚合 decode 吞吐 | 52 tok/s | **166 tok/s** |
| agent 多轮 bench（8 会话 × 3 轮，cache_on） | 26.6 tok/s | **65.8 tok/s**（同口径 int8 权重；默认 fp16 权重 70.1） |

同口径的 agent 多轮 A/B（`benchmark/bench_agent_multiturn.py`，8 会话 × 3 轮 × 32 token，
max-seqs=8，`MINIINFER_GEMM_BACKEND=int8`，改动前后跑的是同一命令）：

| 指标 | 改动前 | 改动后 |
| --- | --- | --- |
| cache_on 输出吞吐 | 26.6 tok/s | **65.8 tok/s**（2.47×） |
| cache_off 输出吞吐 | 25.2 tok/s | 50.4 tok/s |
| prefix cache 收益 | 1.06× | **1.30×**（decode 不再是瓶颈后，prefill 的节省才显出来） |
| 命中率 | 0.609 | 0.602 |

默认（fp16 权重、max-seqs=16）同一 bench：cache_on 70.1 tok/s vs cache_off 46.0（1.52×），
后续轮 TTFT 1815 ms vs 3715 ms（2.05×）。

**与 llama.cpp 的对齐**（同机、同数据集、同 bench 脚本 `results/llama_cpp_vs_miniinfer_agent.md`，
llama.cpp 用 Q4_K_M、24 请求 / 8 槽位）：

| 指标 | MiniInfer hybrid（改动前） | MiniInfer hybrid（本轮） | llama.cpp Q4_K_M |
| --- | --- | --- | --- |
| wall 平均 output tok/s | 28.2 | **65.8–70.1** | 179.1–188.8 |
| 单请求 decode tok/s | 3.5 | 14.5–20.8 | 50.6 |

**差距 6.7× → ~2.6×**（wall 平均口径）。剩下的差距集中在单请求的逐层 Python / launch 开销
（1,146 launch/步、`aten::mm` 935 次/5 步），下一步是 decode 稳态的 CUDA Graph 与把两次
RMSNorm 换成融合算子。

**剩下的开销**（5 步窗口的 kernel 级 profile，单位 ms）：`delta_rule` 60、`aten::mm`+cutlass ~74、
两次 RMSNorm 62、rope 26、attention core 19、conv 23、in_proj 16、qk_norm 15、lm_head 11。
下一步是 CUDA Graph 覆盖 decode 稳态（目前 `enforce_eager=True`），以及把两个 RMSNorm
换成融合算子（zero-centered `(1+w)` 需要把权重预乘成 `w'=1+w` 才等价）。

## 优化 11：KV cache 8 bit（fp8 e4m3 存储 + flashinfer 反量化）

**改动**。`EngineConfig.kv_cache_dtype`（`auto` | `fp8`，`MINIINFER_KV_DTYPE` 覆盖）+ `kv_cache_scale`
（默认 1.0）。存储 dtype 与模型 dtype 解耦：

- 写 KV：`k/scale → to(fp8)`，仍走 `store_kv_cache`（16-bit 快路径之外本来就有字节回退，fp8 命中回退分支）；
- 读 KV：flashinfer 的 `plan(kv_data_type=…)` 声明 dtype，`forward(k_scale=, v_scale=)` 在 kernel 内反量化
  （约定：存 `k/scale`，读乘回，与 flashinfer `sm_scale *= k_scale` / `out *= v_scale` 一致）；
- 显存预算按**存储**精度算（`get_kv_cache_bytes_per_token`），所以同一笔预算装的 token 数翻倍；
- 非 flashinfer 后端 + 量化 KV 直接报错：把 fp8 当 fp16 读不会崩、只会静默给出错误结果，必须拦住。

**顺带修掉的两个既有 bug**（都会让 bf16 模型在 flashinfer 上前向直接失败）：
`Qwen2Model` 把计算精度硬编码成 fp16；`ModelRunner` 构造 Qwen2/Qwen3/Qwen3-MoE 时漏传
`precision=config.dtype`。两者都会造出「模型 fp16 激活 + 按 `config.dtype` 分配的 bf16 paged KV」，
flashinfer 报 `dtype of k … does not match kv_data_type`。

**数字**（Qwen3-0.6B，8 GB 笔记本 GPU，KV 预算 2.47 GB，GSM8K-100、eager、max_seqs=16）：

| 配置 | KV token 容量 | GSM8K-100 | decode 吞吐 |
| --- | --- | --- | --- |
| fp16 激活 + fp16 KV（仓库默认） | 23,136 | 0.380 (38/100) | 460.2 tok/s |
| bf16 激活 + bf16 KV | 23,136 | 0.370 (37/100) | **506.9 tok/s** |
| fp16 激活 + **fp8 KV**（scale=1.0） | **46,288** | 0.230 (23/100，19 题解析失败) | 458.0 tok/s |
| fp16 激活 + fp8 KV（scale=1/16） | 46,288 | **0.000**（100 题全部崩溃） | 449.1 tok/s |

（顺带结论：这个 0.6B 用 bf16 激活精度不掉、decode 反而快 10%——`bench_gsm8k.py` 新增
`--dtype {fp16,bf16}`；单条 greedy 文本在 fp16/bf16 之间会变，但 100 题聚合没有差异。）

**怎么读这张表**：本机 0.6B 上 fp8 KV 用固定 scale 是**不可用**的——scale=1.0 丢 15 个点，
把量程上移 16× 会直接溢出成 inf（100 题全错）。原因是 KV 的动态范围跨度 > 2^9：
e4m3 的次正规阈值（2^-6）会吃掉小分量，而最大值又逼近 448 的上限，单一标量 scale 无法同时满足。
要真正把这条通路用起来，必须按层（乃至按头）量出 max|K|/max|V| 再取 scale，且把数值范围
约束在中段；这属于校准流程，不在本轮范围内。当前结论：**通路可用、容量翻倍已验证，
精度代价在小模型上不可接受，默认仍走 `auto`**。

**诚实的边界**：e4m3 只有 3 位尾数（相对误差 ~6%），把 KV 直接截到 8 bit 的代价是实打实的；
per-tensor scale 也救不回相对精度（scale 只改条件数、不改尾数位）。对照 llama.cpp 的实测
（同 bench）：`-ctk/-ctv q8_0` 下 decode 50.4 → 51.2 tok/s，**代价为零**——因为它用 int8 +
每 32 元素一组 scale（~7 位有效精度），而 flashinfer 的量化 KV 是 fp8 标量 scale。**要在这条路上继续走，就得加 per-block scale 的 KV 反量化**
（attention 里跟 dequant 一起做），或者用校准 scale 把可用范围吃满。当前实现的价值是
「容量翻倍」这个旋钮，以及一条已验证可用的 8-bit KV 通路。

## 优化 13：hybrid 批量 prefill（FLA chunk + cu_seqlens）与 FLA 内核预热

**症状**。agent 场景的 wall 由 prefill 主导（cache_on 一轮 14219 extend tokens vs 768 生成 token），
而 hybrid 的 prefill 走的是**逐序列 torch chunked 参考实现**：18 层 × 8 序列 × 每序列 ~10 个 64-token
chunk 的 Python 循环。

**改动**。

1. `forward_batched_extend`：整批 ragged 输入（`[T_total, D]`，序列首尾相接）一次前向，delta rule 换成
   FLA 的 `chunk_gated_delta_rule` + `cu_seqlens`（每序列的初始状态 stack 成 `[N, Hv, Dk, Dv]`，
   无状态的序列补零）；conv 仍逐序列（每序列 1 次 kernel，读各自的 conv_state——1300 token 的
   depthwise 卷积在 cuDNN 里是一次调用）。语义与逐序列路径一致，`MINIINFER_HYBRID_BATCHED_PREFILL=0`
   可回退做 A/B；`MINIINFER_HYBRID_FLA=0` 则整条 FLA 路径回退。
2. **启动期内核预热** `_warmup_fla_kernels()`。FLA 的 chunk/recurrent kernel 是 Triton 编译的，
   首次遇到「长 prefill」形状要现编译（实测一次 ~10 s）。不预热时这 10 s 全落在**首个请求的 TTFT** 上：
   agent bench 里 cache_on 的 TTFT 10.7 s、而 cache_off 只有 1.05 s——因为后者建的引擎复用了
   同进程内的编译缓存。预热用 2048 / (8,4) / (1,1,1,1) 三档形状各跑一次前向。

**数字**（8 会话 × 3 轮 × 32 token，`--max-seqs 8`，int8 权重，同一条命令前后对照）：

| 配置 | cache_on out tok/s | cache_off out tok/s | TTFT 后续轮 | wall (cache_on) |
| --- | --- | --- | --- | --- |
| 逐序列 torch prefill | 65.8 | 50.4 | 1815 ms | 11.67 s |
| 批量 prefill（**无**预热） | 35.3（首个长 prefill 吃 10.7 s JIT） | 72.4 | 3322 ms | 21.75 s |
| **批量 prefill + 预热** | **101.9** | **77.0** | **747 ms** | **7.54 s** |

**结论**：批量 prefill 的稳态收益是 cache_off 50.4 → 77.0（**+53%**）；但**必须配预热**，
否则一次性 JIT 编译会把首轮 TTFT 打到 10 s——这也是「看起来变慢」的全部原因。
GSM8K（16 并发 × 750 token 固定形状）上的同口径 A/B：223.2 → **268.2 tok/s（+20%）**，
精度 30 vs 29 题（噪声内），所以 prefill 路径对精度结论无影响。

**与 llama.cpp（16-bit 权重 + f16 KV，同机同数据集、同 bench 脚本）的对照**：

| 指标 | llama.cpp | MiniInfer 本轮 | 差距 |
| --- | --- | --- | --- |
| cache_on out tok/s | 179.1 | 101.9 | 1.76× |
| cache_off out tok/s | 123.1 | 77.0 | 1.60× |
| TTFT 后续轮 | 98 ms | 747 ms | 7.6× |
| decode 单请求 tok/s | 50.6 | 14.5–20.8 | 2.4–3.5× |

**下一步（已定位）**：decode 步时成了 wall 的主导项——8 会话 ~48 ms/步 × ~96 步 ≈ 4.6 s，占 7.54 s
wall 的 61%。设备侧按 roofline 估约 23 ms（权重读 1.6 GB ≈ 11 ms + 状态读回写回 400 MB ≈ 2.7 ms +
KV 125 MB ≈ 0.8 ms + attention/rule/conv/norm/head ≈ 8 ms），**即约 25 ms 是主机侧开销**：
hybrid 现在强制 eager（状态按 `req_pool_index` 索引、快照写回是条件分支、逐层 Python 调用）。
要把这 2 倍拿回来，得让 decode 稳态可进 CUDA Graph：把逐请求状态换成**按槽位的静态布局**
（图只依赖输入的槽位索引张量）+ 每 batch size 一张图。这是本轮之后的第一优先项。

## 无效与未采纳

| 尝试 | 结果 |
| --- | --- |
| decode wrapper `use_tensor_cores=True` | 20k 下 33.6 ms/step，**比默认 30.4 更慢**（decode 走回 prefill kernel，每步多 868 次调用） |
| `page_size` 16 → 64 | 30.4 → 30.8 ms/step，无差别 |
| depth 1 vs depth 0（graph 下） | 1161.5 vs 1181.1 tok/s，overlap 已是可选件 |
| RoPE 只跳过空 `cat` | 11.10 → 11.14 ms/step，墙钟无变化；**换成 triton 融合 kernel 后才见效** |
| 两个 GPU 测试文件同进程跑 | 第二个 engine 只剩 32 token KV（第一个不归还），会挂住；必须分进程跑 |

未做但已量化：剩余小 kernel 的融合（RoPE 已证明这条路有效）；`lm_head` 之外的权重量化（1.38 ms/step 的 `lm_head` 若走 int8 可省约 0.7 ms，约 6%）；chunked prefill（改善长 prefill 与 decode 混跑的公平性，不降单请求 TTFT）。

## 源码对照

| 改动 | 文件:行 | 符号 |
| --- | --- | --- |
| arena 环 / 结果槽 / future_map | `miniinfer/engine/rust_control_plane.py:162` / `:172` / `:176` | `arenas` / `future_map` / `_result_buffers` |
| plan / launch / commit / 驱动 | `miniinfer/engine/rust_control_plane.py:302` / `:329` / `:422` / `:492`, `:506` | `_plan` / `_launch` / `_commit` / `_drain_*` |
| device 侧 future 输入 | `miniinfer/engine/rust_control_plane.py:356`, `:399`；`miniinfer/engine/rust_binding.py:339` | device gather / scatter / `materialize(placeholder=)` |
| 页栅栏（staged / frontier / fenced） | `miniinfer-engine/src/kv.rs:106`, `:158`, `:417` | `KvPool` / `note_device_fence` / `reclaim_if_unused` |
| 按步数退休、计划前沿 | `miniinfer-engine/src/scheduler.rs:196`, `:245`；`src/fsm.rs:330`, `:347` | `Scheduler::step` / `note_plan` / `satisfied_running` / 幂等 `finish` |
| pyo3 栅栏 API、页不足异常 | `miniinfer-engine/src/py.rs:149`, `:253` | `enable_device_fence` / `device_fence` / `KvOutOfPages` |
| flashinfer plan 每步一次 | `miniinfer/layers/attention_backend/flashinfer_backend.py:67`, `:147`, `:320`, `:375` | `_metadata_epoch` / `_decode_plan_key` / `_prefill_plan_key` |
| graph replay 兼容无 request pool 批次 | `miniinfer/engine/cuda_graph_runner.py:362` | `CudaGraphRunner.replay` |
| 融合 RoPE（triton 路径 + 空 cat 跳过） | `miniinfer/layers/position_encoding.py:76-96`；`kernels/triton/rotary_embedding.py:81` | `RotaryEmbedding.forward` / `apply_rotary_embedding` |
| KV 按页预判驱逐 | `miniinfer/kvcache/kv_cache_manager.py:266`, `:631` | `prepare_for_extend` / `prepare_for_decode` |
| CuTe RoPE（TVM-FFI） | `kernels/csrc/ops/rope.cu`；`kernels/build.py`（CUTLASS 解析/arch）；`kernels/ops.py` | `rope` / `LaunchFull` / `LaunchPartial` |
| store_kv_cache 的 CuTe 行宽分派 | `kernels/csrc/ops/store_kv_cache.cu` | `StoreKVCacheCuteKernel` / `LaunchStoreKVCacheCute` |
| 模型侧接入与回退开关 | `miniinfer/layers/position_encoding.py:66-90` | `_cuda_rope()` / `MINIINFER_DISABLE_CUDA_ROPE` |
| CuTe GEMM（小 M 流式 GEMV + 大 M collective） | `kernels/csrc/ops/gemm.cu`；`kernels/ops.py` | `GemvKernel` / `TiledConfig` / `Gemm` / `gemm` |
| 模型侧 GEMM 分派 | `miniinfer/layers/linear.py:9-35` | `_cuda_gemm()` / `GEMM_BACKEND`（auto=cuBLAS，cuda=自研，torch=从不，int8/quant=量化内核） |
| 工具与用例 | `benchmark/profile_rust_overlap.py`、`benchmark/bench_gsm8k.py`、`benchmark/bench_cuda_ops.py`、`tests/test_rust_gpu_e2e_graph.py`、`tests/unittests/test_cuda_kernels.py`、`tests/unittests/test_kv_cache_page_eviction.py` | — |

## 复现命令

```bash
# 短上下文 before/after（graph 路径）
.venv/bin/python benchmark/profile_rust_overlap.py --cuda-graph --depth 1 \
    --requests 16 --prompt-len 64 --max-new 32 --max-seqs 16 --top-kernels 12

# 1k/1k 与 2k/1k（真实步时用 --no-profile；同窗口 A/B 用 git stash 交替）
.venv/bin/python benchmark/profile_rust_overlap.py --cuda-graph --no-profile \
    --requests 1 --prompt-len 1024 --max-new 1024 --max-seqs 4 --max-context-len 4096

# 20k 长上下文
.venv/bin/python benchmark/profile_rust_overlap.py --cuda-graph --requests 1 \
    --prompt-len 20000 --max-new 32 --max-seqs 4 --max-context-len 20480

# GSM8K 100 题（两个引擎）
.venv/bin/python benchmark/bench_gsm8k.py --backend rust --limit 100 --cuda-graph
.venv/bin/python benchmark/bench_gsm8k.py --backend python --limit 100 --cuda-graph

# kernel 子项目：构建 + 单测 + rope 的 A/B（CuTe vs triton）
python kernels/build.py
.venv/bin/python -m pytest -q tests/unittests/test_cuda_kernels.py
MINIINFER_DISABLE_CUDA_ROPE=1 .venv/bin/python benchmark/profile_rust_overlap.py --cuda-graph \
    --no-profile --requests 16 --prompt-len 704 --max-new 256 --max-seqs 16 --max-context-len 1024

# 算子微基准：rope / store_kv_cache / gemm 各自 vs 基线（eager 与 CUDA Graph 两档）
.venv/bin/python benchmark/bench_cuda_ops.py
.venv/bin/python benchmark/bench_cuda_ops.py --op gemm --rows 1 16 64 512 --dtype bfloat16

# GEMM 后端 A/B（auto / cuda / torch）的端到端与精度
.venv/bin/python benchmark/bench_gsm8k.py --model /home/lzy/models/Qwen3-0.6B --limit 100 --dtype bf16

# KV 8bit（fp8 e4m3 存储 + flashinfer 反量化）的容量与精度
MINIINFER_KV_DTYPE=fp8 MINIINFER_KV_SCALE=1.0 .venv/bin/python benchmark/bench_gsm8k.py \
    --model /home/lzy/models/Qwen3-0.6B --limit 100 --output benchmark/results/gsm8k100_kvfp8.json

# hybrid decode 的步时/launch 数（--profile-steps 0 = 不挂 profiler 的真实步时）
.venv/bin/python benchmark/profile_qwen35_hybrid.py --model /home/lzy/models/qwen3.5-0.8B \
    --sessions 8 --profile-steps 0 --output results/profile_qwen35_08b.json

# hybrid 的 agent 多轮（改动前后同一命令）
MINIINFER_GEMM_BACKEND=int8 .venv/bin/python benchmark/bench_agent_multiturn.py \
    --model /home/lzy/models/qwen3.5-0.8B --sessions 8 --turns 3 --max-new 32 --max-seqs 8

for b in torch auto cuda; do MINIINFER_GEMM_BACKEND=$b .venv/bin/python benchmark/bench_gsm8k.py \
    --backend python --limit 100 --cuda-graph --max-seqs 16; done
```

> 上述数字属于「8 GB 笔记本 GPU + 0.6B fp16 + 各自注明的工作负载」；本机还会随负载降频，只能用同窗口 A/B 比较。