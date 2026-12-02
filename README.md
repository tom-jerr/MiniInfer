# MiniInfer

<div align="center">

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**一个从零开始构建的轻量级高性能 LLM 推理引擎**

</div>

---

## 项目简介

MiniInfer 是一个学习性质的大语言模型推理引擎，默认由 Rust 调度、PyTorch 执行模型，包含 Paged KV Cache、Continuous Batching、Decode CUDA Graph、Overlap Scheduling、FlashInfer attention 和 Qwen3-MoE 支持。目标是在保持代码可读性的前提下，用实测验证推理优化。

## 当前生产入口（2026-10-19）

`LLMEngine` 默认且仅使用 Rust 调度、KV 页账本和 prefix index；Python 负责模型、CUDA 存储、streams/events 与采样。

- **当前生产架构图与 depth-1 执行时序图**（源码口径，Mermaid）见[迁移与性能验收](docs/Rust默认生产路径_迁移与性能验收.md)开头；设备缓存搬页的可选独立 maintenance stream 与物理 lease 见[第二阶段报告](docs/独立维护流_物理Lease与性能验收.md)。
- **下一步 Host L2 与 hybrid 联合缓存的设计**（提案、未实现、本轮不含 runtime 变更）见[下一阶段设计](docs/Rust_KV_offload与hybrid_cache_下一阶段设计.md)。

**硕士论文方向的实现与实验材料（2026-10-19）**：方案与进展见
[实施方案](docs/面向多轮智能体的混合大模型前缀状态_硕士论文实施方案.md)；C1 的独立量化沙箱
（预注册 `PREREGISTRATION.md`、结题 `REPORT.md`、码流/实验代码、综述与逐篇笔记）在 `experiments/quantization/`；
C2（质量/不确定性约束的完整前缀恢复或重算）与 C3（联合外置系统）的实现、证据和剩余门见
[C2 联合决策](docs/C2_重要性与量化_丢弃_外置联合决策计划.md) 与
[C3 结果](docs/C3_系统实现与有效性验证_实施结果.md)；三项贡献的门禁结论、停止规则和复现命令见
[阶段验收与复现清单](docs/硕士论文_最终验收与复现清单_2026-10-19.md)。当前 experimental hybrid host 路径可在一个
pinned arena 中联合保存并恢复 KV 页与 checkpoint；state 支持 raw、packed4/6 和 artifact-bound
mixed46，严格测试会先删除 device KV，再要求两类 H2D 和恢复计数非零。C2 提供 off/shadow/enforce；
修复后 20 组 mixed46 ABBA 全部 token 一致；两项中位数区间通过 3% 门，但预定均值区间均未通过。flash（L3）保持拒绝。
- 先构建扩展：

```bash
cargo build --release --features python --manifest-path miniinfer-engine/Cargo.toml
```

旧 Python 控制面（`LLMEngine`/`Scheduler`/`PrefillAdder`/`OverlapExecutor`/`FutureMap`/crash logger）整体冻结为
`docs/reference/python_*.py` 的逐行注释快照，只由 `benchmark/python_reference.py` 校验 SHA256 后重建，用于差分对照；
生产包不再包含 Python 控制面。当前支持 dense / hybrid 的设备层 prefix cache、逐步/流式 API、同步与 depth-1 overlap、
decode CUDA graph；chunked prefill 已接入 Rust 增量预算与页分配，中间 chunk 不采样，hybrid 混合包按 decode/prefill
两个 wave 执行，`max_tokens=0` 可预热缓存。**ZMQ 多进程、`use_multiprocess`、Python 调度器与旧 piecewise prefill
graph 已删除**：相关参数不再存在（传入未知参数直接 `TypeError`）。host KV/checkpoint 已有 opt-in 的
dense 与 hybrid experimental 路径；hybrid 联合路径要求同边界 KV＋state，并在消费前等待两类完成。
仍拒绝的是 **flash（L3）** 等未完成组合（能力门禁见 `miniinfer/config/engine/capabilities.py`）。底层共享物理 lease 已接通，
显式 coarse 搬页仍有维护窗口。测试与限定负载性能见[迁移报告](docs/Rust默认生产路径_迁移与性能验收.md)；
性能优化的继续/停用/冻结裁决见[裁决记录](docs/性能优化裁决_继续_停用与冻结.md)；下方性能表保持原实验口径（见该节说明）。

chunked prefill + overlap + HiCache 的完整方案、GPU metadata executor 取舍及 corner case 验收矩阵见[设计评审](docs/Rust_ChunkedPrefill_Overlap_HiCache_设计与审查.md)。已实现能力、模型测试和未完成门禁见[重构进度](docs/Rust_ChunkedPrefill_Overlap_HiCache_重构进度.md)；尚未通过全部场景的性能验收。

## 性能对比

> 本节数字是**历史口径**：A100-80GB、FA2 后端、旧 Python 调度路径，与当前源码/本机 4060 不可直接比较；当前源码的限定负载验收见[迁移报告](docs/Rust默认生产路径_迁移与性能验收.md) §6 与 `docs/性能优化裁决_继续_停用与冻结.md`。文中提到的 prefill Breakable CUDA Graph 等开关随旧代码一起删除，不再是可运行模式。

### MiniInfer vs vLLM（Qwen3-0.6B, FA2, A100-80GB）

<div align="center">

![Performance Comparison](docs/img/perf_comparison.png)

</div>

### 初版 vs 优化后

| 负载 | MiniInfer 初版 | MiniInfer 优化后 | vLLM (FA2) |
|---|---|---|---|
| 256 seq × 1024 out（均衡） | 6,422 tok/s | **8,420 tok/s** | 10,136 tok/s |
| 128 seq × 1024 out（decode-heavy） | 7,233 tok/s | **14,053 tok/s** | 14,359 tok/s |
| 256 seq × 1024 out（decode-heavy） | KV 不足 | **17,369 tok/s** | 16,333 tok/s |
| 256 seq × 256 out（短序列） | — | **10,552 tok/s** | 10,050 tok/s |

> **decode-heavy 场景（长输出）当年的 MiniInfer 优化后反超 vLLM**。当时还接过 opt-in 的 prefill Breakable CUDA Graph（匹配桶时 prefill 步时 3.9×，代价是每桶 0.6–1.6 GB 常驻显存）；该实现已随旧控制面删除，保留此记录只为说明当年的收益口径。

### 优化历程

| 优化项 | 效果 |
|---|---|
| 消除 decode 热路径 boolean-index / allocator 同步 | CPU 1405ms → 778ms（+81% @32seq） |
| Sampler 分级路由（temp>0 用 flashinfer 融合采样） | 10× 快于 float32 Gumbel-max |
| 修复每步 O(seq_len) detokenization | decode-heavy 7,233 → 14,053 tok/s（+94%） |
| KV 利用率 0.6 → 0.9（与 vLLM 一致） | 256 seq × 长序列不再 KV 耗尽 |
| FlashInfer backend 修复（layout/page-index/graph） | 全规模正确，设为默认 backend |
| Overlap + CUDA-graph 流竞态修复 | `schedule_stream.wait_stream(forward_stream)` |

## 架构设计

```
                    ┌──────────────────────────────────────────────┐
  Client ──────────►│  LLMEngine (Python)                          │
                    │  ├ preflight   capabilities.resolve_execution│
                    │  ├ Rust plane  FSM / Scheduler / KvPool /    │
                    │  │             Radix / PhysicalPlacement     │
                    │  ├ ModelRunner CUDA Graph / FlashInfer       │
                    │  ├ KV storage  Physical CUDA tensors         │
                    │  │             (KVCacheManager storage_only) │
                    │  └ Detokenizer Offset-based incremental      │
                    └──────────────────────────────────────────────┘
       Python 入口 ── tokenizer / API ──► Rust 计划（ABI7 行 + SoA v1）
                    ──► RustControlPlane（arena ring、metadata H2D、
                        placement、forward、采样）──► accepted 回执
```

当前源码对应的**架构图与时序图**（Mermaid，含 depth=1 流水、取消与容量压力分支）在[迁移与性能验收](docs/Rust默认生产路径_迁移与性能验收.md)开头；下一步 Host/Flash serving 的设计图是提案，见 `docs/Rust_KV_offload与hybrid_cache_下一阶段设计.md`。

### 核心组件

| 组件 | 文件 | 说明 |
|---|---|---|
| **LLMEngine** | `engine/llm_engine.py` | 默认 Rust 控制面入口，Python 分词、模型执行和结果交付 |
| **Scheduler** | `miniinfer-engine/src/scheduler.rs` | Rust 调度、chunked prefill、执行 receipt 和页账本 |
| **ModelRunner** | `engine/model_runner.py` | 模型前向 + 采样 + CUDA Graph |
| **KVCacheManager** | `kvcache/kv_cache_manager.py` | `storage_only=True`：只提供物理 CUDA KV 张量，没有 Python page allocator 或 radix |
| **RustControlPlane** | `engine/rust_control_plane.py` | 原生 SoA packet、future token map、arena ring、forward 与维护流 |
| **CudaGraphRunner** | `engine/cuda_graph_runner.py` | Decode CUDA Graph 捕获/重放（power-of-2 batch size） |

### Attention Backend

| Backend | 说明 |
|---|---|
| **FlashInfer** (`BatchDecodeWithPagedKVCacheWrapper`) | vLLM-grade paged decode，`use_cuda_graph=True`，无 page_size 约束 |

### 支持模型

| 模型 | 文件 | 说明 |
|---|---|---|
| Qwen2 | `models/fused_qwen2.py` | 融合 QKV / Gate-Up |
| Qwen3 | `models/fused_qwen3.py` | QK-Norm + 独立 head_dim |
| Qwen3-MoE | `models/fused_qwen3_moe.py` | FusedMoE（TP/EP 保留，去量化），移植自 nano-vllm |
| Qwen3.5（hybrid） | `models/fused_qwen3_5.py` | 32 层里 24 层是 gated DeltaNet 线性注意力、8 层 full attention；full-attention 层走 paged KV，递归/conv 状态按请求维护，前缀复用 = min(页命中, 状态快照边界)，见 `docs/混合模型_KV与递归状态共存的缓存设计.md`；decode 图化与批量 prefill 的实现/踩坑见 `docs/hybrid_decode图化与批量prefill_实现与踩坑.md`。decode 走「批量 + 融合算子」路径（可选依赖 `flash-linear-attention`，缺省自动回退），8 会话聚合 166 tok/s，见性能复盘的优化 10 |

> **KV cache 8 bit**（`MINIINFER_KV_DTYPE=fp8`，默认 `auto`）：存储精度与模型 dtype 解耦，
> 写入做 `k/scale → e4m3`、读取由 flashinfer 的 `k_scale/v_scale` 在 kernel 内反量化，
> 同一笔显存预算的 KV token 容量翻倍。**代价已实测**：0.6B 上 GSM8K-100 0.380 → 0.230
> （e4m3 只有 3 位尾数，且需要校准 scale 才谈得上可用），默认不开，详见
> `docs/KV量化_int方案与堆栈适配评估.md`。
>
> **GDN / 线性注意力状态精度**（hybrid）：`MINIINFER_GDN_STATE_DTYPE=fp32|bf16|fp16|fp8`
> 控制运行态递归状态的存储精度（误差每步回到递推里，掉点见性能复盘优化 12）；
> `MINIINFER_HYBRID_STATE_COMPRESS=int8` 只压缩**快照**（运行态保持全精度，误差只在存取各一次），
> 0.8B 每槽 18.84 → 5.49 MiB。hybrid 的开关还有 `MINIINFER_HYBRID_FLA=0`（回退 torch 参考实现）、
> `MINIINFER_HYBRID_BATCHED_PREFILL=0`（prefill 回退逐序列）、`MINIINFER_HYBRID_STATE_SLOTS`（快照槽位数）。
>
> **int8 权重**（`MINIINFER_GEMM_BACKEND=int8|quant`）：加载后逐张量把投影换成 int8 + per-channel
> scale（`quantize_weight_in_place_()`），前向走 W8A16 dequant / W8A8 内核。4B 文本塔 9.0 GB bf16 →
> 5.10 GB，8 GB 笔记本卡上可跑（GSM8K-100 = 0.76、10.4 tok/s decode；KV 池只剩 ~10k token，`max_num_seqs` 必须小）。

### 推理模式

当前只有单进程：Rust 控制面与 ModelRunner 同进程，overlap 由 `in_flight_depth`（0/1）决定。旧的 ZMQ 多进程流水线
（Tokenizer / EngineCore / Detokenizer）已连代码一起删除，`use_multiprocess` 不再是参数；host KV/checkpoint
为 opt-in experimental 路径，flash 仍由能力门禁在加载权重前拒绝。

## 快速开始

```python
from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils import SamplingParams

with LLMEngine(
    model="/path/to/Qwen3-0.6B",
    max_num_seqs=256,
    max_context_len=4096,
) as engine:
    outputs = engine.generate(
        prompts=["Hello, how are you?"],
        sampling_params=SamplingParams(max_tokens=128, temperature=0.7, seed=42),
    )
    print(outputs[0]["text"])
```

`stream_generate` 走同一条 Rust 执行/提交队列，逐步产出 `StepOutput`；`max_tokens=0` 可用于只预热前缀缓存。可运行示例见
[`examples/minimal_engine.py`](examples/minimal_engine.py)。

### Benchmark

```bash
# 吞吐对比（本仓库 0.6B 工作负载）
PYTHONPATH=. python benchmark/bench_miniinfer.py --model /path/to/model --num-seqs 256

# agent 多轮 / GSM8K 口径见 benchmark/ 下对应 harness 的 --help
python benchmark/bench_agent_multiturn.py --help
python benchmark/bench_gsm8k.py --help
```

> `benchmarks/benchmark_vllm.py` 已不在本仓库（下方 vLLM 对比是历史 A100 口径）；仓库内保留的是 `benchmark/bench_nanovllm.py` 等对照脚本。

## 本机实测与设计文档（`results/`，不随仓库分发）

`results/` 在 `.gitignore` 里：下列文件只存在于本机工作区，干净检出无法打开这些链接，需要按文档里的命令重跑才能复现数字。

- `results/llama_cpp_vs_miniinfer_agent.md`：**llama.cpp vs MiniInfer** 在 τ-bench agent 多轮数据上的实测对比
  （同模型/同 GPU/同并发；命中率、TTFT、吞吐、KV q8_0、KV 放主机内存、4B 端侧容量）。
- `results/论文构思_EdgeAgent-KV_端侧Agent推理加速.md`：面向 Agent 多轮端侧推理的论文构思（KV/状态换出 +
  量化 + 拷贝调度协同），含 130+ 篇核对过的一手文献与成本模型。
- `results/rust_migration/`：设备层迁移的原始 A/B JSON 与门禁摘要（[迁移报告](docs/Rust默认生产路径_迁移与性能验收.md) §5 引用）。

## 项目结构

```
miniinfer/
├── config/          # EngineConfig + 模型 Config（Qwen2/Qwen3/Qwen3-MoE/Qwen3.5）
│   └── engine/      # capabilities.py：加载权重前的能力门禁
├── engine/
│   ├── llm_engine.py          # 唯一入口（Rust 控制面）
│   ├── rust_control_plane.py   # Rust packet / overlap / 维护流
│   ├── model_runner.py         # 模型前向 + 采样 + CUDA Graph
│   ├── cuda_graph_runner.py    # Decode CUDA Graph
│   ├── placement_executor.py   # bind / move 在有序 forward stream 上执行
│   ├── physical_leases.py      # 逐资源 lease（身份 vs 完成）
│   ├── metadata_executor.py    # 原生 SoA metadata v1 视图
│   └── detokenizer.py          # 增量 detokenize
├── layers/
│   ├── attention_backend/      # FlashInfer + 实验性 int8 KV 后端
│   ├── fused_moe/              # FusedMoE（grouped GEMM，TP/EP）
│   └── ...                     # RMSNorm / RoPE / Sampler / Embedding
├── models/                     # fused_qwen2 / fused_qwen3 / fused_qwen3_moe / fused_qwen3_5
├── scheduler/                  # scheduler_batch.py：ForwardBatch / Req 数据结构（调度决策在 Rust）
├── kvcache/                    # 物理 KV storage、StatePool、unified pool、tier/transfer
├── loader/                     # 多线程权重加载
└── utils/                      # logger / profiler / sampling_params / request_validation
```

Rust 控制面在 `miniinfer-engine/`（`fsm / scheduler / kv / radix / placement / leases / tier / arena / metadata`），
CUDA 算子在 `kernels/`（TVM-FFI + CuTe）。

## 致谢

- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention、Continuous Batching
- [SGLang](https://github.com/sgl-project/sglang) — Overlap Scheduling、Radix Cache
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) — FusedMoE 实现、Logger 设计
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) / [FlashInfer](https://github.com/flashinfer-ai/flashinfer) — Attention Kernel

## License

MIT
