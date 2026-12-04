# MiniInfer

<div align="center">

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://isocpp.org/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**轻量级高性能 LLM 推理引擎：Pytorch 执行 + C++ 调度网络推理引擎**

</div>

---

## 核心特性

- **C++ 零依赖控制面（`csrc/scheduler`）**：FSM 请求生命周期、多组缓存协调（`kFull` / `kSlidingWindow` / `kMambaState`）、LCM 父块 `BlockPool`、前缀缓存与命名空间隔离、COW 零拷贝 `block_tables`。
- **`CacheArena`（`miniinfer/kvcache/cache_arena.py`）**：按所有缓存组单块字节数的最小公倍数（LCM）在 GPU 上**一次性分配单块连续 `uint8` 缓冲**，Full KV / SWA KV / GDN 递归状态全为 strided 零拷贝视图，跨组容量自由浮动、零搬迁，`zero_blocks` 按 `fresh_blocks_to_zero` 精准清零。
- **单线程 ZOS Overlap（`overlap_depth=1`）+ 双级 CUDA Graph**：
  - Decode 走整模型 `CudaGraphRunner`（1 次 graph launch 跑完所有层）+ GPU 驻留 `_future_token_buf` + 双槽 pinned D2H ring（零隐式 CUDA 同步）；
  - Prefill / Chunked Prefill / Mixed 走 SGLang 风格 **Breakable (Piecewise) CUDA Graph**（在动态 FlashInfer Attention 处断图，其余算子全部进图）。
- **零三方依赖 C++20 HTTP/1.1 + SSE 服务（`csrc/server`）**：`epoll + SO_REUSEPORT + eventfd` + 16 KB 用户态写缓冲合包，支持 HTTP/1.1 Keep-Alive、Chunked SSE、`EPOLLRDHUP` 即时中断取消，并内置单文件离线 **Chat Web UI**（实时展示 TTFT / ITL / 吞吐 / 耗时）。

---

## 性能对比：MiniInfer vs vLLM 0.31.0

> 测试环境：NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB)（`max_tokens=128`，`temperature=0.0`，`ignore_eos=true`，`max_context_len=1024`，`gpu_memory_utilization=0.80`，两侧均开启 Prefix Cache / Overlap / CUDA Graph 等全部默认优化）。

<div align="center">

![MiniInfer vs vLLM Benchmark](docs/img/miniinfer_vs_vllm_2026.png)

</div>

### 1. Qwen3-0.6B（Dense，fp16，`max_num_seqs=64`）

| 并发 (请求数)     | 引擎          | Output tok/s |       对比 | TTFT P50 / P99 (ms) | ITL P50 / P99 (ms) | E2E P50 (ms) |
| :---------------- | :------------ | -----------: | ---------: | ------------------: | -----------------: | -----------: |
| **c=1** (4 req)   | **MiniInfer** |    **144.4** | **+11.5%** |   **16.56 / 18.32** |    **6.38 / 9.36** |    **891.2** |
|                   | vLLM 0.31.0   |        129.5 |      1.00× |       16.76 / 18.07 |        7.40 / 9.62 |        969.7 |
| **c=16** (32 req) | **MiniInfer** |  **1,933.9** |  **+9.4%** |   **35.15 / 38.54** |   **7.90** / 13.24 |  **1,064.0** |
|                   | vLLM 0.31.0   |      1,768.4 |      1.00× |       43.80 / 44.06 |   8.69 / **10.87** |      1,167.8 |
| **c=64** (64 req) | **MiniInfer** |  **5,539.7** | **+32.4%** |   **68.63 / 69.88** |  **10.93 / 14.78** |  **1,464.3** |
|                   | vLLM 0.31.0   |      4,183.3 |      1.00× |     118.55 / 133.75 |      14.47 / 19.10 |      1,941.8 |

- **资源占用与启动**：MiniInfer 常驻内存 **1.98 GiB**（vLLM **3.42 GiB**，**−42%**），启动约 **8 s**（vLLM **52 s**，含预热）。

### 2. Qwen3.5-0.8B（Hybrid：6 Full + 18 Gated DeltaNet，bf16，`max_num_seqs=16`）

| 并发 (请求数)     | 引擎                                             |       Output tok/s | TTFT P50 / P99 (ms) | ITL P50 / P99 (ms) | E2E P50 (ms) |     Host RSS |
| :---------------- | :----------------------------------------------- | -----------------: | ------------------: | -----------------: | -----------: | -----------: |
| **c=1** (4 req)   | **MiniInfer (CacheArena + Varlen + Decode/Breakable CG)** | **106.9 (+15.6%)** |       56.06 / 59.03 |   **8.96 / 10.30** |  **1,200.8** | **3.44 GiB** |
|                   | vLLM 0.31.0 (Hybrid CG)                                   |               92.5 |   **53.26 / 53.37** |      10.20 / 15.98 |      1,402.0 |     4.12 GiB |
| **c=8** (16 req)  | **MiniInfer (CacheArena + Varlen + Decode/Breakable CG)** | **701.9 (+11.7%)** | **106.73 / 133.05** |  **10.56 / 11.83** |  **1,474.8** | **3.44 GiB** |
|                   | vLLM 0.31.0 (Hybrid CG)                                   |              628.1 |     146.04 / 152.52 |      11.78 / 14.37 |      1,683.2 |     4.12 GiB |
| **c=16** (32 req) | **MiniInfer (CacheArena + Varlen + Decode/Breakable CG)** | **1,248.7 (+9.4%)** |  **73.36 / 107.43** |  **12.12 / 14.60** |  **1,671.1** | **3.44 GiB** |
|                   | vLLM 0.31.0 (Hybrid CG)                                   |            1,141.7 |     135.08 / 138.02 |      13.10 / 14.69 |      1,803.0 |     4.12 GiB |

> **说明**：MiniInfer 的 Qwen3.5 基于统一 `CacheArena` 双组（`full_kv pack=201` + `gdn_state pack=2`）、原位零搬运 Triton GDN Decode 核、Varlen 批量 GDN Prefill（单次 Triton conv1d + 按 checkpoint 波次批处理 FLA `chunk_gated_delta_rule`）、Hybrid Decode CUDA Graph 与 Hybrid Breakable CUDA Graph，相比早期 eager 基线提速 **3.1–3.8×**，三档并发的**吞吐（+9.4% ~ +15.6%）、Decode ITL（8%–14% 更快）、E2E 延迟及 `c=8/16` TTFT（最高 1.84× 更快）全面领先 vLLM 0.31.0**，同时内存更低（3.44 vs 4.12 GiB）。

---

## 架构概览

```
  Browser / OpenAI Client (HTTP/1.1 Keep-Alive + Chunked SSE)
        │  TCP 0.0.0.0:8000 (epoll + SO_REUSEPORT + 16KB 写缓冲合包)
        ▼
  csrc/server (HttpServer) + csrc/tokenizer (StreamDetokenizer)
        │  zero-GIL
        ▼
  LLMEngine ──► CppControlPlane (ZOS overlap_depth=1, pinned ring)
        │            ├── csrc/scheduler (C++20 FSM / Coordinator / LCM BlockPool)
        │            └── ModelRunner (FlashInfer + Decode CG + Breakable CG)
        │                     └── CacheArena (单块连续 uint8 GPU buffer + strided 视图)
        └── Models: Qwen2 / Qwen3 / Qwen3.5 (Full + Gated DeltaNet Hybrid)
```

### 核心文档
- [C++20 调度器优化与 ZOS Overlap 实测](docs/C++调度器_分块Prefill与缓存协调性能优化.md)
- [网络库选型与实测对比（Proxygen / Folly / cppzmq / 裸 epoll）](docs/网络库选型与性能优化_Proxygen_Folly_ZMQ_裸Epoll实测对比.md)

---

## 快速开始

### 1. 构建 C++20 扩展（零外部依赖，无需 vcpkg）

```bash
cmake -S csrc -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=clang++ -DPython3_EXECUTABLE=.venv/bin/python
cmake --build build/cpp --parallel 4
```

### 2. 一键启动服务 + 内置 Chat 页面

```bash
# 启动 Qwen3-0.6B（或传入 /path/to/qwen3.5-0.8B --dtype bfloat16）
bash scripts/start_server.sh <model_path> 8000
```

启动后浏览器直接打开 **`http://127.0.0.1:8000/`** 即可进行流式对话并查看实时 **TTFT / ITL / 吞吐 / 耗时**；同时也兼容标准 OpenAI API（`/v1/chat/completions`、`/v1/completions`、`/v1/models`、`/health`）。

### 3. Python API 调用

```python
from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils import SamplingParams

with LLMEngine(
    model="/path/to/Qwen3-0.6B",
    max_num_seqs=64,
    max_context_len=2048,
) as engine:
    outputs = engine.generate(
        prompts=["Explain paged attention in two sentences:"],
        sampling_params=SamplingParams(max_tokens=128, temperature=0.0),
    )
    print(outputs[0]["text"])
```

---

## 项目结构

```
csrc/
├── scheduler/    # C++20 调度器、LCM BlockPool、PrefixIndex、CacheCoordinator
├── server/       # C++20 epoll + SO_REUSEPORT HTTP/1.1 + Chunked SSE 服务
├── tokenizer/    # C++20 流式 Detokenizer
└── frontend/     # C++20 ChatTemplate + Reasoning/Tool 解析器
miniinfer/
├── engine/       # llm_engine / cpp_control_plane / model_runner / cuda_graph_runner / breakable_cuda_graph_runner
├── kvcache/      # cache_arena.py（唯一统一 uint8 GPU CacheArena）
├── layers/       # FlashInferBackend / AttentionImpl / RMSNorm / RoPE / Sampler
├── models/       # fused_qwen2 / fused_qwen3 / fused_qwen3_5
└── server/       # cpp_http_server / cpp_frontend
scripts/
├── serve.py          # OpenAI API + Chat UI 服务入口
└── start_server.sh   # 一键构建并启动脚本
chat_ui.html          # 单文件离线流式 Chat 页面（含 TTFT/ITL/吞吐监控）
```

---

## 致谢

- [vLLM](https://github.com/vllm-project/vllm) — PagedAttention、Continuous Batching
- [SGLang](https://github.com/sgl-project/sglang) — Overlap Scheduling、Breakable Piecewise CUDA Graph
- [TokenSpeed](https://github.com/LightSeek) — 统一 `CacheArena`、多组 LCM `BlockPool` 设计理念
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) / [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) — Attention & Gated DeltaNet Kernel

## License

MIT
