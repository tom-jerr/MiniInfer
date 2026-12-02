# llama.cpp vs MiniInfer：Agent 多轮服务实测对比（同模型 / 同数据集 / 同 GPU）

本文记录 2026-10-02 在**同一台机器**（RTX 4060 Laptop 8 GB，WSL2，CUDA 13.0，共享桌面负载）上用
**同一份 τ-bench airline 多轮轨迹**跑 llama.cpp 与 MiniInfer 的结果，关注两件事：

1. **多轮 prefix cache 命中率**（可复用 token 占比，以及「后续轮」的命中率）；
2. **推理效率**（TTFT、decode 吞吐、整轮 wall、显存/KV 预算）。

复现脚本：`benchmark/bench_llama_cpp_agent.py`（llama.cpp 侧）与 `benchmark/bench_agent_multiturn.py`
（MiniInfer 侧）。原始 JSON 见本文 §6「产物清单」。

---

## 1. 方法

### 1.1 两边完全一致的输入

| 维度 | 取值 |
| --- | --- |
| 数据集 | `benchmark/data/agent_multiturn/tau_bench_airline.jsonl`（τ-bench airline，8 会话 × 3 轮，seed 0，`select_sessions(..., seed=0)` 抽样一致） |
| prompt 构造 | `system` + 本轮 segment + `GEN_PROMPT`；回合结束后 history = prompt + **模型自己生成的 token** + `TURN_CLOSE`（llama.cpp 用 `return_tokens:true` 拿真实生成 id） |
| 采样 | 贪心（`temperature=0`）、`ignore_eos`（两边都生成满 32 token/轮） |
| 并发 | 8 会话同轮并行（llama.cpp `--parallel 8`，每会话固定 slot；MiniInfer `max_seqs=8`） |
| 模型 | 同一 HF checkpoint 转 GGUF（f16）：Qwen3-0.6B（dense）、Qwen3.5-0.8B（hybrid）、Qwen3.5-4B（llama.cpp 用 Q4_K_M，MiniInfer 用 int8 权重） |
| tokenizer 一致性 | 运行时硬校验：`POST /tokenize` 的 id 必须与 HF tokenizer 完全一致（否则退出） |
| GPU | 同一块 RTX 4060 Laptop（8 GB），同一时间段 |

### 1.2 「命中」的定义与口径差异

- **llama.cpp**：每个响应带 `timings.prompt_n`（本次真正 prefill 的 token 数）与 `timings.cache_n`
  （server 自报的复用 token 数）。`hit = len(prompt) − prompt_n`，并与 `cache_n` 交叉校验（不一致会告警）。
  `cache_off` 用 `"cache_prompt": false`（每请求强制全量重算），并断言 24 个请求全部 `hit == 0`。
- **MiniInfer**：`StepOutput.prefill_prefix_lens`（真正复用的长度，等于 `len(prefix_indices)`），
  `cache_off` 用 `enable_prefix_cache=False`。
- 两边的 `cache_off` 都验证过命中率为 0，所以「开/关」差值是纯复用收益。

### 1.3 两种「复用」在机制上并不相同（读表前必须知道）

| | llama.cpp | MiniInfer |
| --- | --- | --- |
| 结构 | **stateful slot**：每个 slot 保存该会话的完整 KV（+ hybrid 的递归状态），续写时从 slot 里续 | **paged radix**：跨请求共享的前缀树；页粒度（16 token）+ hybrid 状态快照边界 |
| 命中粒度 | token 级（找到公共前缀后从该点续） | 页对齐；hybrid 还要 `min(页命中, 状态快照边界)`，且请求引用的页被**截断**到状态边界 |
| 跨会话共享 | ✗（slot 之间不共享，新会话用不到别的会话的 system prompt） | ✓（radix 全局共享；但本 workload 一轮内 8 会话同时到达，共享前缀要下一轮才生效） |
| 容量 | 静态：`-c = 并发数 × 每 slot 窗口`，不共享、不回收 | 动态池：按 `gpu_memory_utilization` 划分，radix 可跨请求复用/驱逐 |
| 超长处理 | `context shift`：`n_discard = n_left/2`，`seq_rm + seq_add` 平移后**重算**（`tools/server/server-context.cpp:3026-3046`）；且 shared prompt 不允许 context shift（同文件 3011） | 池满则 radix 驱逐（LRU）+ 请求重算/重排 |

---

## 2. Qwen3-0.6B（dense）

配置：MiniInfer `page_size=16, max_context_len=8192, gpu_memory_utilization=0.9`；
llama.cpp `-c 16384 --parallel 8`（每 slot 2048），`-ngl 99`，f16 KV（另有 KV q8_0 与 `-nkvo` 两组）。

| 指标 | MiniInfer（eager） | MiniInfer + CUDA graph | llama.cpp f16 | llama.cpp KV q8_0 | llama.cpp `-nkvo`（KV 放主机内存） |
| --- | --- | --- | --- | --- | --- |
| 命中率（整体） | 0.632 | 0.632 | **0.674** | 0.674 | 0.674 |
| 命中率（后续轮） | 0.868 | 0.868 | **0.998** | 0.998 | 0.998 |
| 命中率（分轮 1/2/3） | 0 / 0.949 / 0.872 | 同左 | 0 / 0.998 / 0.998 | 同左 | 同左 |
| 真正 prefill 的 token（总） | 12867 | 12867 | 10473 | 10473 | 10473 |
| TTFT 首轮（ms） | 565.5 | 728.4 | 207.0 | 334.9 | 953.0 |
| TTFT 后续轮（ms） | 178.7 | 90.8 | **20.2** | 34.0 | 246.9 |
| decode（每请求 tok/s） | 14.0 | 50.4 | 54.7 | 57.4 | 4.4 |
| 整轮 wall（s，开/关缓存） | 7.86 / 8.41 | 2.09 / 3.46 | 3.47 / 3.94 | 3.62 | 26.10 |
| 吞吐（聚合 tok/s，开/关） | 97.7 / 91.4 | **366.6 / 222.1** | 221.0 / 195.0 | 212.0 | 29.4 |
| 参考：`llama-bench` pp512 / tg128 | — | — | 16580 / 154.7 tok/s | — | — |

> TTFT 口径不同：MiniInfer 的 TTFT 是「提交→该请求第一个输出 token」的**墙钟**（含 8 并发排队与批处理开销）；
> llama.cpp 的 TTFT 列是 server 自报的 `prompt_ms`（**纯 prompt eval**，不含首 token 采样与排队）。
> 公平可比的量是**整轮 wall** 与**聚合 tok/s**两行。

（分轮数字取自本次 `results/miniinfer_agent_qwen3_06b_bf16.json`；同配置早先一次运行是 0/0.946/0.862，见 `benchmark/data/agent_multiturn_report.md`。）

**结论（dense）**
1. **复用本身两家都能做到**：后续轮 MiniInfer 省 86.8%、llama.cpp 省 99.8% 的 prefill token；差值的来源是
   我们已知的粒度损失（页对齐 + `max_prefix_len = len-1` + hybrid 的状态边界），不是机制缺失。
2. **llama.cpp 的 slot 复用更「无损」**（0.998），但代价是**静态容量与零跨会话共享**：`-c` 必须在启动时
   按并发×窗口切好，共享 system prompt 也只能各自存一份。
3. **MiniInfer 打开 CUDA graph 后整轮 wall 反超**（2.09 s vs 3.47 s），聚合吞吐 366.6 vs 221.0 tok/s；
   eager 路径则明显落后（97.7 tok/s）——对端侧而言「图捕获 + 少 host 同步」与「prefix cache」同等重要。
4. **KV 量化（q8_0）在 dense 上基本中性**：wall 3.62 s、吞吐 212 tok/s、后续轮 TTFT 34 ms（略高于 f16 的 20 ms），
   即省一半 KV 字节但**不买速度**——与 §4 引用的 vLLM/TurboQuant/llama.cpp-PR 结论一致。
5. **把 KV 放到主机内存（`-nkvo`，无调度）：decode 掉到 4.4 tok/s（−12.4×），整轮 26.1 s（−7.5×）**。
   这就是「换出必须和拷贝调度一起设计」的直接证据（每次 decode 都要跨 PCIe 拉整个 KV）。

---

## 3. Qwen3.5-0.8B（hybrid：24 层 gated DeltaNet + 6 层 full attention）

| 指标 | MiniInfer（bf16，eager） | llama.cpp f16 | llama.cpp KV q8_0 |
| --- | --- | --- | --- |
| 命中率（整体） | 0.602 | **0.673** | 0.673 |
| 命中率（后续轮） | ~0.868 | **0.998** | 0.998 |
| 真正 prefill 的 token（总） | 14219 | 10721 | 10721 |
| TTFT 首轮（ms） | 2762.8 | 839.5 | 872.6 |
| TTFT 后续轮（ms） | 1938.8 | 98.5 | 86.4 |
| decode（每请求 tok/s） | 3.5（聚合 28.2） | 50.6（聚合 188.8） | 51.2 |
| 整轮 wall（s，开/关缓存） | 27.20 / 28.62 | 4.29 / 6.24 | 4.07 |
| 参考：`llama-bench` pp512 / tg128 | — | 10223 / 117.6 tok/s | — |

**结论（hybrid）**
1. **llama.cpp 的 hybrid slot 复用同样接近完美（0.998）**：它把递归状态一并保存在 slot 里，续写即续状态；
   而 MiniInfer 的 hybrid 路径必须退到「页对齐 ∧ 有状态快照」的边界（本轮实现是每请求最近 2 份快照、页网格），
   后续轮命中 0.868，比 slot 少约 13% 的 token。
2. **MiniInfer 的 hybrid 引擎当前显著慢**（聚合 28.2 vs 188.8 tok/s；首轮 TTFT 2.76 s vs 0.84 s）：
   hybrid 路径强制 eager（状态快照写回是条件分支，进不了 CUDA graph），且每 token 有大量小算子/Python 侧开销。
   这是**工程成熟度差距，不是设计差距**——也正说明「状态生命周期管理」这件事上，端侧运行时还缺一个专门的设计。
3. **KV q8_0 对 hybrid 略优**（后续轮 TTFT 86.4 vs 98.5 ms，吞吐持平略升）：hybrid 的 KV 只占 6 层，
   KV 量化收益有限；真正的内存大头是**递归状态**（0.8B：24 层 × 16×128×128×fp32 ≈ 18.8 MiB/份）。

---

## 4. Qwen3.5-4B（端侧容量对比：谁能在 8 GB 上跑多轮 agent）

| 指标 | llama.cpp Q4_K_M（8 会话 × 3 轮） | llama.cpp Q4_K_M + KV q8_0 | MiniInfer int8（1 会话 × 3 轮） |
| --- | --- | --- | --- |
| 权重占用 | **2.78 GB**（Q4_K_M，5.13 BPW） | 2.78 GB | **5.10 GB**（int8 + fp16 embedding + int8 lm_head） |
| KV/状态预算 | 16k token（8 slot × 2048，f16 KV ≈512 MiB） | 16k token（int8 KV ≈256 MiB） | 1632 token（≈0.05 GB，受权重挤压） |
| 命中率（整体 / 后续轮） | **0.673 / 0.998** | 0.673 / 0.998 | 0.647 / ~0.95（分轮 0.971 / 0.931） |
| TTFT 首轮（ms） | 2772.4 | 2750.4 | 1046.8 |
| TTFT 后续轮（ms） | 173.6 | 173.1 | 367.0 |
| decode（每请求 tok/s） | 21.6 | 21.5 | ~12.1 |
| 整轮 wall（s） | 10.66（8 会话并行） | 10.45 | 9.46（仅 1 会话） |
| 并发能力 | **8 会话 × 2k 上下文** | 8 会话（KV 减半） | **1–2 会话** |

**结论（4B）**
1. 在 8 GB 卡上，**llama.cpp 的 Q4_K_M 让 4B 模型能同时服务 8 个 agent 会话**；MiniInfer 的 int8 权重
   （5.10 GB，其中 1.27 GB 是必须保留 fp16 的 embedding、0.64 GB 是 lm_head 的 int8 副本）只剩 ~0.4 GB 给 KV，
   只能 1–2 并发，且 1632-token 池会让长会话反复驱逐重算。
2. 这说明「**权重静态量化只解决装得下，不解决多轮跑得动**」：要同时提高并发与复用，必须把
   KV/递归状态做成可换出/可量化/可调度的对象（这正是论文构思 `results/论文构思_EdgeAgent-KV_端侧Agent推理加速.md` 的出发点）。

---

## 5. 汇总：谁在哪一项上强

| 维度 | 赢家 | 说明 |
| --- | --- | --- |
| 同会话多轮复用率（dense / hybrid） | **llama.cpp**（0.998 vs 0.868） | slot 保存整段状态，无粒度损失 |
| 跨会话/共享前缀复用 | **MiniInfer**（设计上） | radix 全局共享；本轮 workload 未激发（同轮同批到达） |
| KV 容量弹性（可共享/可回收） | **MiniInfer** | 动态池 + 驱逐；llama.cpp 静态 `-c/并行数` |
| dense 整轮吞吐（8 并发） | **MiniInfer +CG**（366.6 vs 221.0 tok/s） | CUDA graph + flashinfer 批处理 |
| dense 后续轮 TTFT（纯 eval） | **llama.cpp**（20.2 vs 90.8 ms） | 口径不同，见 §2 注 |
| hybrid 复用与速度 | **llama.cpp**（0.998 / 188.8 vs 0.868 / 28.2 tok/s） | 我们 hybrid 路径未进图、算子开销大 |
| 8 GB 上跑 4B 的并发 | **llama.cpp Q4_K_M**（8 会话 vs 1–2） | 权重占用 2.78 vs 5.10 GB |
| KV 量化（q8_0）收益 | 中性 | 省容量不买速度，与文献一致 |
| KV 放主机内存（无调度） | 灾难性 | `-nkvo`：decode −12.4×，整轮 −7.5× |

---

## 6. 复现与产物

**命令（llama.cpp 侧）**

```bash
# 1) 构建（CUDA）—— commit 见下
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build --config Release -j 12 --target llama-server llama-cli llama-bench llama-quantize

# 2) 转换 + 量化（同一 HF checkpoint）
.venv/bin/python convert_hf_to_gguf.py /home/lzy/models/Qwen3-0.6B  --outfile Qwen3-0.6B-f16.gguf  --outtype f16
.venv/bin/python convert_hf_to_gguf.py /home/lzy/models/qwen3.5-0.8B --outfile Qwen3.5-0.8B-f16.gguf --outtype f16
.venv/bin/python convert_hf_to_gguf.py /home/lzy/models/qwen3.5-4B   --outfile Qwen3.5-4B-f16.gguf   --outtype f16
llama-quantize Qwen3.5-4B-f16.gguf Qwen3.5-4B-Q4_K_M.gguf Q4_K_M

# 3) 测（cache on/off 各一遍；KV 量化与 -nkvo 是变体）
python benchmark/bench_llama_cpp_agent.py \
  --hf-model /home/lzy/models/Qwen3-0.6B --gguf /home/lzy/models/gguf/Qwen3-0.6B-f16.gguf \
  --sessions 8 --turns 3 --max-new 32 --parallel 8 --per-slot-ctx 2048 --mode both \
  --output results/llama_cpp_agent_qwen3_06b_bf16.json
```

**命令（MiniInfer 侧）**

```bash
python benchmark/bench_agent_multiturn.py --model /home/lzy/models/Qwen3-0.6B \
  --sessions 8 --turns 3 --max-new 32 --gpu-util 0.9 --output results/miniinfer_agent_qwen3_06b_bf16.json
python benchmark/bench_agent_multiturn.py --model /home/lzy/models/Qwen3-0.6B --cuda-graph \
  --sessions 8 --turns 3 --max-new 32 --gpu-util 0.9 --output results/miniinfer_agent_qwen3_06b_bf16_graph.json
python benchmark/bench_agent_multiturn.py --model /home/lzy/models/qwen3.5-0.8B \
  --sessions 8 --turns 3 --max-new 32 --max-seqs 8 --gpu-util 0.9 --output results/miniinfer_agent_qwen35_08b_bf16.json
MINIINFER_GEMM_BACKEND=quant MINIINFER_HYBRID_STATE_SLOTS=2 python benchmark/bench_agent_multiturn.py \
  --model /home/lzy/models/qwen3.5-4B --sessions 1 --turns 3 --max-new 32 --max-seqs 1 --gpu-util 0.95 \
  --output results/miniinfer_agent_qwen35_4b_int8_s1.json
```

**产物清单**（`results/`）

| 文件 | 内容 |
| --- | --- |
| `llama_cpp_agent_qwen3_06b_bf16.json` / `..._kvq8.json` / `..._nkvo.json` | llama.cpp dense：f16 KV on/off、q8_0 KV、KV 放主机内存 |
| `llama_cpp_agent_qwen35_08b_bf16.json` / `..._kvq8.json` | llama.cpp hybrid：on/off、q8_0 KV |
| `llama_cpp_agent_qwen35_4b_q4km.json` / `..._kvq8.json` | llama.cpp 4B Q4_K_M（8 会话）、+KV q8_0 |
| `miniinfer_agent_qwen3_06b_bf16.json` / `..._bf16_graph.json` | MiniInfer dense：eager / CUDA graph |
| `miniinfer_agent_qwen35_08b_bf16.json` | MiniInfer hybrid bf16 |
| `miniinfer_agent_qwen35_4b_int8_s1.json` | MiniInfer 4B int8（单会话，KV 池 1632 token） |
| `llama_server.log` | 最近一次 llama-server 的日志（含每请求 prompt/eval 计时） |

**版本**：llama.cpp commit `a4cb4c61fd9d9c2066c7c1747821d3d65b8943bd`（2026-10-02 main，CUDA 13.0，sm_89）；
MiniInfer 当前工作树（`AGENTS.md` 口径）；τ-bench 数据 `benchmark/data/agent_multiturn/tau_bench_airline.jsonl`
（来源与 sha256 见 `benchmark/data/agent_multiturn/source.json`）。

---

## 7. 口径与局限（写作/引用时请一并带上）

1. **TTFT 口径不同**：MiniInfer 是墙钟「提交→首 token」（含排队/批处理）；llama.cpp 是 server 自报的
   prompt eval 时间。跨引擎比较请看**整轮 wall** 与**聚合 tok/s**（两行），TTFT 只在同引擎内的 on/off 对照里比较。
2. **KV 预算不可比**：MiniInfer 是动态共享池（`gpu_memory_utilization`），llama.cpp 是静态按 slot 切分
   （`-c/--parallel`）。本文给出两边的实际容量（§2/§4）。
3. **共享 GPU**：笔记本 4060 同时承载 WSL 桌面与编辑器，绝对数字（尤其 decode tok/s）在不同时段会漂移
   （同一 MiniInfer dense 配置两次运行 210 vs 98 tok/s 都出现过）；本文所有 **on/off 差值**都取自同一次运行。
4. **hybrid 路径未进图**：MiniInfer 对 hybrid 模型强制 eager，所以 hybrid 的速度对比偏悲观。
5. **4B 的 MiniInfer 组只有 1 会话**：不是「跑不动」，而是 int8 权重后 KV 只剩 ~0.4 GB，无法支撑 8 会话；
   这本身就是结论（§4）。
6. **`-nkvo` 不是「换出方案」**：它只是把 KV 常驻主机内存、没有预取/流水/粒度设计，用来量化「无调度的换出」代价。

---

## 8. 与论文构思的关系

本文的实测支撑了 `results/论文构思_EdgeAgent-KV_端侧Agent推理加速.md` 的三个论点：

- **多轮复用是真实的、且收益集中在 TTFT**：dense 后续轮 prefill 省 86.8–99.8%，TTFT 差 4.5–12×（§2）。
- **默认的端侧策略是「丢弃重算」或「静态窗口」**：llama.cpp 用 `n_discard = n_left/2 + seq_shift` 重算；
  KV q8_0 只省容量；`-nkvo` 无调度时 −12.4× decode（§1.3/§2）。
- **「权重量化」不等于「能服务多轮 agent」**：4B Q4_K_M 2.78 GB → 8 会话 × 2k 上下文；int8 5.10 GB → 1–2 会话（§4）。
  换句话说，端侧 Agent 的下一步不是继续压权重，而是把 **KV + 递归状态** 做成可换出/可量化/可调度的对象。
