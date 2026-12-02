# 论文构思：面向 Agent 多轮对话的端侧推理加速 —— KV 状态换出、量化与调度的协同设计

> 状态：**v2 完整设计稿**（§0–§3 问题与相关工作、§4 系统设计、§5 成本模型与协同点、§6 实现计划、
> §7 评测方案与风险、§8 参考文献）。「实测」数据来自 `results/llama_cpp_vs_miniinfer_agent.md` 的同一批
> 实验（RTX 4060 Laptop 8 GB，llama.cpp `a4cb4c61`，2026-10-02）。
>
> **v2 修订（依据 `local://paste-1.md` 综述的逐篇核对）**：
> 1) **事实口径修正**：ZeRO-Infinity 是训练系统（只作机制来源）；多轮 KV 复用的最早预印本是 Pensieve
>    （2023-12）而非 CachedAttention（2024-03）；KVSwap 已正式发表于 **MobiSys'26**；移动 governor 的
>    23.0–40.4% 额外延迟来自 **CORE（MLSys'26）**且覆盖 prefill+decode；**SparKV 已撤稿，不再作为证据**
>    （降级为 §5.2 的方法论警示）。
> 2) **新增 agent 专项 KV 工作**（CacheScout / KVTether / EfficientAgent）并**重写"空白"**：agent 语义驱动的
>    KV 生命周期/预取已在服务器侧出现；本文空白收窄为「**同一 UMA 设备上 KV 与递归状态快照共存的联合拷贝
>    调度**」，且必须**精确定义"递归状态快照"**（§4.1.1）。
> 3) **成本模型加入 reuse working set 条件**（EfficientAgent）：换出是否划算不只取决于单 token 的搬/算比，
>    还取决于 host tier 能否装下整个 agent pool 的可复用工作集（§3.2、§5.3）。
> 4) **评测扩充**：基线加入端侧换出（KVSwap/DynaKV）、恢复方式（HCache）、争抢控制（SERENO/MCSched/CORE）；
>    指标加入前台 jank / deadline miss、内存控制器压力、真实 flash 字节与能耗（§7）。
>
> 依据材料：本仓库 `面向Agent场景的长上下文边缘设备大模型推理优化研究 - 副本.docx`（开题报告，
> 以下简称「开题报告」）、MiniInfer 当前实现与实测（`results/llama_cpp_vs_miniinfer_agent.md`）、
> llama.cpp `a4cb4c61` 实测与源码、以及四位 scout 检索核对过的 100+ 篇文献
> （URL 见 §2 与 §8 参考文献）。

---

## TL;DR：核心痛点与创新点（详见 §2.9）

**痛点**：**P1** 端侧「KV 页（可切片）+ 递归状态快照（不可切片）」抢同一条窄总线，却没有联合决策器；
**P2** 「换出 = 收益」不成立——还要求 **tier 装得下整个 agent pool 的 reuse working set**（EfficientAgent：
同一 offload 在三个部署上加速/拖慢/无变化；我们的 `-nkvo` 实测 decode −12.4×）；
**P3** 量化与搬运各自为战——量化在端侧小 batch 常是净亏，却是「少搬字节」的唯一来源；
**P4** agent 语义（工具调用/子 agent/空闲重尾）没有下沉为端侧调度原语；
**P5** 「I/O 被计算掩盖」不能凭独立时间线推断（SERENO/MCSched/CORE：前台 jank +153%、MC deadline miss 近 100%、
governor 不协同 +23–40% 延迟）。

**创新点**：**I1** 两类状态对象的统一生命周期 + 联合拷贝调度（vs KVSwap/DynaKV 只做 KV；vs Marconi/SGLang/vLLM 云端）；
**I2** 把**量化字节数**写进「换出 vs 重算」不等式 + 物化/内核内解量化判据（vs ICML'25 Compute-or-Load/KVPR 不含量化维度）；
**I3** reuse-working-set 感知的 tier 定容与写策略（EfficientAgent 的端侧版：加 flash 粒度与 UMA 争抢）；
**I4** 带前台 QoS/内存控制器压力的目标函数 + 可抢占传输（vs SERENO/MCSched/CORE 只控执行与频率）；
**I5（可选）** agent 语义 → 端侧调度原语（KVTether/CacheScout 的语义在端侧是否仍成立）。

## 0. 一句话主张

端侧 Agent 推理的真正稀缺资源不是「权重装不下」，而是**可长期驻留、跨轮快速复用、能在异构介质间低成本迁移的上下文状态**（KV + 递归状态）。现有端侧运行时把这个问题的默认答案设成「固定窗口 + 丢弃重算」（llama.cpp：`-c` 满了就 `n_discard = n_left/2`、`seq_rm + seq_add` 平移并重算，`server-context.cpp:3026-3046`；MLC 用滑窗丢弃），云端系统则默认 HBM/NVLink/PCIe 充裕（Mooncake/Strata/DirectKV）。本文构思的系统（暂名 **EdgeAgent-KV**，以 MiniInfer 的 Rust 控制面 + Python/CUDA 数据面为基座）主张：

> 把 KV 页与递归状态快照统一建模为**可迁移状态对象**，用「页组粒度的异步换出 + 整对象状态快照 + 混合精度 KV（热层高精度、冷层低比特）+ 拷贝感知（copy-schedule-aware）的调度」四件套协同设计，在同等显存下同时提高可服务上下文长度与多轮复用率；收益边界可证伪且**有两条**：单体判据「换出+回载+解量化 < 重算」与**系统判据「tier 容量 ≥ 活跃 agent pool 的 reuse working set」**（§3.2）。

文献综述（`local://paste-1.md`）把「一次状态恢复」拆成五个问题，本文沿用：**① 保留什么**（重算/完整 KV/
hidden states/低秩/递归状态快照）、**② 放在哪里**（HBM/host/flash）、**③ 搬多少**（选择+编码+粒度）、
**④ 何时搬、谁来搬**（预载、请求调度计入加载、发起/轮询路径）、**⑤ 抢了谁的资源**（UMA 内存控制器、前台
QoS、DVFS/内存时钟）。本文的落点：前三问服务器侧已有系统化答案，**第四/五问在端侧「两类状态共存」时没有答案**。

核心贡献定位（与开题报告「五维动作空间」一致，但把被现有工作忽略的**拷贝调度**提到一等公民）：

1. **机制**：状态对象生命周期（Retain / Compress / Swap / Recompute / Discard）与 **copy schedule** 的联合优化——换出决策不再只问「搬到哪」，而是「**谁在什么时刻、用哪条通道、以多大粒度搬多少字节，和哪一步计算重叠**」。
2. **算法**：价值密度 ρ 与三张成本表（重算 / 迁移 / 量化）的在线估计 + 带宽预算约束下的调度（保留前台带宽 ≥ 70%，开题报告 §问题三）。
3. **系统**：在单设备 UMA/窄 I/O 上把「策略（Rust）—字节（Python/CUDA）—完成（event/fence）」三段式边界做出来：状态对象的租约、代际、fence 与失败回滚。MiniInfer 已有 page 0 sentinel、`(page_id, generation)`、arena fence 的底子，本文把它扩展到「状态对象」。
4. **评测**：以 llama.cpp 为端侧基线（同模型、同 agent 数据集、同并发；见 `results/llama_cpp_vs_miniinfer_agent.md`），并补齐 KVSwap/DynaKV 式端侧换出、HCache 式恢复、SERENO/MCSched/CORE 式争抢控制三类基线；在 RTX 4060 8GB 笔记本 + PCIe4 主机内存（模拟窄 I/O）与 Jetson Orin（UMA，课题后续）两套平台上做消融，指标含前台 jank/deadline、内存控制器压力与能耗（§7）。

**痛点的完整论证与逐条证伪方式见 §2.9**（P1–P5 痛点、I1–I5 创新点；I5 为可选）。

---

## 1. 动机：用实测数字说明「为什么默认答案是错的」

### 1.1 Agent 多轮的 token 组成：历史前缀占 63–67%

`benchmark/bench_agent_multiturn.py` + τ-bench airline 轨迹（8 会话 × 3 轮，round-robin，`page_size=16`，
每轮生成 32 token）：

| 引擎 / 配置 | 总 prompt token | 命中（可复用）token | 整体命中率 | 后续轮命中率 |
| --- | --- | --- | --- | --- |
| MiniInfer 0.6B（paged + radix，CUDA graph） | 34947 | 22080 | 0.632 | ~0.91（分轮 0/0.949/0.872） |
| llama.cpp 0.6B f16（stateful slot） | 32091 | 21618 | 0.674 | **0.998** |
| MiniInfer Qwen3.5-0.8B（hybrid + 状态快照，bf16） | 35691 | 21472 | 0.602 | ~0.87（分轮 0/0.936/0.804） |
| llama.cpp Qwen3.5-0.8B f16（hybrid） | 32835 | 22114 | 0.673 | **0.998** |
| MiniInfer 4B int8（单会话，KV 池 1632 token） | 4254 | 2752 | 0.647 | ~0.95（分轮 0.971/0.931） |
| llama.cpp 4B Q4_K_M（8 会话） | 32835 | 22114 | 0.673 | **0.998** |

（数字与测量口径见 `results/llama_cpp_vs_miniinfer_agent.md`。）

**读法**：两家的整体命中率都在 0.60–0.67，因为「一轮之内所有会话同时到达」，共享的 system prompt 还
来不及进缓存；真正区分两者的是**后续轮**：llama.cpp 的 slot 持有该会话的完整状态（KV + hybrid 的递归
状态），续写时能复用 **99.8%**；MiniInfer 的 radix 只能复用到「页对齐 ∧ 状态快照存在」的边界，损失约
13% 的 token。反过来，slot 设计的代价是**跨会话零共享**（新会话用不到别的会话的 system prompt）与
**静态分区**（`-c = 并发数 × 每 slot 窗口`，不共享、不回收）。

### 1.2 复用能省多少：后续轮 TTFT 1.4–10.6×，吞吐 +5%~65%

| 引擎 | 后续轮 TTFT（开 / 关缓存） | 吞吐（开 / 关） | 整轮 wall（开 / 关） |
| --- | --- | --- | --- |
| MiniInfer 0.6B + CUDA graph | 90.8 ms / 568.5 ms（6.26×） | 366.6 / 222.1 tok/s（1.65×） | 2.09 s / 3.46 s |
| llama.cpp 0.6B f16 | 20.2 ms / 213.8 ms（prompt eval） | 221.0 / 195.0 tok/s（1.13×） | 3.47 s / 3.94 s |
| MiniInfer Qwen3.5-0.8B（hybrid） | 1938.8 ms / 2764.9 ms（1.43×） | 28.2 / 26.8 tok/s | 27.20 s / 28.62 s |
| llama.cpp Qwen3.5-0.8B | 98.5 ms / 833.9 ms（prompt eval） | 179.1 / 123.1 tok/s（1.46×） | 4.29 s / 6.24 s |

两个必须写进论文的事实：
- **复用收益主要体现在 TTFT**（prefill 省掉 63%+），decode 稳态几乎不变——所以「prefix cache 的收益」要用 TTFT/长尾来度量，而不是总吞吐。
- 端侧 hybrid 模型上，MiniInfer 的复用做得**不如** llama.cpp（0.868 vs 0.998），根因是「快照稀疏 + 页对齐」而不是原理；这正好是本文要补的洞（§3.3）。

### 1.3 端侧的真实约束：权重吃掉 6 成显存，KV 只剩零头

| 模型 / 量化 | 权重占用 | 剩余可给 KV/状态 | 并发窗口 |
| --- | --- | --- | --- |
| Qwen3.5-4B int8（MiniInfer，`gpu_memory_utilization=0.95`） | **5.10 GB** | ≈0.4 GB（32 KiB/token → ~10k token，实测 1632 token 池） | 1–2 会话 |
| Qwen3.5-4B Q4_K_M（llama.cpp，待补测） | ≈2.4 GB | ≈2–4 GB | 8 会话 × 2k |
| Qwen3.5-0.8B f16/bf16 | 1.5–1.7 GB | ~1 GB+ | 8 会话 × 2k |

即：**权重静态量化只解决「装得下」，不解决「多轮跑得动」**；把 KV/状态搬出去、按需搬回来，才是端侧
Agent 的核心机制。这也解释了为什么 KV 换出在端侧是「必须做」而不是「可选优化」。

### 1.4 量化不是免费的：三条硬证据

- vLLM 官方实测（FP8 KV）：break-even 约 **7k token**（Llama-3.1-8B/H100），修复前某模型高达 **741k token**；`head_dim=256` 时 prefill 因两级累加寄存器压力反而变慢（https://vllm.ai/blog/2026-04-22-fp8-kvcache）。
- TurboQuant 只压存储、attention 前反量化回 BF16：延迟开销 **10%–68%**，而「attention 本身也量化」的 FP8 几乎零开销（https://vllm.ai/blog/2026-05-11-turboquant）。
- llama.cpp Apple Silicon PR：把 q8_0 KV 一次性反量化成 F16 再跑 FA，prefill 1.0–1.9× 但 **decode 0.66–0.87×**，最终按设备/小 batch 门控（https://github.com/ggml-org/llama.cpp/pull/27390）。
- 我们自己的 int8 KV kernel（`kernels/csrc/README.md:299-341`）：batch≥8 或 batch=1 且 seq≥2K 时 1.8–2.05×，但 batch=1 且 seq≲1K 时 0.87–1.05×（启动受限）。

**结论**：量化与换出必须一起设计——量化把「要搬的字节」变少（能把换出/重算的交叉点往短前缀方向推），
但解量化本身要有地方重叠掉；「热层 fp16 + 冷层低比特 + 页组粒度搬运 + 内核内解量化」是自然的联合设计。

---

## 2. 相关工作与研究空白

> 以下文献均由子代理逐条打开一手来源核对（arXiv abs / 会议页 / 官方文档 / 仓库 PR），venue 与年份以
> 官方页为准；仅 arXiv 者标 “arXiv preprint”。完整 URL 见 §8。

### 2.1 云端 KV 分层与换出（offload 的机制来源）

- **FlexGen**（ICML'23）是**单 GPU 推理**的直接起点：把「容量、I/O 代价与批大小」放进同一个规划问题
  （线性规划搜索张量放置 + 权重/KV 4-bit；目标是批处理吞吐、不敏感延迟，16 GB 卡跑 OPT-175B）。
  **ZeRO-Infinity**（SC'21）是**训练**侧的异构 offload 引擎（预取/并行 I/O/计算通信重叠的机制来源），
  不能当作 serving KV 的基线。
- 多轮/状态化 serving：**Pensieve**（arXiv 2023-12 → EuroSys'25：跨请求保留 GPU/CPU 多层会话状态，并扩展
  PagedAttention 支持对非连续缓存做注意力）与 **CachedAttention/AttentionStore**（arXiv 2024-03 → ATC'24：
  分层保存休眠会话 KV、逐层预载、异步保存与感知调度的取回/驱逐；TTFT −87%、prefill 吞吐 7.8×）。
  **口径提醒：不要把 CachedAttention 写成"最早的多轮 KV 复用"**（Pensieve 预印本更早）。
- **HCache**（EuroSys'25）把「**存什么状态**」本身变成优化变量：不存完整 KV，改存较小的**层间 hidden
  states**，恢复时用少量计算重建 KV（相对 KV offload TTFT 1.93×、存储 1.92–2.40×；相对全量重算 5.73×）。
  本文定义「状态快照」时必须与它划清边界：**HCache 的快照仍是 Transformer 内部状态**（见 §4.1.1）。
- 选择性/按需：**InfiniGen**（OSDI'24，预演预测需要的 KV 再预取）、**CacheGen**（SIGCOMM'24，KV 编码成比特流、按带宽分层传输并与解码流水）、**LMCache**（arXiv'25，vLLM/SGLang 的分层 KV 层，已成工程事实标准）。
- KVCache 中心架构：**Mooncake**（FAST'25，跨节点 DRAM/SSD 池化 + Transfer Engine）、**P/D 分离**（DistServe OSDI'24、Splitwise ISCA'24）——都依赖高速互连，端侧不可直接移植。
- **新一代零拷贝/贴合硬件**：**Strata**（OSDI'26，GPU 辅助 I/O、放大传输粒度、缓存感知调度隐藏加载延迟）、**DirectKV**（OSDI'26，NVLink-C2C 上内核直读 host KV，消除两次拷贝）、**ECHO**（OSDI'26，稀疏注意力的图内驱逐/召回 + 无损预取）、**Tutti**（arXiv'26，GPU 发起 I/O + slack-aware 预取）、**HiFC**（NeurIPS'25，flash 换页降写放大）、**Bidaw**（FAST'26，交互式对话的 host+SSD 两级 + 按生成内容预测访问）。
- 端侧换出（最接近本文）：**KVSwap**（**MobiSys'26**：全 KV 落盘 + 紧凑预测信息 + 成组预取 + 计算/I/O 重叠；
  **实测 512 B 访问的有效带宽 < 设备峰值的 6%**——端侧传输粒度的最强证据；移动内存 ~100 GB/s vs
  NVMe 1.8 GB/s / eMMC 250 MB/s）、**DynaKV**（arXiv'25：动态分簇 + flash 连续放置 + 簇级替换，兼顾检索
  质量与 flash 局部性）、**TierKV**（arXiv 2026-09 预印本：按 prefill hidden states 预判，把 token 分到
  exact/低秩/flash 三层；引用时须核对其移动框架基线）。
  > **已撤稿（不再引用为证据）**：SparKV（arXiv:2604.21231）——"云端 KV 流式 vs 本地重算"的建模因假设错误
  > 被作者撤稿，其 TTFT/能耗数字不可用；本文只在 §5.2 用它作**方法论警示**（这类建模极易失真，故本文成本
  > 模型只用本机实测常数）。

### 2.2 拷贝/传输调度与带宽争抢（本文的核心切入点）

- **GPU 发起 I/O**：**BaM**（ASPLOS'23，GPU 线程直发 NVMe）、**CoPilotIO**（OSDI'26，CPU 做完成轮询、split SQ/CQ，减少 I/O 轮询侵占 SM）、**KVDirect**（GPU-direct KV 传输）——「谁发起、谁轮询、占不占 SM」直接决定 offload 的隐藏成本。
- **传输与计算流水**：CacheGen 的编码/传输/解码流水、Strata 的延迟隐藏、Tutti 的预取松弛度、ECHO 的召回与 indexer 计算重叠——共同点是**把传输放进时间轴**而不是当成一次阻塞 I/O。
- **UMA/窄带宽争抢的实测**：**SERENO**（OSDI'26）首次量化 UMA 下非对称干扰——前台 jank +153%，而 LLM 吞吐仅降 1.0%/1.6%，但 memory stall 3.8×、LLC miss 延迟 3.5×；**MCSched**（APSys'26）在 Jetson 上发现内存控制器（MC）是隐藏瓶颈、实时任务 deadline miss 近 100%，
MC-aware 门控降 83.35%/74.11%（workshop 原型）；**CORE（MLSys'26）**证明移动端 CPU/GPU/**内存** governor
各自为政会带来 23.0–40.4% 的额外延迟或 5.0–16.6% 的额外能耗（覆盖 prefill 与 decode），联合调度可把
TTFT 降 8.5–17.7%、TPOT 降 27.8–39.6% 且每 token 能耗不增。
**方法论警示（综述要点）**：当搬运与计算共享资源时，**不能**用「各自独立运行的时间线」推断「I/O 已被计算
掩盖」——SERENO/MCSched/CORE 都显示前台 QoS、内存控制器与频率状态会改变真实代价。
- 端侧实测基线：**MELTing Point**（MobiCom'24）、Jetson Orin 功耗模式实测（PAISE@IPDPS'25）、手机 SoC 异构刻画（SOSP'25）。

**空白**：上述拷贝调度工作要么在数据中心（NVLink/PCIe Gen5/RDMA），要么只处理注意力 KV；**没有工作把「递归状态快照」当成需要独立拷贝调度的对象，也没有把 UMA 争抢实测（SERENO/MCSched）与 KV/状态换出策略联合建模**。

### 2.3 KV 量化 / 压缩（容量与字节数的旋钮）

- 粒度与离群点：**KIVI**（ICML'24，K per-channel / V per-token、2bit）、**KVQuant**（NeurIPS'24，pre-RoPE + 离群点）、**ZipCache**（NeurIPS'24，显著 token 高精度）、**SKVQ**、**GEAR**（量化+低秩+稀疏残差）、**RotateKV**（IJCAI'25）/ **QuaRot**（NeurIPS'24）/ **SpinQuant**（ICLR'25）/ **PolarQuant**（NeurIPS'25）——旋转/坐标系变换降低量化误差，且能与前后算子融合。
- 系统协同：**Atom**（MLSys'24，W4A4KV4 + kernel）、**QServe**（MLSys'25，W4A8KV4 渐进量化与 kernel 协同）、**SageAttention2**（ICML'25，QK^T 也 INT4 + 两级 FP32 累加）、**Ladder**（OSDI'24，硬件感知张量变换消除反量化开销）。
- 稀疏/驱逐：**H2O**（NeurIPS'23）、**StreamingLLM/Attention Sinks**（ICLR'24）、**SnapKV**、**PyramidKV**、**DuoAttention**（ICLR'25，retrieval/streaming head 分离）、**Ada-KV**（NeurIPS'25，head 级预算）、**QUEST**（ICML'24，页级 min/max 上界做 query-aware 页选择）、**TOVA**（EMNLP'24）、**KVzip**（NeurIPS'25，query-agnostic）。
- 端侧混合精度与代价：**Don't Waste Bits!**（CVPRW'26，2/4/8/FP16 按 token 动态选）、**KVTuner**（ICML'25，层/头敏感度混合精度）、HF INT4 KV 实测（省 2.5× 显存但 batch 越大越慢，默认留 128 token 全精度残差）、TensorRT-LLM（NVFP4 KV 仅 Blackwell → **内核支持随硬件分层**）。

**空白**：「量化省字节」与「换出省重算」是两套独立文献；**没有工作把「量化字节数」直接写进换出/重算的决策不等式**（即用更低比特让更多状态留在快速层、或让换出在更短前缀上就回本），也没有在端侧把 **hybrid 递归状态的量化**（SGLang 有 int8 mamba checkpoint，云端）与换出联合起来。

### 2.4 前缀复用与调度（谁先跑、跑多少）

- **PagedAttention/vLLM**（SOSP'23，分页 + 块级共享 + APC）、**SGLang/RadixAttention**（NeurIPS'24，基数树最长前缀 + 跨请求复用）、**Sarathi-Serve**（OSDI'24，chunked prefill 的 stall-free 批）、**Preble**（ICLR'25，跨实例前缀亲和调度）、**Llumnix**（OSDI'24，动态调度 + 请求迁移，显式计 KV 迁移代价）、**Prompt Cache**（MLSys'24）、**CacheBlend**（EuroSys'25，非前缀拼接 + 选择性重算）、**TokenLake**（arXiv'25，段级统一前缀池）、**CacheRoute**（arXiv'26，前缀亲和路由计划，64%→93%）、**DualMap**（ICLR'26）。
- **Hybrid 专属**：**Marconi**（MLSys'25）——混合注意力（含 recurrent state）下前缀缓存的状态就地更新导致只能精确匹配、缓存条目膨胀，需要新的驱逐/回滚策略；**SGLang 的 Unified Radix Cache**把 FULL/SWA/MAMBA 拆成组件槽、用 all-of 校验取 min、并用 `mamba_branching_seqlen` 在重算时把状态补到更深的对齐点；**vLLM V1** 用 `MambaSpec` + 共享 BlockPool + 迭代不动点取 min（细粒度 partial hit 默认关）。三者都在**数据中心假设**下；端侧没有 hybrid prefix cache 的系统工作。

### 2.5 Agent 工作负载刻画

- 轨迹源：**τ-bench**（ICLR'25，用户模拟 + 工具调用的多轮轨迹，本文数据来源）、**τ²-bench**（arXiv'25，双控环境、轨迹更长）、**SWE-bench**（ICLR'24）、**AgentBench**（ICLR'24）、**WebArena**（ICLR'24）、**GAIA**（ICLR'24）、**OSWorld**（NeurIPS'24）、**BFCL**（ICML'25）、**Terminal-Bench**（ICLR'26）、**AndroidWorld**（ICLR'25，与端侧最相关）、**MLE-bench**（ICLR'25）。
- **真实服务侧刻画（我们最需要的一类）**：**KVCache Cache in the Wild**（ATC'25，首个大规模 KV 缓存 traces，给出多轮 turn 的复用时间与复用概率分布）、**BurstGPT**（KDD'25，1031 万条 Azure 请求含会话 ID）、**A Year in LLM Serving**（arXiv'26，61.2 亿请求年度 traces；指出负载均衡会打散前缀局部性、降命中率）、**TraceLab**（arXiv'26，4300 个 Claude Code/Codex 编码 agent 会话；高但非满的前缀命中率、append-length-aware prefill 机会）、**Agentic AI Workload Characteristics**（IISWC'26，ReAct 端到端 trace；有效缓存下多数输入 token 跨轮复用、执行阶段转向 decode 主导、工具调用有 read→write 时序结构）、**AgentSysBench**（arXiv'26，10 个 agent 应用 + 生产 traces；会话空闲从分钟到小时、跨请求冗余可缓存、**state offloading 把内存降 4.6×**）、**Agentic Coding in the Wild**（arXiv'26，生产 Copilot traces；**turn 边界命中率降到约 55%**、模型切换导致缓存彻底失效）。

- **agent 专项 KV 管理（2026，全部在服务器侧）**——综述要求把它们列为最接近的工作：
  **CacheScout**（arXiv:2608.14624，vLLM 之上学习 agent 执行转移，指导驱逐 + 主动预取；命中率 +10–18pp、
  TTFT −18–45%、吞吐 +57%）、**KVTether**（arXiv:2609.39819，从 agent harness 的语义原语抽取消息级生命周期
  （actively engaged / permanently discarded / temporarily unused），翻译成 KV 级状态驱动抢占与保留；
  相对 LMCache/MORI 端到端延迟 −26.3%/−17.4%）、**EfficientAgent**（arXiv:2609.33762，指出 offload 收益
  **不一致**，根因是 host tier 必须装下整个 agent pool 的 **reuse working set**；用 stack-distance 模型给 tier
  定容 + 写策略：SWE-bench Verified 上重算 token −93%、端到端 −39%）、以及 **Leyline**（arXiv:2606.01065，
  agentic KV 的声明式 directive：splice 还是 re-prefill）。

**空白（综述修正后的稳妥表述）**：agent 语义驱动的 **KV** 生命周期与预取已经出现（CacheScout/KVTether/EfficientAgent），
它们也证明了「tier 大小 vs reuse working set」是 offload 成败的关键；但这些工作①都在服务器（host DRAM 充足、
无 flash 粒度问题、不处理 UMA 争抢），②只处理 **attention KV**，③不涉及 **hybrid 模型的递归状态快照**这一
「不可切片、必须整对象恢复」的第二类状态。**尚缺少**：在同一 UMA 设备上，对「KV 缓存 + 递归状态快照」共存场景
的**联合拷贝调度**——同时区分两类状态的恢复价值、可重算性与期限，并在可用带宽、内存控制器压力、flash 访问粒度
与前台 QoS 约束下决定放置、预取、传输粒度与让出时机。§1.1 的 0.63/0.998 端侧实测是本文补的第一批数据。

### 2.6 端侧运行时

**llama.cpp**（C/C++ 基座，slot 状态ful；固定 `-c`、context shift 丢弃重算、KV 量化 q8_0/q4_0 走 FA）、**MLC-LLM**（PagedKVCache + 滑窗丢弃）、**MNN-LLM**（手机引擎，KV 靠限额截断）、**PowerInfer**（SOSP'24，CPU-GPU 神经元级协同）、**PowerInfer-2**（手机 NPU+CPU 分块流式）、**KTransformers**（SOSP'25，CPU/GPU 混合 + 量化 KV 管理）、**EdgeMoE**（TMC'25，专家换出+预取）、NPU 异构切分（ASPLOS'25）。

**端侧空白**：端侧运行时的默认策略是「丢弃/滑窗/重算」，或把 KV 全量落盘后再预取（KVSwap/TierKV）；**没有**把「递归状态（hybrid 模型）+ KV 页 + 量化字节数 + UMA 带宽预算」放进同一个生命周期决策器的系统。

**学位论文层面的对照（本轮补充，完整清单见 §8.9）**：
- **Continuum**（UC Berkeley EECS 硕士 2026，`EECS-2026-234`）：agent 多轮下用 KV TTL 选择性 pin/驱逐，成本模型含
  重算/重载 + 排队延迟，JCT 提升 >8×——**最接近「agent 多轮 + KV 换出 + 成本模型」的学位论文，但面向数据中心**
  （本文 delta：端侧 UMA + 递归状态对象 + 前台 QoS）。
- **EdgeSync**（TU Wien Diplomarbeit 2026）：本地推理 + 运行期 handover 到远端，TEXT/TOKEN/KV_MIRROR 三种同步模式 +
  延迟触发，切换中断降 >90%——端侧状态迁移的另一条架构路线（本文不跨设备，可作对照与未来工作）。
- **Penn State MS 2024**：磁盘 I/O 等待期间把部分层迁到 CPU 执行、完成后再迁回（首/次推理延迟 −8.27%/−9.23%）——
  「用计算掩盖 I/O」的端侧实证，也是本文「传输与计算交错」的旁证。
- **EMPT-KV**（TU Delft 硕士 2026）：KV 压缩放在 **reload 路径**、解压回 BF16（2× 压缩、质量近 BF16）——本文 I2
  「物化反量化」的硬件化对照。
- **FeFET KV page selection**（TU Delft 硕士 2026）：GPU 外做 KV page 选择，每 decode step 的 KV 读降约 80%——
  「端侧 decode 受带宽而非算力限制」的又一证据。
- **UC Berkeley PhD 2026《Memory-Efficient LLM Inference Algorithms》**：论证随上下文增长瓶颈从权重转向 **KV 流量**；
  **vLLM 博士论文（Berkeley 2025）**包含 PagedAttention 的 **recompute vs swap** 权衡实验——本文成本模型的最初出处。
- **MIT SM 2025（Cross-Layer Attention）**：跨层共享 K/V head 结构性缩小 KV，与量化/换出正交，是「保留什么」的第四种表示。
- **PoliTo 硕士 2026（自适应层放置）**：量化「边缘 pipeline 中通信可占执行时间最多 40%」——迁移成本的一项可引常数。

### 2.7 本文的位置（一张图能说清的 gap）

```
        │ 云端假设（HBM/NVLink/RDMA 充裕）           │ 端侧假设（UMA/窄 I/O/热约束）
────────┼────────────────────────────────────────────┼──────────────────────────────────
attention KV │ Mooncake/Strata/DirectKV/HiCache/     │ KVSwap/DynaKV/TierKV（全量落盘+预取）
        │ LMCache（分层 + 拷贝调度成熟）              │ llama.cpp/MLC（丢弃重算/滑窗）
        │                                            │
递归状态     │ Marconi/（SGLang unified radix、vLLM    │ ⛔ 端侧无系统工作（只有云端 int8 mamba
(hybrid)  │ MambaSpec）+ int8 mamba checkpoint 池     │   checkpoint 这类优化）
        │                                            │
agent 语义 →  │ CacheScout/KVTether（执行转移/生命周期     │ ⛔ 端侧只有"多轮请求"这一层语义；空闲重尾
状态生命周期 │ 状态驱动 KV 保留）、EfficientAgent        │   与 turn 边界命中率骤降未被用作 TTL/promote
        │ （reuse working set 给 host tier 定容）     │   触发
        │                                            │
量化与拷贝的 │ CacheGen（KV 比特流 + 带宽自适应传输）      │ ⚠ 量化与换出各做各的；解量化开销常把端侧收益
联合         │ QServe/Atom（kernel 协同）                │   吃掉（vLLM/llama.cpp 实测），但"少搬字节"
        │                                            │   的收益没有与换出决策联合建模
────────┴────────────────────────────────────────────┴──────────────────────────────────
   本文：把四行合一——**两类状态对象** × **agent 语义** × **量化字节** × **UMA 争抢/前台 QoS**
```

### 2.8 最接近本文的工作，以及本文的 delta（写作时必须逐条对齐）

| 最接近的工作 | 它做了什么 | 与本文的 delta |
| --- | --- | --- |
| **Compute Or Load KV Cache? Why not Both?**（ICML'25）、**KVPR**（ACL'25 Findings）、**To Restore or To Recompute**（HotStorage'25） | 显式建模「加载已存 KV vs 重算」，KVPR 按 I/O 代价只加载部分 KV、其余重算 | 只处理 attention KV、以**磁盘/PCIe**为背景；未把「量化后的字节数」作为决策变量，未处理 hybrid 递归状态对象，也未与 UMA 带宽争抢/端侧预算耦合 |
| **Continuum**（arXiv'25，TTL = 重载成本 vs 排队延迟）、**A Policy-Driven Runtime Layer**（arXiv'26，agent 感知的生存期驱逐 + 预取）、**SwiftCache**（arXiv'26，多轮 KV 换出通道） | 把「KV 该留多久/何时预取」变成策略问题 | 面向数据中心多轮 serving；没有端侧 UMA/窄 I/O 约束，也没有递归状态 |
| **Leyline: KV Cache Directives for Agentic Inference**（arXiv'26） | agentic 负载打破 append-only：用声明式 directive 决定 splice 还是 re-prefill | 编辑语义（splice/re-prefill）为主，未涉及端侧换出/量化；可作为本文「动作空间」的补充语义 |
| **AgentSysBench**（arXiv'26） | 生产 agent traces + state offloading 降内存 4.6× | 云端；本文把它作为动机证据，并把 state offloading 做成端侧一等机制 |
| **KVSwap / DynaKV / TierKV**（MobiSys'26 / arXiv'25–26） | 端侧把 attention KV 落盘 + 成组预取/三层预测（KVSwap 已把端侧小 I/O 效率量化） | 不含递归状态；不含 hybrid 模型；不联合量化与调度；不与 radix 前缀复用同一套所有权模型 |
| **CacheScout**（arXiv:2608.14624）/ **KVTether**（arXiv:2609.39819）/ **EfficientAgent**（arXiv:2609.33762） | 服务器侧用 agent 语义做 KV 生命周期与预取：学习执行转移（CacheScout）、消息级生命周期状态（KVTether）、按 reuse working set 给 host tier 定容 + 写策略（EfficientAgent） | 都在**服务器**（vLLM/LMCache/MORI 类）；只处理 attention KV；不涉及递归状态对象、UMA 争抢与端侧 flash 粒度 |
| **Marconi**（MLSys'25）、**SGLang Unified Radix Cache**、**vLLM V1 MambaSpec** | hybrid 前缀缓存的命中/驱逐/回滚（云端） | 云端假设；本文要把同一条 min-of 语义落到端侧硬预算 + 换出/量化动作上 |
| **llama.cpp**（本文基线）、MLC-LLM | 端侧运行时：slot/滑窗 + 丢弃重算（实测 context shift `n_discard=n_left/2`） | 本文替换的就是这套默认策略：把「丢弃重算」换成「生命周期的五种动作」 |

**一句话 delta**（[归纳]，已按综述收窄）：云端 KV 分层/传输调度、端侧 KV 落盘、hybrid 前缀缓存、agent 语义
驱动 KV 生命周期这四条线各自成立但**互不交叉**；本文把它们在**端侧 Agent 多轮**这一个场景里合到同一个决策器上
——「**两类状态对象（KV 页组 + 递归状态快照）× 拷贝调度 × 量化字节 × UMA 争抢/前台 QoS**》，并给出可实测证伪的
判据（§3.2 的不等式 + §5.3 的 working set 条件）。**综述明确要求**：必须精确定义"递归状态快照"（§4.1.1），
否则会被审稿人归入 HCache / 普通 KV offload / 已有 agent-KV 生命周期管理。

### 2.9 核心痛点与创新点（本文立论；逐条给证据 + 证伪方式）

#### 痛点（每条都有实测或文献证据）

- **P1 端侧「两类状态」抢同一条窄总线，却没有联合决策器。** KV 页可部分复用/部分重算（页粒度），递归状态
  快照必须**整对象**搬运与恢复（§4.1.1）；两者的恢复价值、可重算性与期限都不同。端侧换出工作
  （KVSwap/DynaKV/TierKV）只处理 KV；agent 语义生命周期（CacheScout/KVTether/EfficientAgent）只在服务器侧；
  争抢控制（SERENO/MCSched/CORE）只管「让 LLM 让路」，不管状态放哪。→ **两类状态 × 服务器侧语义 × 端侧约束，
  三者没有交点。**
- **P2 「换出 = 收益」是错的：它取决于 host tier 能否装下 reuse working set。** 实测：`-nkvo`（KV 常驻 host、
  每步跨链路读）decode −12.4×、整轮 −7.5×；EfficientAgent 显示同一 offload 在三个部署上「加速/拖慢/无变化」，
  根因是 tier 装不下整个 agent pool 的可复用工作集，写入的 state 在被人读之前就被驱逐。
  → 痛点从「要不要换出」变成「**给谁多大 tier、哪些写入该丢、什么时机 promote**」。
- **P3 量化与搬运各自为战。** KV 量化在小 batch/短序列端侧是净亏（vLLM FP8 break-even ~7k token、TurboQuant
  只压存储 10–68% 开销、llama.cpp metal PR decode 0.66–0.87×、HF INT4 随 batch 变慢、我们自己的 int8 KV kernel
  只在 batch≥8 或 seq≥2K 赢），但它正是「**少搬字节**」的唯一来源——量化必须作为换出决策的一个维度来选择，
  而不是全局固定开关。
- **P4 agent 语义没有下沉为端侧调度原语。** 工具调用/子 agent/上下文变更给出了可观测的生命周期信号
  （KVTether 的消息级状态、CacheScout 的执行转移），端侧却把它们当普通多轮请求；而空闲重尾（AgentSysBench：
  分钟到小时）与 turn 边界命中率骤降（生产 Copilot trace ~55%）恰是端侧 TTL/promote 的输入。
- **P5 「I/O 被计算掩盖」不能只凭独立时间线推断。** SERENO（前台 jank +153%，而 LLM 吞吐只降 1.0/1.6%）、
  MCSched（Jetson MC 成为隐藏瓶颈、deadline miss 近 100%）、CORE（governor 不协同 → 23.0–40.4% 额外延迟）
  说明端侧目标函数必须包含**前台 QoS + 内存控制器压力 + 频率/内存时钟状态**，而不只是 TTFT/token/s。

#### 创新点（每条：与最近工作的 delta + 证伪实验）

- **I1 两类状态对象的统一生命周期与联合拷贝调度。** 在同一决策器内为 **KV 页组**与**递归状态快照**分别维护
  恢复价值/可重算性/期限，决定搬运优先级、传输粒度与可抢占时机。
  *delta*：vs KVSwap/DynaKV（只 KV、无生命周期动作空间）；vs Marconi/SGLang unified radix/vLLM MambaSpec
  （云端、无换出）；vs EfficientAgent（服务器 KV、无递归状态、无 flash 粒度）。
  *证伪*：若「两类状态分治（各自独立策略）」与联合策略在相同 SLO 下的 goodput 差 < 5%，I1 无意义。
- **I2 把量化字节数写进「换出 vs 重算」不等式，并给出「物化 vs 内核内解量化」判据。**
  `C_move(u,p)=2·B(u,p)/BW_eff`、`h·N·c_dq ≷ B/BW`（§5.2）。
  *delta*：vs ICML'25 Compute-or-Load / KVPR / HotStorage'25（把「加载 vs 重算」当二选一，未把精度/字节数当决策
  变量）；vs KIVI/QServe/FP8 系列（量化与换出是两条线）。
  *证伪*：若端侧把 KV 从 fp16 降到 int8 后，换出的**总**收益（TTFT + 能耗）不增反降，则该协同点不成立。
- **I3 reuse-working-set 感知的 tier 定容与写策略（端侧版）。** 把 EfficientAgent 的 stack-distance/工作集思想与
  端侧 flash 粒度（KVSwap：512 B 有效带宽 <6%）结合，联合决定「tier 大小 / 哪些 refill 不写 / 哪些对象 promote」。
  *delta*：EfficientAgent 在服务器（host DRAM 充足、无 flash 粒度与小 I/O 效率问题）。
  *证伪*：若工作集模型在端侧 trace 上预测的 offload 盈亏点与实测偏差 > 30%，模型不可用（退化为固定 tier + 简单 TTL）。
- **I4 带前台 QoS 与内存控制器压力的端侧目标函数 + 可抢占传输。** token bucket（前台保留 ≥70%）+ 明确让出点，
  指标含 jank/deadline miss/MC 压力/真实 flash 字节/能耗。
  *delta*：vs SERENO/MCSched/CORE（它们只控制 LLM 执行或频率，不改变状态放置）；vs 现有 offload 工作（目标函数里
  没有前台 QoS）。
  *证伪*：若在同时报告前台 jank 与 LLM 吞吐时，本文调度的帕累托前沿不优于「静态让路」基线，I4 不成立。
- **I5（可选）agent 语义 → 端侧调度原语。** 把 KVTether 的生命周期状态与 CacheScout 的执行转移预测下沉为端侧的
  `k_est`/TTL/promote 触发，并回答「在端侧（无廉价 host tier、有 flash 粒度问题）这些语义是否仍然有效」。
  *delta*：它们的前提（廉价 DRAM tier、服务器 I/O）在端侧不成立——这本身就是一个可证伪的问题。

> 写作建议：**论文标题**建议把两类状态与端侧约束写进去（例如「StateTier: Co-Scheduling KV Pages and Recurrent
> State Snapshots for On-Device Agent Serving」）；**一句话卖点**：端侧 agent 推理的瓶颈不是权重，而是
> 「两类状态对象在一条窄总线上的生命周期与拷贝调度」。

---

## 3. 问题定义、代价模型与不变量

### 3.1 状态对象与五动作

沿用综述的五问框架，本文把每个可复用单元定义为状态对象 `u`：**KV 页组**（同一前缀区间内若干连续页，
`page_size × k`）或**递归状态快照**（§4.1.1）。对每个 `u`，系统在每一步可以执行五个动作之一——
它们正好是五问在「动作空间」上的投影：**Retain**（留在 HBM，②放在哪里）、**Compress**（③搬多少的表示层）、
**Swap**（④何时搬/谁来搬）、**Recompute**（①保留什么的反面：只保留 token，代价是重算）、**Discard**
（①永久放弃）。

| 动作 | 效果 | 代价 | 我们的实测锚点 |
| --- | --- | --- | --- |
| Retain | 留在当前层（HBM） | 占用显存 | 4B：一份状态快照 49.5 MiB、1k token KV ≈32 MiB（32 KiB/token） |
| Compress | 降比特（fp16→int8/int4 KV；fp32→bf16/int8 状态） | 一次性量化 + 每次使用的解量化 | int8 KV kernel 1.8–2.05×（batch≥8/seq≥2K）但 ≲1× 在短序列；FP8 几乎零开销（vLLM 博客） |
| Swap | 搬到 host DRAM / NVMe | `bytes/BW_eff` ×2（出+入）+ 决策/调度开销 | PCIe4 实测 ≈5 GB/s 量级；NVMe 1.8 GB/s、eMMC 250 MB/s（KVSwap 引数） |
| Recompute | 丢弃，下次从更浅边界重算 | `tokens / prefill_tps` | MiniInfer 0.6B graph：1303 token prefill ≈ 90.8 ms（≈14k tok/s）；llama.cpp 0.6B：1303/207 ms（≈6.3k tok/s） |
| Discard | 永久丢弃 | 质量损失（不可逆） | 端侧默认（context shift 丢一半） |

### 3.2 决策不等式（可证伪的核心）

对任一边界 `u`，**只有当**下式成立才换出（其余情况重算更优）：

```
C_swap(u) + C_dequant(u)·h(u) + C_manage(u)  <  C_recompute(u)
C_swap(u)   = 2 · bytes(u) / BW_eff(t)                # 出+入，BW_eff 受前台争抢折减
C_recompute(u) = tokens(u) / prefill_tps(device)      # 与 batch、chunk 策略相关
C_dequant(u) = tokens_used(u) · per_token_dequant(t)  # 只在真正被 attention 读到的那部分上付
```

三个把「量化和调度拉进同一个不等式」的关键项：

1. `bytes(u)` 是**量化后的字节数**：int8 KV 把 `C_swap` 砍半，int4 砍到 1/4 → 换出在更短前缀上就回本
   （这正是「量化 × 换出」的协同点，见 §5.2 的 crossover 曲线）。
2. `BW_eff(t)` 是**被前台计算争抢后的有效带宽**：UMA 上由 §2.2 的 SERENO/MCSched 实测可知，把 I/O
   与 decode 混在一起会让双方都退化，所以调度器要显式留预算（开题报告：前台 ≥70%）。
3. `h(u)` 是**热度**（未来会被读到的概率）：`h` 高 → 保留/高精度；`h` 低 → 换出/低比特/丢弃。
   `h` 的估计来自 §1.1 的 workload 统计（轮次结构）与 attention 统计（H2O/QUEST 类）。
4. **working set 条件（EfficientAgent，本文新增的必要条件）**：局部不等式只是「搬一个对象值不值」；
   换出在系统层面还要求 **host/flash tier 装得下整个 agent pool 的 reuse working set `W`**：

```
offload 有净收益  ⇔  2·B(u)/BW_eff < tokens(u)/PP    （单体判据）
                     ∧  tier 容量 ≥ W(活跃 agent 的可复用上下文总量)   （系统判据）
若 W > tier: 只对「即将被复用且 tier 装得下」的对象写入；其余 refill 直接放弃，
             宁可下次全量重算，也不写一份"还没被读就被驱逐"的状态（否则写入带宽全浪费）。
```

   这条把「offload 收益不一致」的现象（同一策略在三个部署上加速/拖慢/无变化）解释清楚，也是 §4.4
   写策略（write-all vs write-filtered）的依据。

### 3.3 从我们实现里得到的四条硬不变量

1. **状态快照必须整对象一致**：`(Hv, Dk, Dv)` 逐层状态只在**同一 token 边界**上自洽，不能分层/分页搬
   （MiniInfer `state_pool.py` 的 slot 语义；SGLang 的 per-path state 与 vLLM 的 per-block state 同样如此）。
2. **页与状态的复用长度取 min，且所有权要绑定**：MiniInfer 把请求引用的页**截断**到状态边界
   （`kv_cache_manager.py:198-224`），避免把重算结果写回共享页；SGLang/vLLM 允许两组分头命中（vLLM 注释
   承认会出现「分叉」）。端侧要额外考虑：分叉会让「哪部分字节必须留住」变得不可预测，与显存硬预算冲突。
3. **复用长度受粒度损失影响**：页对齐（16/256 token）+ 快照稀疏 → 实测损失 13% 的后续轮 token
   （MiniInfer 0.868 vs llama.cpp slot 0.998）。端侧换出系统必须把「按需快照/按需 checkpoint」
   （SGLang 的 branching、vLLM 的 prefill checkpoint、llama.cpp 的 slot 天然连续）做进来。
4. **搬运是异步的，但完成必须有 fence**：一个逻辑上的释放决定不等于 CUDA/H2D/D2H 完成；MiniInfer 的
   arena + pinned slot + event（`rust_control_plane.py` 的 fence）已经把这条写成代码约束，本文把它推广到
   「状态对象租约 + 代际」。

---

## 4. 系统设计：EdgeAgent-KV（以 MiniInfer 为基座）

### 4.0 设计原则

1. **策略与字节分离**（沿用 MiniInfer 已有边界）：谁决定（Rust 控制面：价值密度、预算、租约）与谁搬字节
   （Python/PyTorch/CUDA：tensor、stream、event）严格分开；控制面只处理 CPU 值、页 ID/对象 ID、字节数与
   完成事件，不允许持有 CUDA 指针（`AGENTS.md` 的 Rust 边界不变量）。
2. **一个权威**：状态对象（KV 页组 / 递归状态快照）的 ID、代际、所有权、目录索引只由控制面写；数据面只
   按计划读写，完成后回报 fence。
3. **复用长度 = min(页命中, 状态边界)**，并把请求引用的页**截断**到状态边界（MiniInfer 已有实现，
   `kv_cache_manager.py:198-224`）：端侧显存是硬预算，绝不能让「两组分头命中」导致不可预测的字节占用。
4. **每个动作可逆且有回退路径**：换出失败/超时 → 回退为「就地重算」；量化失败 → 用上一份高精度副本；
   任何状态对象的释放都必须等到 fence（不是一个逻辑决定）。

### 4.1 状态对象与目录

```
StateObject {
  id, gen                # 控制面权威；gen 递增防止复用别名（MiniInfer 已有 page 0/代际语义）
  kind: KV_PAGE_GROUP | RECURRENT_SNAPSHOT
  tokens: [start, end)   # 该对象覆盖的 token 区间（页对齐；快照必须落在 token 边界）
  bytes(precision)       # fp16/int8/int4 三档
  tier: HBM | DRAM | FLASH
  refcount, lock_ref     # 与 radix 节点/请求绑定（页用 path-lock；快照用节点引用，见 §3.3）
  k_est                  # 未来窗口内预计被读次数（由 workload 统计 + attention 热度估计）
  rho                    # 价值密度 = v / bytes（v 来自复用收益：命中长度 × prefill 单价）
}
```

- **对象目录**（object directory）：`token 前缀 → 对象 id` 的映射由 radix 树承担（复用 MiniInfer 的
  `RadixCache` + `snapshot_id`）；目录只记 (id, gen, tier)，不记字节内容。
- **量化表示**：同一对象可有多种精度副本（HBM 高精度、FLASH 低比特），目录记录每个副本的 tier 与精度，
  避免「以为在显存里其实只有 int4」这类错误。
- **租约**：请求准入时对将被复用的对象取租约（refcount+1，并决定 tier 与精度）；租约内对象不可被换出/改精度；
  租约释放后对象回到候选集。

#### 4.1.1 精确定义：什么是「递归状态快照」（综述明确要求，必须写进论文）

以 Qwen3.5 系列（MiniInfer 已实现）为例：

- **一个快照 = 全部 linear-attention 层在同一个 token 边界 `t` 上的运行状态**：每层的 `conv_state`
  （depthwise 因果卷积最近 `k` 个输入，模型精度）与 `recurrent_state`（gated DeltaNet 的 `(Hv, Dk, Dv)`，fp32）。
  0.8B：24 层 → **18.8 MiB/份**；4B：24 层 → **49.5 MiB/份**（`hybrid_state_spec().bytes_per_snapshot()`）。
- **必须整对象原样恢复的字节**：上述 `(conv, recurrent)`。它们只是前缀的函数，**不能按 token 切片重建**，
  也不能分层/分页搬运或恢复（同一 token 边界上的各层状态才自洽）。
- **可以重算、因此不进快照**：full-attention 层的 K/V（paged KV，页级复用/页级重算）、token 序列本身；
  以及各层 hidden states——**HCache 的路线**（存 hidden states + 少量计算重建 KV）与本文快照是**不同的对象**，
  论文里必须显式对比而不是混用。
- **本文有意排除**（避免概念膨胀）：agent 控制栈、工具执行状态、进程状态（那是 KVTether/MemGPT 一类的
  *应用语义*；本文只把它们的可观测信号当作 `k_est`/TTL 的输入）、采样器/RNG 状态。
- **恢复语义**：命中时把快照 `copy_` 进请求运行缓冲；与「从更浅边界重算」在**贪心 token 级**等价
  （MiniInfer 的 e2e 测试验证过），但**不保证与全量重算 bit-exact**（chunk 边界不同带来浮点差异）——
  §7.4 的证伪条件覆盖这一点。

### 4.2 三层 tier 管理（HBM / DRAM / FLASH）

- **HBM**：当前活跃请求的工作集 + 热对象。预算由 `gpu_memory_utilization` 扣除权重后动态计算（MiniInfer 已有）。
- **DRAM**：冷对象的默认家。用 **pinned memory** 做传输缓冲（实测 pinned D2H 13.15 GB/s / H2D 12.73 GB/s，
  pageable 只有 10.24 GB/s；`results/llama_cpp_vs_miniinfer_agent.md` §6 的测量脚本）。
- **FLASH**：长空闲（τ-bench 真实会话空闲从分钟到小时，AgentSysBench）或超预算对象的归档层；按 **页组**读，
  避免 KVSwap 实测的「512B 随机读只有 <6% 有效带宽」。
- 三层之间的搬迁只有一个入口 `transfer(obj, src, dst, stream, fence)`；**所有**搬迁都必须带完成事件，
  完成前对象在目录里标记 `in_transit`（不可读、不可驱逐）。

### 4.3 拷贝调度（copy schedule）——本文的一等公民

端侧 offload 的成败不在「搬不搬」，而在「**谁在什么时刻、用哪条通道、以多大粒度、搬多少字节、和哪步计算重叠**」。
本文的拷贝调度器解决四个子问题：

**(a) 粒度**：页组（例如 16 页 = 256 token 的 KV，0.6B 上 ≈28 MiB；4B hybrid 上 ≈8 MiB）作为最小传输单位——
足够大以摊薄启动/延迟（NVMe 上 512B 级随机读有效带宽 <6%），又不至于让一次传输阻塞太久。

**(b) 通道与发起方**：
- CPU 发起 + `cudaMemcpyAsync`（最简，pinned 缓冲）——本机实测 13 GB/s 级；
- **GPU 发起 I/O**（BaM/CoPilotIO/Tutti 路线）——省掉 CPU 往返、避免轮询侵占 SM，是端侧 NVMe 的目标路径；
- 直接 I/O（`io_uring`）→ pinned 缓冲 → H2D 的两段式与 GPUDirect Storage 的一体式需要按设备能力选择。
> 判据：当 `bytes / BW_peak` 与 kernel 时间同量级时，**发起方的 CPU/SM 开销与轮询占用**会变成瓶颈
> （CoPilotIO 的结论）；端侧 SM 少、功耗紧，优先 GPU 发起。

**(c) 时间轴（与计算交错）**：把搬迁切成 micro-batch，插在 chunked prefill 的 chunk 边界与 decode 步之间；
MiniInfer 已有 chunked prefill（`max_extend_len`）与 overlap executor，可直接复用其流/事件机制。
带宽预算：前台保留 ≥70%（开题报告），后台搬迁使用剩余配额；做成 **token bucket**（按 token/秒 而非字节/秒，
便于与 prefill 的 shape 对齐）。

**(d) 完成与回滚**：对象状态机 `resident → in_transit → resident(新 tier)`；失败/超时 → 回滚到源 tier 并
把该对象标为「不可搬迁一个窗口」，同时**就地重算**兜底（正确的降级路径）。

### 4.4 调度算法：价值密度 + 预算感知 + prefix-aware

**准入（admission）**：与 Sarathi-Serve 类似的 stall-free 批，但预算约束里多两项——`bytes(HBM 里需保留的对象)`
与 `后台搬迁配额`；前缀命中长度同时给出「将复用的对象集合」→ 一次性取租约（避免命中后才发现对象在被换出）。

**周期决策（每 100 ms 或每 N 步）**：对每个未被租约锁定、且处于候选集的对象 `u`，在四个动作里选：

```
输入: B(u) 字节; k(u) 未来窗口预计读次数; R(u)=tokens(u)/PP 重算成本; λ_m 显存压力; bw 可用带宽配额
动作:
  keep(u)      : 留在 HBM               成本 = B(u) 的 HBM 预算
  demote(u)    : 搬到 DRAM/FLASH        成本 = B/BW (+ 未来 k 次读的 B/BW 若就地读)
  promote(u)   : 搬回 HBM               成本 = B/BW
  discard(u)   : 丢弃, 需要时重算         成本 = R(u) + (可能的尾部延迟)
选择: 最小化 Σ cost, 受 Σ keep(u).B(u) ≤ HBM_budget 与 Σ transfer_bytes ≤ bw 约束
启发式: 先按 ρ=收益/字节 排序; 对每个 u:
  if k(u)==0 且 空闲 ≥ TTL(u): demote/discard
  elif k(u) 大: promote(u)  (读一次留住的成本 ≪ 每步跨链路读)
  elif R(u) < 2·B/BW: discard + 重算
```

**写策略（working-set 感知，EfficientAgent 的落点）**：

```
if  tier 容量 ≥ W_est:  write_all       # 所有结束边界都写页组/快照
else:                   write_filtered  # 只写"下次会被复用且 tier 装得下"的对象；放弃大 refill
# W_est：整个活跃 agent pool 的可复用上下文总量（stack-distance 式估计，从 agent 历史推）
```

- **两类对象的优先级**（I1 的落点）：tier 紧张时，**快照对象**（不可切片、恢复贵、往往被整段复用）优先
  retain/promote；**KV 页组**（可页级部分重算、可页级淘汰）优先 demote/discard。
- **传输粒度**：以页组为单位（KVSwap 实测 512 B 随机读 < 6% 有效带宽）；写入 flash 时把**写放大与耐久**
  计入成本（HiFC 的结论）。
- **可抢占传输**：大 refill 的写入可被 promote 打断，打断点记在对象状态机里；失败回退为「就地重算」。
- **目标函数**（含 P5）：在 `Σ transfer_bytes ≤ 配额`、`MC 压力 ≤ 阈值`、`前台 jank / deadline ≤ 预算`
  的约束下最大化 goodput——而不是单纯最小化 TTFT。

关键点（与文献的差异）：**TTL/热度不是从访问日志学的，而是从 agent 的轮次结构推出来的**——
`k(u)` 的估计直接用「该会话是否处于等待工具返回/等待用户输入」这一可观测状态（τ-bench/AgentSysBench 的
空闲分布），以及「turn 边界命中率骤降 ~55%」这一统计（Agentic Coding in the Wild）。这把应用层语义
（开题报告的 Session Analyzer）与底层搬迁决策连了起来。

**prefix-aware 的部分**：复用长度取 min(页命中, 状态边界)（§3.3）；对 hybrid 模型额外做
**branching 式补点**（SGLang 思路）：本次重算若跨越了更深的页边界，就顺手在该边界写一份状态快照
（我们的 `_capture_state_snapshot` 已经按页采样，只需去掉「只留最近 K 份」的硬限制，改为按 ρ 决定保留）。

### 4.5 量化策略（与拷贝调度联合）

| 层 | KV 精度 | 递归状态精度 | 依据 |
| --- | --- | --- | --- |
| HBM（热） | fp16（或 fp8 若 kernel 支持） | fp32（数值敏感） | 我们的 int8 KV 在 batch=1/seq≲1K 只有 0.87–1.05×；hybrid 的递归状态是数值敏感项 |
| DRAM（温） | int8（per-(token, head) absmax，我们已有 kernel） | bf16 | 减半传输字节 → 换出交叉点前移 |
| FLASH（冷） | int4（分组 + 残差） | int8 + per-head scale | 只在恢复时付一次解量化；配合 CacheGen 式比特流 |

**「物化 vs 内核内解量化」的判据**（来自 llama.cpp PR #27390 与 vLLM FP8/TurboQuant 实测）：
- 若 `解量化后的字节` 会被 attention 读多次（长上下文、多步），**物化**更划算（一次反量化，后续零开销）；
- 若只读一次（短前缀、单步），**内核内解量化**更划算（省一次读写）；
- 我们已有的 int8 KV 内核（cp.async 流水 + 在线 softmax + GQA tile 复用）就是内核内路线；
  物化路线可以作为「promote 时顺带反量化」的特例实现（搬回来的同时写 HBM 的高精度副本）。

### 4.6 与 MiniInfer 现有代码的接口（落地路径）

| 需要的能力 | MiniInfer 现状 | 本文要加的 |
| --- | --- | --- |
| 页/状态对象的所有权与代际 | `RadixCache`（页 + `snapshot_id`）、`(page_id, generation)` 语义 | 对象目录 + 租约 + `in_transit` 状态 |
| 状态快照池 | `StatePool`（固定槽位 + LRU；4B 49.5 MiB/份） | 三层 tier + 按 ρ 保留 + 可量化副本 |
| KV 量化内核 | `store_kv_cache_int8` / `attention_kv_int8`（decode-only，微基准 1.8–2.05×） | 补 int8 **extend** kernel（当前唯一缺口）；int4 分组量化 |
| 拷贝与 fence | arena + pinned slot + event（`rust_control_plane.py` 的 `in_flight_depth`/`device_fence`） | 传输队列 + token bucket + 完成回执 |
| 调度 | continuous batching + chunked prefill + 压力下 retract | 预算约束里加入搬迁配额与对象租约 |
| 观测 | `StepOutput`（prefix/state/page hit）、`kv_cache_mgr.get_stats()` | 每对象的 tier/精度/搬迁字节/命中贡献 |

---

## 5. 成本模型与协同点（全部常数实测）

### 5.1 实测常数（本机：RTX 4060 Laptop 8 GB，WSL2，pinned 缓冲）

| 常数 | 实测值 | 来源 |
| --- | --- | --- |
| PCIe H2D / D2H（pinned） | **12.73 / 13.15 GB/s**（pageable 10.24） | `torch` 256 MB 拷贝探针（本文 §6 脚本） |
| 有效搬迁带宽（含争抢/非连续） | ≈峰值 40–60% | 由 `-nkvo` 反推（见 5.3） |
| prefill 速率（单流） | 0.6B 16.6k tok/s；0.8B hybrid 10.2k；4B Q4_K_M 2.26k tok/s | `llama-bench pp512` |
| decode（单流） | 0.6B 154.7；0.8B hybrid 117.6；4B Q4_K_M 65.0 tok/s | `llama-bench tg128` |
| KV 字节/token | 0.6B dense 112 KiB；0.8B hybrid 12 KiB；4B hybrid 32 KiB | 层数×2×kv_heads×head_dim×2B |
| 递归状态快照 | 0.8B ≈18.8 MiB/份；4B ≈49.5 MiB/份 | `hybrid_state_spec().bytes_per_snapshot()` |
| int8 KV 内核相对收益 | 1.8–2.05×（batch≥8 或 seq≥2K）；≤1.05×（batch=1 且 seq≲1K） | `kernels/csrc/README.md:299-341` |
| 端侧存储带宽（引数） | NVMe ≈1.8 GB/s；eMMC ≈250 MB/s；移动 DRAM ≈100 GB/s | KVSwap（arXiv:2511.11907） |

### 5.2 三条不等式（把量化写进换出决策）

对覆盖 `N` 个 token 的 KV 页组 / 一个状态快照对象 `u`：

```
C_recompute(u) = N / PP(device, model, batch)                     # 重算
C_move(u,p)    = 2 · B(u,p) / BW_eff(tier→HBM)                    # 换出 + 回载（精度 p）
C_read(u,p)    = k · B(u,p) / BW_eff                              # 每步就地读（不 promote）
C_quant(u,p)   = N · c_q  （一次性量化）+ h(u) · N · c_dq（每次使用解量化）
```

**协同点 1（量化前移交叉点）**：`C_move(u, int8) = ½ C_move(u, fp16)` → 换出在**更短**的前缀上就回本：
以 0.8B hybrid + NVMe 为例，`C_move(fp16) = 2×12KiB×N/1.8GB/s = 13.7µs·N`，
`C_recompute = N/10223 tok/s = 97.8µs·N` → 换出只要 `p > 0.14` 就划算；改成 int8 后 `p > 0.07`。
**结论**：端侧换出的门槛低得惊人——真正的问题不是「值不值得搬」，而是「**搬的时候别把前台计算拖慢**」。

**协同点 2（promote vs 就地读）**：一个对象若未来会被读 `k` 次，promote 一次的成本是 `B/BW`，
就地读是 `k·B/BW`；因此 **k ≥ 2 就必须 promote**（把状态搬回 HBM），否则每个 decode 步都要付一次链路成本。
这就是 `-nkvo` 的失败机理（见 5.3）。

**协同点 3（解量化的位置）**：若 `h(u)`（未来被读步数）大，物化反量化（一次 D2H→H2D 顺带转 fp16）；
若 `h(u)=1`，内核内解量化（我们已有 kernel）。判据写成 `h·N·c_dq ≷ B/BW`。
（学位论文层面的对应：TU Delft 的 **EMPT-KV** 把压缩/解压固定放在 reload 路径并保持 BF16 数值格式——即本文
「物化」一侧的硬件化实现；把它的 2× 压缩比代入即可作为 `c_dq` 的上界估计。）

**与已有 κ_crit 公式的关系**：`Understanding Bottlenecks for Efficiently Serving LLM Inference With KV Offloading`
（技术报告 2025）给出临界比 `κ_crit = (F_pf / B_kv) · (BW / C_eff)`，并实测在 KV offload 下 prefill 转为访存受限、
**99% 延迟落在 PCIe 上**、GPU 仅用 28% TDP。本文的 §3.2/§5.2 是它的**动作级离散版本**：对每个对象、每种精度在
五动作里选一个，并把 working set 条件（EfficientAgent）与解量化开销显式并入。两者可互相校准——
κ_crit 做粗筛（这个设备/模型组合是否进入"传输受限"区），本文的不等式做逐对象决策。

### 5.3 worked example：4B hybrid 的一个 1400-token 会话前缀

- 对象：KV 1400 token × 32 KiB = **43.8 MiB**（fp16）+ 递归状态快照 **49.5 MiB** ≈ 93 MiB。
- `C_recompute`：1400 / 2260 tok/s（4B Q4_K_M 单流）= **620 ms**（远端 Q4_K_M 实测 pp512=2259）。
- `C_move`（fp16，pinned 实测 13 GB/s）：2 × 93 MiB / 13 GB/s = **15 ms** → 换出比重算便宜 **41×**。
- `C_move`（int8 KV + bf16 状态）：约 7.5 ms。
- **反例（实测）**：把 KV 常驻主机内存、每步跨链路读（llama.cpp `-nkvo`，8 会话 × 2k 上下文）：
  decode 54.7 → **4.4 tok/s（−12.4×）**，整轮 wall 3.47 → 26.10 s。带宽不是不够（13 GB/s 搬 1.25 GB/步只需
  96 ms），而是**没有 promote/预取/重叠**，链路延迟直接进了每个 decode 步的临界路径。
- **本机算例的直觉（v2 修正）**：0.6B 上重算 1 token 花 `1/16.6k = 60 µs`，而搬该 token 的 KV 只要
  `112 KiB/13 GB/s = 8.6 µs`（eMMC 250 MB/s 也只有 460 µs/千 token）——**单体判据**下换出几乎总是划算。
  但这只是 §3.2 的第一条；**真正的门槛是 tier 能否装下 agent pool 的 reuse working set `W`**：
  EfficientAgent 实测同一 offload 策略在不同部署上「加速/拖慢/无变化」，而 `-nkvo` 是「每步跨链路读、
  无 promote」的极端反例（decode −12.4×）。**因此本文的调度问题不是"要不要搬"，而是"给谁多大 tier、
  哪些写入该丢、什么时机 promote"。**
- **方法论警示**：SparKV（已撤稿）说明「传输 vs 重算」的收益极易被模型假设主导；本文只用**本机实测**常数，
  且要求每个判据都能被实验证伪（§7.4）。

---

## 6. 实现计划（在 MiniInfer 上分四步，每步可独立验证与回滚）

| 里程碑 | 内容 | 验证 | 回滚 |
| --- | --- | --- | --- |
| **M1 对象化 + 目录**（2–3 周） | 把 `RadixCache` 的页与 `StatePool` 的快照统一成 `StateObject`（id/gen/tier/租约）；目录、`in_transit` 状态；不改策略（等价于现状） | 全量单测 + τ-bench 命中率与现状一致（0.632/0.868） | 保留旧路径开关 |
| **M2 三层搬迁 + fence**（3–4 周） | pinned 缓冲池、`transfer()` API（流/事件/回执）、DRAM 层、FLASH 层（页组文件）、失败回滚；先在**冷对象**（会话空闲 > T）上开启 | 搬迁正确性对拍（搬出再搬回，logits 逐 token 一致）；`-nkvo` 式反例复现与消除 | 关掉搬迁即回 M1 |
| **M3 调度器 + 量化协同**（4–6 周） | 价值密度/预算感知的周期决策、token bucket 带宽配额、promote/demote/discard；int8 KV extend kernel；状态 bf16/int8 副本；`h·c_dq ≷ B/BW` 判据 | 消融矩阵（§7）；端到端 TTFT/TPOT/峰值显存；与 llama.cpp 基线对比 | 逐策略开关（先关决策器，再关量化） |
| **M4 端侧实测**（4 周） | Jetson Orin（UMA）移植：`-nkvo` 式的「共享总线」约束、功耗/热探针、能耗指标 | 与 RTX 4060 对照（UMA vs PCIe）；能耗/焦耳每 token | 保留 x86 路径 |

**工程量估计**：M1–M2 是本仓库现有 Python 引擎的扩展（~1500 行 + Rust 侧对象/租约 ~500 行）；
M3 的调度器宁可写成 Rust（避免 Python 周期任务的开销，也符合既有边界）。

---

## 7. 评测方案（baselines / 指标 / 消融 / 风险）

### 7.1 基线（全部在同一台设备、同一数据集、同一并发）

1. **llama.cpp 默认**（stateful slot + context shift 丢弃重算）——本文实测：dense 0.674/0.998、4B Q4_K_M 8 并发可行；
2. **llama.cpp `-nkvo`**（KV 常驻主机内存，无调度）——本文实测：decode −12.4×（作为「无调度换出」的下界）；
3. **llama.cpp KV q8_0**（KV 量化但不换出）——本文实测：容量而非速度；
4. **MiniInfer 当前**（paged radix + 状态快照 + int8 权重）——本文实测：跨会话共享但粒度有损、hybrid 未进图；
5. **（可选）vLLM/SGLang 云端配置的同模型结果**——只作「云端假设」的参照，**不能把它们的传输时间套到 UMA**
   （综述要求：Mooncake/Strata/DirectKV 的收益依赖各自互连与节点资源）。
6. **端侧换出基线**：KVSwap/DynaKV 式（全量 KV 落盘 + 成组预取/动态分簇），至少在两个紧内存档位复现；
7. **恢复方式基线**：HCache 式（存 hidden states + 部分重算恢复 KV）——若 hybrid 模型下不适用，说明原因并给出
   「KV 快照 + 快照对象」的等价对照；
8. **争抢控制基线**：SERENO/MCSched 式「静态让出窗口」与 CORE 式「固定频率/不协同 governor」，用于画 I4 的
   帕累托前沿（前台 jank vs LLM 吞吐）；带宽限制类方法可参照 AsyncMLock（BWLOCK 系，user-space 标注 + 内核限带宽）。
9. **层迁移/让路类基线**：Penn State 式「I/O 等待期间迁层到 CPU 执行」与 EMPT-KV 式「reload 路径解压」，分别作为
   I2/I4 的对照实现。

### 7.2 指标

- **复用**：整体/后续轮命中率、`page/state` 分解命中（MiniInfer 已有）、因状态边界而多算的 token 数；
- **时延**：TTFT（首轮/后续轮分开）、TPOT、p95/p99（长尾），并把「搬迁时间」单列（`transfer_ms`）；
- **吞吐与容量**：可并发会话数、可服务上下文长度、峰值显存（HBM/DRAM/flash 三层各多少）、
- **搬迁效率**：搬迁字节、有效带宽（区分前台/后台）、`in_transit` 驻留时间、回退次数；
- **能耗与端侧健康度**（Jetson/手机）：每 token 焦耳、每请求焦耳、热降频事件数；**前台 jank 率**、
  实时任务 **deadline miss**、**内存控制器压力**（无 MC 探针时用 memory stall / LLC miss 替代并注明）、
  **真实 flash 字节（含写放大）**、tier 实际容量与 `W_est` 的偏差（§3.2 的系统判据）；
- **质量**：GSM8K/τ-bench 任务成功率（量化后的精度损失；沿用 `benchmark/bench_gsm8k.py` 与 agent 轨迹）。

### 7.3 消融矩阵

| 变量 | 取值 |
| --- | --- |
| 是否换出 | 常驻 HBM（现状）/ 换出但无调度（`-nkvo` 式）/ 本文调度 |
| 量化 | KV fp16 / int8 / int4；状态 fp32 / bf16 / int8 |
| 拷贝调度 | 同步阻塞 / 异步无预算 / token bucket + 前台 ≥70% / + GPU 发起 I/O |
| 粒度 | 页组 8/16/64 页 |
| 状态策略 | K=2 硬限（现状）/ 按 ρ 保留 / branching 补点 |
| 负载 | τ-bench 8×3（本文）/ 更长会话（`--turns 8`）/ 交错到达（新增 harness 模式）|

### 7.3.1 可借鉴的评测方法（来自学位论文层面的核对，§8.9）

- **SLO 分解**：`队列等待 vs 服务时间` + goodput + 尾延迟（University of Helsinki 的 vLLM 部署论文）——
  本文的 TTFT 对比必须做同样分解，否则「引擎慢」与「排队久」会混在一起。
- **KV 质量指标**：复用有效性用 **KV drift（半局部化）+ attention mass 分布**（UT Austin 的 Block-Wise KV 论文）；
  压缩/量化用**解码层输出差异**而非重建误差（PoliTo 的低秩 KV 论文）——比 PPL 更贴合本任务。
- **端侧测量模板**：分 prefill/decode × 精度（BF16/Q8_0/Q4_K_M）× 功耗模式三轴（Chalmers 的 llama.cpp
  Jetson/H100 论文）；能耗工具与误差须交代（Aalto 的能耗测量综述：nvidia-smi/RAPL/PowerSensor3 的采样限制）。
- **统计与基准**：配对 t 检验/Spearman（Aalto/KTH 的量化-能耗论文）；真实 agent 基准 + **JCT**（Continuum 用
  SWE-bench Verified / BFCL / OpenHand）而不是只看 TTFT。
- **成本模型写法**：Continuum 的「重算/重载成本 vs 驱逐排队延迟 → TTL」与 TU Dresden 的「解析成本模型 + 何时值得」
  是本文 §3.2/§5.2 最直接的对标写法。

### 7.3.2 硕士层面的选题空位（学位论文核对结论，用于开题/选题论证）

1. **没有任何一篇硕士论文把「KV/递归状态换出 + 量化 + 拷贝调度」三者联合优化**：KV 侧单独做压缩/选择/放置
   （Adap-KV、EMPT-KV、FeFET、TraCT），量化侧单独评权重/激活（Aalto、KTH），拷贝调度单独做（VT NUMA、PoliTo 层放置）。
2. **agent 多轮 KV 生命周期在硕士层面仅见 Continuum（TTL，数据中心）**，没有把「工具调用时长不确定性 + 能耗 +
   端侧内存预算」统一建模的工作。
3. **端侧（手机/Jetson/Apple Silicon）KV 分层换出到 NVMe/统一内存的硕士级系统实现基本空白**——相关概念只出现在
   arXiv/会议论文（KVSwap、TierKV、DUAL-BLADE 等）。
4. **UMA/Apple Silicon 上的 KV 拷贝能耗模型缺失**（ETH 只做 GPU 架构剖析、CMU WebLLM 不含能耗建模）。

→ 结论：本文的选题在**硕士/学位论文层面是空位**，而在会议层面有明确的最近邻（§2.8）——写作时要把这两层分开陈述。

### 7.4 预期结果与**证伪条件**（重要）

- 预期：在 8 GB 卡上把「4B 类模型可并发的 agent 会话数」从 1–2 提到 ≥4，后续轮命中率从 0.868 提到 ≥0.95，
  TTFT 后续轮不因换出而退化超过 10%。
- **证伪条件**：若在 UMA/端侧设备上实测 `C_move + C_dequant > C_recompute` 对多数对象成立（例如 eMMC +
  极短会话、或 UMA 争抢使 BW_eff 掉到峰值 20% 以下），则本文的「换出优先」主张不成立，
  应退化为「只在空闲长尾对象上换出」的弱版本——这也是本文要显式给出的边界。

### 7.5 风险与缓解

| 风险 | 缓解 |
| --- | --- |
| 端侧带宽争抢使换出反而变慢（SERENO/MCSched 的实测风险） | token bucket 配额 + 前台 ≥70% + 只看「后台带宽利用率」这一个旋钮；把争抢量化成 `BW_eff(t)` 的在线估计 |
| 量化导致 agent 任务失败（工具参数/实体丢失） | 混合精度（热层高精度）+ 只对 `h(u)` 低的对象降比特；用 τ-bench 任务成功率守门 |
| 状态量化的数值风险（递归状态 fp32→bf16/int8） | 逐 token 对拍（复用路径 vs 全量重算必须一致到贪心 token 相同）；失败则回退 fp32 |
| 我们引擎当前 hybrid 慢（28 vs 189 tok/s） | 先补 CUDA graph 兼容（快照写回移出图、ping-pong 槽位——SGLang 已有做法），否则端到端收益会被引擎开销淹没 |
| 数据集代表性（8×3 太短、同批到达） | 增加 `--turns 8` 与交错到达模式；引用 KVCache-in-the-Wild/AgentSysBench 的真实分布做校准 |
| **tier 装不下 reuse working set → 换出收益转负**（EfficientAgent 的核心发现） | write_filtered 策略 + `W_est` 在线估计 + 阈值告警（`tier/W_est < 1` 时停写大 refill）；把「offload 盈亏点」作为显式对照实验 |
| 量化与换出的协同被解量化开销抵消（P3） | 逐 tile 测量 `c_dq`；`h·N·c_dq ≷ B/BW` 判据 + 物化/内核内两条实现对照；精度用 τ-bench 任务成功率守门 |

---

## 8. 参考文献（按主题；均为本次检索核对过的一手来源，venue 以官方页为准）

### 8.1 端侧/边缘运行时、硬件与能耗
1. llama.cpp（开源项目，2023–），https://github.com/ggml-org/llama.cpp
2. MLC-LLM（开源项目，2023–2024），https://github.com/mlc-ai/mlc-llm
3. MNN-LLM: A Generic Inference Engine for Fast Large Language Model Deployment on Mobile Devices, arXiv preprint 2025, https://arxiv.org/abs/2506.10443
4. PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU, SOSP 2024, https://arxiv.org/abs/2312.12456
5. PowerInfer-2: Fast Large Language Model Inference on a Smartphone, arXiv preprint 2024, https://arxiv.org/abs/2406.06282
6. KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models, SOSP 2025, https://doi.org/10.1145/3731569.3764843
7. EdgeMoE: Empowering Sparse Large Language Models on Mobile Devices, IEEE TMC 2025, https://arxiv.org/abs/2308.14352
8. Fast On-device LLM Inference with NPUs, ASPLOS 2025, https://arxiv.org/abs/2407.05858
9. MELTing Point: Mobile Evaluation of Language Transformers, MobiCom 2024, https://arxiv.org/abs/2403.12844
10. Understanding the Performance and Power of LLM Inferencing on Edge Accelerators, PAISE@IPDPS 2025, https://arxiv.org/abs/2506.09554
11. HeteroInfer / Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference, SOSP 2025, https://arxiv.org/abs/2501.14794
12. Rethinking DVFS for Mobile LLMs: Unified Energy-Aware Scheduling with CORE（默认 governor 不协同 → 延迟 +23.0–40.4%；CORE 把 TTFT −8.5–17.7%、TPOT −27.8–39.6%）, MLSys 2026, https://proceedings.mlsys.org/paper_files/paper/2026/hash/136b9a13861308c8948cd308ccd02658-Abstract-Conference.html
13. MNN-AECS: Energy Optimization for LLM Decoding on Mobile Devices via Adaptive Core Selection, arXiv preprint 2025, https://arxiv.org/abs/2506.19884
14. Sustainable LLM Inference for Edge AI, ACM TIoT 2025, https://doi.org/10.1145/3767742
15. A Measurement Study of LLM Inference Trade-offs Across Edge Continuum Hardware, arXiv preprint 2026, https://arxiv.org/abs/2609.08307
16. Inference in the Shadows: Taming Memory Bandwidth Contention in Mobile LLM Inference with SERENO, OSDI 2026, https://www.usenix.org/system/files/osdi26-xin.pdf
17. MCSched: Memory-Controller-Aware Scheduling for Embodied LLM Workloads on NVIDIA Jetson, APSys 2026, https://doi.org/10.1145/3838177.3841726
18. Edge-Inference Governors Need Memory-Clock State, arXiv preprint 2026, https://arxiv.org/abs/2606.16106

> 注：**SparKV（arXiv:2604.21231）已被作者撤稿**（建模假设错误影响结论），本文不作为证据引用，只在 §5.2 用作
> 方法论警示。

### 8.2 云端 KV 分层与换出
19. FlexGen, ICML 2023, https://arxiv.org/abs/2303.06865
20. ZeRO-Infinity（**训练**侧异构 offload 引擎，只作机制来源）, SC 2021, https://arxiv.org/abs/2104.07857
21. Cost-Efficient LLM Serving for Multi-turn Conversations with CachedAttention（arXiv 2024-03；**不是最早的多轮 KV 复用**）, ATC 2024, https://www.usenix.org/system/files/atc24-gao-bin-cost.pdf
22. HCache: Fast State Restoration in LLM Serving（存**层间 hidden states** 再重建 KV，与本文「快照」是不同对象）, EuroSys 2025, https://chenyoumin1993.github.io/papers/eurosys25-hcache.pdf
23. Stateful Large Language Model Serving with Pensieve（arXiv 2023-12，早于 CachedAttention）, EuroSys 2025, https://arxiv.org/abs/2312.05516
24. InfiniGen, OSDI 2024, https://arxiv.org/abs/2406.19707
25. CacheGen, SIGCOMM 2024, https://arxiv.org/abs/2310.07240
26. LMCache, arXiv preprint 2025, https://arxiv.org/abs/2510.09665
27. Mooncake (A KVCache-centric Architecture for Serving LLM Chatbot), FAST 2025, https://arxiv.org/abs/2407.00079
28. Strata: Hierarchical Context Caching for Long Context LM Serving, OSDI 2026, https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang
29. DirectKV: No Buffer, No Bottleneck（零拷贝 KV offload；**前提是 NVLink-C2C 的 GH200/GB200**）, OSDI 2026, https://www.usenix.org/conference/osdi26/presentation/luo
30. ECHO: Efficient KV Cache Offloading with Lossless Prefetching, OSDI 2026, https://www.usenix.org/conference/osdi26/presentation/liu-guangda
31. Tutti: Making SSD-Backed KV Cache Practical（GPU io_uring + slack-aware；服务器 GDS/NVMe 前提）, arXiv preprint 2026, https://arxiv.org/abs/2605.03375
32. HiFC: High-efficiency Flash-based KV Cache Swapping, NeurIPS 2025, https://proceedings.neurips.cc/paper_files/paper/2025/hash/4431224d3762aa655f0aee4eaf04ff16-Abstract-Conference.html
33. Bidaw: Bidirectional Computation–Storage Awareness, FAST 2026, https://www.usenix.org/conference/fast26/presentation/hu-shipeng
34. KVSwap: Disk-aware KV Cache Offloading for Long-Context On-device Inference, **MobiSys 2026**（arXiv 2025）, https://eprints.whiterose.ac.uk/id/eprint/240121/
35. DynaKV: Long-Sequence LLM Decoding on Smartphones, arXiv preprint 2025, https://arxiv.org/abs/2511.07427
36. TierKV: Long-Context On-Device LLMs via Predictive Multi-Tier KV Caching, arXiv preprint 2026, https://arxiv.org/abs/2609.21172

### 8.3 拷贝/传输调度与带宽争抢
37. CoPilotIO: CPU as a Co-Pilot for GPU I/O to Free GPU Compute, OSDI 2026, https://www.usenix.org/conference/osdi26/presentation/chen-guanyi
38. BaM: GPU-Initiated On-Demand High-Throughput Storage Access, ASPLOS 2023, https://arxiv.org/abs/2203.04910
39. KVDirect: Distributed Disaggregated LLM Inference, arXiv preprint 2025, https://arxiv.org/abs/2501.14743
40. SpeCache: Speculative Key-Value Caching, arXiv preprint 2025, https://arxiv.org/abs/2503.16163
41. Prefetching Model Weights and KV-Cache in Distributed LLM Serving, arXiv preprint 2025, https://arxiv.org/abs/2501.08192
42. ShadowServe: Interference-Free KV Cache Fetching, arXiv preprint 2025, https://arxiv.org/abs/2509.16857
43. Swarm: Co-Activation Aware KVCache Offloading Across Multiple SSDs, arXiv preprint 2026, https://arxiv.org/abs/2603.17803
44. An I/O Characterizing Study of Offloading LLM Models and KV Caches to NVMe SSD, CHEOPS@EuroSys 2025, https://dl.acm.org/doi/10.1145/3719330.3721230
45. Understanding Bottlenecks for Efficiently Serving LLM Inference With KV Offloading, arXiv preprint 2026, https://arxiv.org/abs/2601.19910
46. NIXL / Dynamo KVBM（NVIDIA 官方文档）, https://docs.nvidia.com/dynamo/components/kvbm

### 8.4 换出 vs 重算的成本模型
47. Compute Or Load KV Cache? Why not Both?, ICML 2025, https://arxiv.org/abs/2410.03065
48. KVPR: I/O-Aware KV Cache Partial Recomputation, Findings of ACL 2025, https://arxiv.org/abs/2411.17089
49. LLM KV-cache: To Restore or To Recompute, HotStorage 2025, https://dlnext.acm.org/doi/10.1145/3837053.3837336
50. CAKE: Cascading and Adaptive KV Cache Eviction, ICLR 2025, https://arxiv.org/abs/2503.12491
51. KV Cache Offloading for Context-Intensive Tasks, arXiv preprint 2026, https://arxiv.org/abs/2604.08426
52. Continuum（KV TTL 调度）, arXiv preprint 2025, https://arxiv.org/abs/2511.02230
53. A Policy-Driven Runtime Layer（agent 感知的生存期驱逐 + 预取）, arXiv preprint 2026, https://arxiv.org/abs/2605.27744
54. SwiftCache（多轮 KV 换出通道）, arXiv preprint 2026, https://arxiv.org/abs/2606.16135

### 8.5 KV 量化与压缩
55. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache, ICML 2024, https://arxiv.org/abs/2402.02750
56. KVQuant: Towards 10 Million Context Length, NeurIPS 2024, https://arxiv.org/abs/2401.18079
57. KV Cache is 1 Bit Per Channel（Coupled Quantization）, NeurIPS 2024, https://proceedings.neurips.cc/paper_files/paper/2024/file/05d6b5b6901fb57d2c287e1d3ce6d63c-Paper-Conference.pdf
58. ZipCache, NeurIPS 2024, https://arxiv.org/abs/2405.14256
59. SKVQ（arXiv preprint 2024）, https://arxiv.org/abs/2405.06219
60. GEAR, NeurIPS 2024 ENLSP Workshop, https://arxiv.org/abs/2403.05527
61. RotateKV, IJCAI 2025, https://www.ijcai.org/proceedings/2025/0690
62. PolarQuant, NeurIPS 2025, https://proceedings.neurips.cc/paper_files/paper/2025/hash/48aa1c882f99f5cdd3c76f7c0ede44a7-Abstract-Conference.html
63. QuaRot, NeurIPS 2024, https://arxiv.org/abs/2404.00456
64. SpinQuant, ICLR 2025, https://arxiv.org/abs/2405.16406
65. KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization, ICML 2025, https://arxiv.org/abs/2502.04420
66. Atom: Low-Bit Quantization for Efficient and Accurate LLM Serving, MLSys 2024, https://arxiv.org/abs/2310.19102
67. QServe: W4A8KV4 Quantization and System Co-design, MLSys 2025, https://arxiv.org/abs/2405.04532
68. SageAttention2, ICML 2025, https://arxiv.org/abs/2411.10958
69. Ladder, OSDI 2024, https://www.usenix.org/conference/osdi24/presentation/wang-lei
70. QUEST: Query-Aware Sparsity, ICML 2024, https://arxiv.org/abs/2406.10774
71. MInference 1.0, NeurIPS 2024, https://arxiv.org/abs/2407.02490
72. PyramidKV（arXiv preprint 2024）, https://arxiv.org/abs/2406.02069
73. DuoAttention, ICLR 2025, https://arxiv.org/abs/2410.10819
74. Ada-KV, NeurIPS 2025, https://arxiv.org/abs/2407.11550
75. KVzip, NeurIPS 2025, https://arxiv.org/abs/2505.23416
76. TOVA（Transformers are Multi-State RNNs）, EMNLP 2024, https://aclanthology.org/2024.emnlp-main.1043/
77. H2O: Heavy-Hitter Oracle, NeurIPS 2023, https://arxiv.org/abs/2306.14048
78. Efficient Streaming Language Models with Attention Sinks（StreamingLLM）, ICLR 2024, https://arxiv.org/abs/2309.17453
79. SnapKV（arXiv preprint 2024）, https://arxiv.org/abs/2404.14469
80. Don't Waste Bits! Adaptive KV-Cache Quantization for Lightweight On-Device LLMs, CVPRW 2026, https://arxiv.org/abs/2604.04722
81. The State of FP8 KV-Cache and Attention Quantization in vLLM（官方博客 2026-04-22）, https://vllm.ai/blog/2026-04-22-fp8-kvcache
82. A First Comprehensive Study of TurboQuant（官方博客 2026-05-11）, https://vllm.ai/blog/2026-05-11-turboquant
83. TensorRT-LLM 量化文档（FP8/NVFP4 KV 支持矩阵）, https://nvidia.github.io/TensorRT-LLM/latest/features/quantization.html
84. Unlocking Longer Generation with Key-Value Cache Quantization（Hugging Face 博客 2024-05-16）, https://huggingface.co/blog/kv-cache-quantization
85. llama.cpp PR #27390（metal: dequantize quantized KV to F16 before flash attention）, https://github.com/ggml-org/llama.cpp/pull/27390
86. KV Cache Compression, But What Must We Give in Return?, Findings of EMNLP 2024, https://aclanthology.org/2024.findings-emnlp.266/

### 8.6 前缀复用、调度与路由
87. PagedAttention/vLLM, SOSP 2023, https://arxiv.org/abs/2309.06180
88. SGLang: Efficient Execution of Structured Language Model Programs（RadixAttention）, NeurIPS 2024, https://arxiv.org/abs/2312.07104
89. Sarathi-Serve, OSDI 2024, https://arxiv.org/abs/2403.02310
90. Preble: Efficient Distributed Prompt Scheduling, ICLR 2025, https://arxiv.org/abs/2407.00023
91. Llumnix: Dynamic Scheduling for LLM Serving, OSDI 2024, https://arxiv.org/abs/2406.03243
92. Parrot: Efficient Serving of LLM-based Applications, OSDI 2024, https://arxiv.org/abs/2405.19888
93. Prompt Cache, MLSys 2024, https://arxiv.org/abs/2311.04934
94. CacheBlend, EuroSys 2025, https://arxiv.org/abs/2405.16444
95. EPIC: Efficient Position-Independent Caching, ICML 2025, https://arxiv.org/abs/2410.15332
96. FreeKV: Boosting KV Cache Retrieval, ICLR 2026, https://arxiv.org/abs/2505.13109
97. vAttention, ASPLOS 2025, https://arxiv.org/abs/2405.04437
98. DistServe, OSDI 2024, https://arxiv.org/abs/2401.09670
99. Splitwise, ISCA 2024, https://arxiv.org/abs/2311.18677
100. TokenLake: A Unified Segment-level Prefix Cache Pool, arXiv preprint 2025, https://arxiv.org/abs/2508.17219
101. CacheRoute: Planned Prefix-Affinity Routing, arXiv preprint 2026, https://arxiv.org/abs/2608.19677
102. DualMap: Cache Affinity and Load Balancing, ICLR 2026, https://arxiv.org/abs/2602.06502
103. GORGO: Maximizing KV-Cache Reuse While Minimizing Network Latency, arXiv preprint 2026, https://arxiv.org/abs/2602.11688
104. Leyline: KV Cache Directives for Agentic Inference, arXiv preprint 2026, https://arxiv.org/abs/2606.01065
105. CacheScout: Learning Agent Execution for KV-Cache Management in Agentic Serving, arXiv preprint 2026, https://arxiv.org/abs/2608.14624
106. KVTether: Capture the Lifecycle — KV Cache Management in ReAct Agents, arXiv preprint 2026, https://arxiv.org/abs/2609.39819
107. EfficientAgent: What Makes KV Cache Offloading Work for Concurrent Agents?, arXiv preprint 2026, https://arxiv.org/abs/2609.33762
108. Marconi: Prefix Caching for the Era of Hybrid LLMs, MLSys 2025, https://arxiv.org/abs/2411.19379
109. SGLang Unified Radix Cache（官方博客）, https://www.sglang.io/blog/unified-radix-cache
110. vLLM Automatic Prefix Caching（官方文档）, https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/

### 8.7 Agent 负载与 benchmark
111. τ-bench, ICLR 2025, https://arxiv.org/abs/2406.12045
112. τ²-Bench（双控环境）, arXiv preprint 2025, https://arxiv.org/abs/2506.07982
113. SWE-bench, ICLR 2024, https://arxiv.org/abs/2310.06770
114. Introducing SWE-bench Verified（OpenAI）, 2024, https://openai.com/index/introducing-swe-bench-verified/
115. AgentBench, ICLR 2024, https://arxiv.org/abs/2308.03688
116. WebArena, ICLR 2024, https://arxiv.org/abs/2307.13854
117. GAIA, ICLR 2024, https://arxiv.org/abs/2311.12983
118. OSWorld, NeurIPS 2024, https://arxiv.org/abs/2404.07972
119. BFCL, ICML 2025, https://proceedings.mlr.press/v267/patil25a.html
120. Terminal-Bench, ICLR 2026, https://arxiv.org/abs/2601.11868
121. AndroidWorld, ICLR 2025, https://arxiv.org/abs/2405.14573
122. MLE-bench, ICLR 2025, https://arxiv.org/abs/2410.07095
123. BurstGPT, KDD 2025, https://arxiv.org/abs/2401.17644
124. KVCache Cache in the Wild, ATC 2025, https://arxiv.org/abs/2506.02634
125. A Year in LLM Serving: Workload Evolution, Caching and Load-Balancing, arXiv preprint 2026, https://arxiv.org/abs/2608.13573
126. TraceLab: Characterizing Coding Agent Workloads for LLM Serving, arXiv preprint 2026, https://arxiv.org/abs/2606.30560
127. Agentic AI Workload Characteristics, IISWC 2026, https://arxiv.org/abs/2605.26297
128. From LLM Inference to Agentic Workloads（AgentSysBench）, arXiv preprint 2026, https://arxiv.org/abs/2608.15127
129. Agentic Coding in the Wild（GitHub Copilot traces）, arXiv preprint 2026, https://arxiv.org/abs/2608.00101

### 8.8 本文自己的实测与工具（仓库内）
130. `results/llama_cpp_vs_miniinfer_agent.md`（llama.cpp vs MiniInfer 实测对比）
131. `benchmark/bench_llama_cpp_agent.py`（llama.cpp 侧 harness）、`benchmark/bench_agent_multiturn.py`（MiniInfer 侧）
132. `docs/混合模型_KV与递归状态共存的缓存设计.md`（hybrid 状态快照与 min(页, 状态) 规则）
133. `docs/混合模型_prefix_cache_对比_SGLang_vLLM_MiniInfer.md`（SGLang/vLLM/本文的 hybrid prefix cache 对比）
134. `kernels/csrc/README.md`（int8 KV 微基准与收益边界）、`docs/推理引擎性能优化_从接缝到Roofline.md`（性能地图）

### 8.9 学位论文与技术报告（本轮补充；供开题/对标用）

**硕士学位论文（master's level，逐条打开机构仓储核对）**
- Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live（硕士, UC Berkeley EECS, 2026）, https://www2.eecs.berkeley.edu/Pubs/TechRpts/2026/EECS-2026-234.html
- EdgeSync: Local-First Inference for LLMs in Edge-Cloud Environments（Diplomarbeit 硕士, TU Wien, 2026）, https://repositum.tuwien.at/handle/20.500.12708/229088
- Block-Wise KV Caching for Uniform Diffusion Language Models（硕士, UT Austin, 2026）, https://nathan.rs/thesis.pdf
- TraCT: Disaggregated LLM Serving with CXL Shared Memory KV Cache at Rack-Scale（硕士, Virginia Tech, 2026）, https://hdl.handle.net/10919/143438
- Adap-KV: Adaptive KV Cache Management for Efficient Transformer-based LLM Inference（硕士, Chalmers, 2025）, https://hdl.handle.net/20.500.12380/310903
- Reducing Transformer Key-Value Cache Size with Cross-Layer Attention（硕士 SM, MIT, 2025）, https://hdl.handle.net/1721.1/158929
- FeFET Associative Memory for KV-Cache Page Selection in Long-Context LLM Serving（硕士, TU Delft, 2026）, https://resolver.tudelft.nl/uuid:c32346b6-2299-4ea2-8f8a-0911506afb2a
- EMPT-KV: A KV Cache Compression Architecture（硕士, TU Delft, 2026）, https://resolver.tudelft.nl/uuid:ff2856bb-989d-44fc-96e8-da667e27f354
- VectorQ: Advanced Semantic Prompt Caching With Dynamic Thresholds and Performance-Based Clustering（硕士, TU Munich, 2024）, https://talks.db.in.tum.de/uploads/fe/d9d7195b2c48e8adab7a46f69b1e80/thesis.pdf
- Performance Bottleneck Evaluation of llama.cpp on Jetson and H100（硕士, Chalmers, 2026）, https://hdl.handle.net/20.500.12380/311918
- Analysis of Memory Access Patterns for Large Language Model Inference（硕士, Virginia Tech, 2025）, https://hdl.handle.net/10919/135946
- Post Training Low Rank Approximation for KV Cache Compression in LLMs（硕士, Politecnico di Torino, 2026）, https://webthesis.biblio.polito.it/39961/
- Adaptive Layer Placement for Pipeline-Parallel LLM Inference at the Edge（硕士, Politecnico di Torino, 2026）, https://webthesis.biblio.polito.it/39911/
- A Model-Distributed Inference Approach for Large Language Models at the Edge（硕士, Politecnico di Torino, 2024）, https://webthesis.biblio.polito.it/31718/
- Inference optimization of Large Language Models on RISC-V HPC platforms（硕士, Politecnico di Torino, 2024）, https://webthesis.biblio.polito.it/33331/
- Compiler-Assisted Speculative Decoding for Accelerated LLM Inference on Heterogeneous Edge Devices（硕士, TU Dresden, 2025）, https://cfaed.tu-dresden.de/files/Images/people/chair-cc/theses/2510_Ruiz_y_Mesa_MA.pdf
- LOCALITY AWARE DYNAMIC MIGRATION OF LAYERS OF LLM BETWEEN GPU AND CPU IN MOBILE AND EDGE DEVICES（硕士, Penn State, 2024）, https://etda.libraries.psu.edu/catalog/35042ajm8190
- AsyncMLock: 内存干扰缓解（硕士, Università di Modena e Reggio Emilia, 2022）, https://morethesis.unimore.it/theses/available/etd-10032022-230514/
- Pushing LLMs to the Edge: Structured Compression and Embedding Quantization（硕士, ETH Zürich, 2024）, https://doi.org/10.3929/ethz-b-000714626
- Durable, Distributed LLM Inference on COTS Devices（硕士, East Tennessee State Univ., 2026）, https://dc.etsu.edu/etd/4666
- Batch hierarchical inference for edge computing（硕士, Aalto/KTH ExPECA, 2025）, https://urn.fi/URN:NBN:fi:aalto-202512159178
- Design and Evaluation of a vLLM-Based Local Model Serving Architecture for RAG on OpenShift（硕士, Univ. of Helsinki, 2026）, https://helda.helsinki.fi/server/api/core/bitstreams/697d2f7b-52f9-4b3b-8604-2b3322b565f0/content
- Quantization Methods for Matrix Multiplication and Efficient Transformers（硕士 MEng, MIT, 2025）, https://hdl.handle.net/1721.1/164834
- The impact of quantization on the inference performance and quality of LLMs（硕士, Aalto, 2025）, https://urn.fi/URN:NBN:fi:aalto-202601221863
- Optimizing Small Language Models: Compressing Distilled LLaMA Architectures（硕士, Univ. of Bologna, 2025）, https://amslaurea.unibo.it/id/eprint/35793/
- Adaptive Compression of Deep Learning Models for Edge Inference（硕士, TU Delft, 2025）, https://resolver.tudelft.nl/uuid:f3d8728b-b8fb-4d83-a429-81bdd4e4f870
- Empowering Mobile-Only App Generation（硕士 MEng, MIT, 2025）, https://hdl.handle.net/1721.1/163028
- Cognify: An On-Device, AI-powered Learning Assistant（硕士 MEng, MIT, 2025）, https://hdl.handle.net/1721.1/164671

**博士论文（PhD，仅作背景）**
- Memory-Efficient LLM Inference Algorithms（PhD, UC Berkeley EECS, 2026）, https://www2.eecs.berkeley.edu/Pubs/TechRpts/2026/EECS-2026-175.html
- vLLM: An Efficient Inference Engine for Large Language Models（PhD, UC Berkeley, 2025）, https://escholarship.org/uc/item/9mg145cz
- From Serving to Training: Efficient Systems for LLM Agents at Scale（PhD, UC Berkeley EECS, 2025）, https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-203.html
- On Quality-of-Service and Memory Efficiency in Heterogeneous MPSoCs（PhD, UC San Diego, 2019）

**技术报告/其他（与学位论文同批核对）**
- Understanding Bottlenecks for Efficiently Serving LLM Inference With KV Offloading（技术报告, 2025）, https://arxiv.org/pdf/2601.19910 —— 给出临界比 κ_crit=(F_pf/B_kv)·(BW/C_eff)（§5.2 引用）
- Deferred Continuous Batching in Resource-Efficient LLM Serving（EuroMLSys'24, ETH Zürich）
- Preble: Efficient Distributed Prompt Scheduling（技术报告, UC San Diego, 2024）, https://escholarship.org/uc/item/1bm0k1w0

> 未取到全文（仅见索引，不引用）：Athens Univ. 的 Prompt Caching 论文（反爬）、Univ. of Sydney 的 Hybrid Online/Offline
> Serving（403）、JKU Linz 的 Benchmarking LLM Serving Systems（连接被关闭）。
