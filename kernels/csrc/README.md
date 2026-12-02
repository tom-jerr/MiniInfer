# MiniInfer TVM-FFI CUDA kernels

这里的 CUDA 算子通过 [Apache TVM-FFI](https://tvm.apache.org/ffi/) 导出，不再依赖
`torch/extension.h`、pybind11 或特定 Python ABI。PyTorch tensor 在 FFI 边界通过 DLPack
零拷贝转换，CUDA kernel 从宿主环境取得当前 stream，因此兼容 MiniInfer 的多 stream 和
CUDA Graph 路径。

## 构建

```bash
./kernels/csrc/build.sh
```

产物为 `kernels/lib/libminiinfer_kernels.so`。也可以直接运行：

```bash
python kernels/build.py
```

## 调用

```python
from kernels import store_kv_cache

store_kv_cache(key_cache, value_cache, indices, key, value)
```

`MHAKVCacheStorage.set_kv_buffer()` 已直接绑定此函数。旧的
`kernels.triton.store.store_kv_cache` 导入路径保留为兼容别名，但同样调用 CUDA 实现。

## 添加算子

1. 在 `ops/` 中实现接收 `tvm::ffi::TensorView` 的 C++/CUDA 函数。
2. 用 `TVM_FFI_DLL_EXPORT_TYPED_FUNC` 导出符号。
3. 将源文件加入 `kernels/build.py`。
4. 在 `kernels/ops.py` 添加薄封装；输出 tensor 应由 Python 侧预分配。

CUDA 算子必须在入口校验 device、dtype、shape 和 layout，并通过
`TVMFFIEnvGetStream` 使用调用方的当前 stream。

## 算子

| op | 文件 | 说明 |
| --- | --- | --- |
| `store_kv_cache` | `ops/store_kv_cache.cu` | 把 K/V 行写进 paged KV cache：CuTe 行宽实例 → uint4 向量化 → 字节三级回退 |
| `store_kv_cache_int8` | `ops/kv_int8.cu` | 词元/头级 absmax 量化后写入 int8 paged KV cache，并写出 fp32 scale |
| `attention_kv_int8` / `attention_kv_f16` | `ops/kv_int8.cu` | paged decode attention：cp.async 流水 + 在线 softmax；int8 版带反量化，f16 版是同结构对照 |
| `attention_kv_int8_extend` | `ops/kv_int8.cu` | paged causal **extend** attention（每请求多行 query、GQA、int8 KV 反量化）：一个 tile 的 (row, head) 对共享一次 K/V 扫描 |
| `rope` | `ops/rope.cu` | q/k 就地旋转位置编码（NeoX / GPT-J，支持部分旋转），按 shape 分派模板实例 |
| `gemm` | `ops/gemm.cu` | 线性层 `x[M,K] @ w[N,K]^T`：小 M 走流式 GEMV，大 M 走 CUTLASS 3.x collective（残块安全） |
| `vector_add` | `ops/vector_add.cu` | 冒烟示例 |
| `gemm_int8` | `ops/gemm_int8.cu` | W8A16 线性层：权重 int8 + 每输出通道 scale，激活 fp16/bf16，fp32 累加后乘 scale |
| `gemm_w8a8` | `ops/gemm_w8a8.cu` | W8A8 线性层：激活 per-token int8、权重 per-output-channel int8，int32 精确累加，epilogue 乘 `x_scale[m]*w_scale[n]` |
| `gemm_dequant` | `ops/gemm_dequant.cu` | W8A16 tiled：激活 fp16/bf16、权重 int8，核内把权重 tile 反量化成激活 dtype（scale 折进转换）再走 fp16/bf16 mma |

### `gemm` 的分派

`w` 是 nn.Linear 权重 `[N,K]`（归约轴连续）。两个分支按 M 分：

| 条件 | 走哪条 |
| --- | --- |
| `M <= gemv_max_rows`（调用方给，Python 默认 32，`MINIINFER_GEMM_GEMV_MAX_ROWS` 可调） | `GemvKernel<Element,kRows,kCols>`：每线程占 1..4 列、一次 16B 读权重、对所有 M 行做外积累加，激活值按 K 块暂存在 shared memory |
| 其余 | CUTLASS 3.x collective（`MainloopSm80CpAsync<3>`，TileShape 128x128x32，`SM80_16x8x16`） |

两者都要求 `K % 8 == 0 && N % 8 == 0` 且三个张量 16B 对齐；张量核分支带坐标谓词，
M/N/K 的残块不需要 padding，也不需要 workspace。dtype 为 fp16 / bf16（累加 fp32）。

**实测（0.6B 模型形状，RTX 4060 Laptop）**：大 M（M≥1024）约 cuBLAS 的 0.83–0.92x；
decode 尺寸（M≤32）cuBLAS 明显更快，所以 `linear()` 在 `auto` 下默认小 M 仍走 cuBLAS，
`MINIINFER_GEMM_BACKEND=cuda` 可强制全部走自家内核。数字见
[`docs/推理引擎性能优化_从接缝到Roofline.md`](../../docs/推理引擎性能优化_从接缝到Roofline.md)。

### `gemm_int8`（W8A16）的分派与边界

`y = x[M,K] @ (w_int8[N,K] * scale[N])^T`。权重按 16B（16 个 int8）向量读，激活按 16B
（8 个 fp16/bf16）暂存在 shared memory；归约在 fp32，**scale 只在累加器上乘一次**，因此不需要
int8 张量核，数值等价于「先反量化再 matmul」。

| 条件 | 走哪条 |
| --- | --- |
| `M ≤ gemv_max_rows`（Python 侧 `MINIINFER_GEMM_INT8_MAX_ROWS`，默认 64） | `GemvInt8Kernel<Element,kRows,kCols>`，行按 `kRows` 分块由 `gridDim.y` 覆盖（任意 M 可用同一批实例） |
| 其余 | 不走这个 op：`linear()` 保留 fp16 权重（int8 GEMV 在大 M 上是 0.06–0.08×，见下） |

要求 `K % 16 == 0`、`N % 8 == 0`、三张量 16B 对齐；`scales` 必须与激活同 dtype。

**实测（0.6B 形状，RTX 4060 Laptop，fp16）**：

| M | 形状 | int8 | fp16（自家 GEMV） | cuBLAS | 结论 |
| --- | --- | --- | --- | --- | --- |
| 1 | qkv 4096×1024 | 47.5 µs | 62.7 | 27.9 | 比自家 fp16 快 **1.32×** |
| 1 | lm_head 151936×1024 | **1610** | 5805 | 1663 | 比自家 fp16 快 **3.60×**，且略胜 cuBLAS |
| 16 | lm_head 151936×1024 | 3762 | 2663 | 1573 | 慢 ~0.7× |
| 512 | qkv 4096×1024 | 3305 | 217 | 174 | **不可用**（0.07×）→ 由行数上限挡掉 |

**价值定位**：显存容量（4B 模型 fp16 权重 8.7 GB 放不下 8 GB 卡，int8 4.4 GB 可以）与
batch=1 的带宽；不是通用提速手段。

### `gemm_w8a8`（W8A8）的分派与边界

`y = (x_int8[M,K] * x_scale[M,1]) @ (w_int8[N,K] * w_scale[1,N])^T`。激活 per-token、
权重 per-output-channel 量化（`ops.quantize_activation_int8` /
`ops.quantize_weight_int8`），输出与两个 scale 都是 fp16/bf16，要求 `K % 16 == 0` 且
`x/w/out` 16B 对齐。两条路都做 **int32 精确累加**（K=1024 时 |acc| ≤ 1024·127² ≈ 1.7e7，
离 int32 上限还差两个数量级），scale 只在累加器上乘一次。

| 条件 | 走哪条 |
| --- | --- |
| `M ≤ gemv_max_rows`（Python 侧 `MINIINFER_GEMM_W8A8_GEMV_MAX_ROWS`，默认 **0**） | `GemvW8A8Kernel<Element,kRows,kCols>`：每线程占 1..4 列，权重 16B（16 个 int8）向量读、激活按 K 块暂存 shared memory，`__dp4a` 一条指令 4 个 int8 MAC |
| 其余（默认全部） | `W8A8Kernel`：cp.async(ZFILL) 三级流水 + LDSM + `SM80_16x8x32_S32S8S8S32_TN`（m16n8k32）张量核，TileShape 128×128×64；M/N/K 残块由拷贝谓词与 epilogue 坐标谓词覆盖，N 不需要是 8 的倍数 |

**数值**：与「反量化成 fp32 再 matmul」相比只剩输出 dtype 的一次舍入 —— 实测相对误差
fp16 ≈ 3e-4、bf16 ≈ 2.5e-3；GEMV 与 mma 两条路逐位相同（单测里有断言）。

**实测（RTX 4060 Laptop 8 GB，fp16，取多轮中位数，单位 ms；另一进程同时在用 GPU，
量化精度 ~30µs、跨时段有 ±30% 漂移，只有同一时段的对比严格可比）**：

| M | 形状（N×K） | W8A8 mma | W8A8 GEMV | cuBLASLt int8（`torch._int_mm`，只算 GEMM） | cuBLAS fp16（fp16 权重） |
| --- | --- | --- | --- | --- | --- |
| 1 | 4096×1024 | 0.059 | 0.081 | –（M≤16 不支持） | 0.085 |
| 128 | 4096×1024 | 0.062 | 0.176 | 0.048 | 0.080 |
| 512 | 4096×1024 | 0.144 | 0.485 | 0.096 | 0.204 |
| 2048 | 4096×1024 | 0.49 | 1.75 | 0.230 | 0.757 |
| 1 | 248320×1024 | 1.26 | 1.89 | – | 2.18 |
| 128 | 248320×1024 | 1.89 | 7.28 | 1.74 | 2.71 |
| 1024 | 248320×1024 | 11.7 | 70.3 | 6.35 | 23.2 |

**结论**：相对 fp16 cuBLAS 快 **1.4–2.0×**（tensor core 吞吐翻倍 + 权重字节减半），距离
cuBLASLt 的 int8 路径还差 1.1–1.8×（它不做 epilogue scale，且是手工调优的库）。`__dp4a`
GEMV 在这些形状上**从 M=1 起就慢于张量核路**（1.4–3.4×），所以默认阈值设成 0：它保留为
可选路径（`MINIINFER_GEMM_W8A8_GEMV_MAX_ROWS`）与单测覆盖，窄 N + 极小 M 的退化形状可以
手动切回去。

### `gemm_dequant`（W8A16 tiled，lm_head / qkv）的分派与边界

`y = x[M,K](fp16/bf16) @ (w_int8[N,K] * scale[N])^T`。这是 `gemm_int8` 的 tensor-core
对应物：`gemm_int8` 是带宽型 GEMV，只在小 M 划算，大 M 上（README 上一节的 0.06–0.08×）
不可用。tiled 版把权重 tile 以 int8 经 cp.async 落进 shared memory，**在核内转成激活
dtype 并把 scale 折进这次转换**，再喂给 m16n8k16 的 fp16/bf16 张量核；epilogue 不需要
任何反量化记账。

| 条件 | 走哪条 |
| --- | --- |
| `M ≤ gemv_max_rows`（Python 侧 `MINIINFER_GEMM_DEQUANT_GEMV_MAX_ROWS`，默认 **4**） | 复用已有 `gemm_int8`（W8A16 GEMV）：实测 M≤2 时快 1.5× |
| 其余 | `DequantGemmKernel`：cp.async(ZFILL) + LDSM，TileShape 128×128×16、3 级流水；权重 int8 tile 经寄存器按 16B 向量转成激活 dtype 后写进 smem 再做 mma |

要求 `K % 16 == 0`、`x/w/out` 16B 对齐。转换的成本是每 CTA 每权重元素一次
（128×16 个元素 / 128 线程 = 16 个/线程/级），摊到 `kBlkM=128` 行上；单阶段指令数少、又是
每个 CTA 各自做，因此靠 **2 CTA/SM 的占用来重叠**（`kBlkK=16` + 3 级流水把 smem 压到
49 KB）；再叠加上把转换改成寄存器里的 16B 向量读写（LDS.128 + 2×STS.128），M=128/1024 的
lm_head 形状从初版（kBlkK=32 + 标量转换）的 0.26/1.87 ms 降到 0.13/1.36 ms。

**实测（同一张卡，fp16，中位数，单位 ms，噪声说明同上一节）**：tiled = `gemm_dequant(gemv_max_rows=0)`，gemv = 既有
W8A16 `gemm_int8`，own fp16 = 现有 `ops.gemm`（CUTLASS collective，fp16 权重）。

| M | 形状（N×K） | tiled | W8A16 GEMV | own fp16 | cuBLAS fp16 |
| --- | --- | --- | --- | --- | --- |
| 1 | 248320×1024 | 2.88 | **1.94** | 2.46（GEMV 路） | 2.18 |
| 8 | 248320×1024 | **2.62** | 2.89 | – | 2.18 |
| 32 | 248320×1024 | **2.70** | 13.2 | – | 2.19 |
| 64 | 248320×1024 | **2.85** | 22.3 | – | 2.20 |
| 128 | 248320×1024 | **3.06** | 43.9 | 3.04 | 2.71 |
| 1024 | 248320×1024 | **26.3** | 368 | 25.8 | 23.2 |
| 128 | 4096×1024 | 0.107 | 0.996 | 0.115 | 0.080 |
| 512 | 4096×1024 | 0.287 | 2.57 | 0.242 | 0.204 |
| 2048 | 4096×1024 | 1.08 | 13.7 | 0.92 | 0.757 |

**结论**：tiled 路把「int8 权重在大 M 不可用」变成**与自家 fp16 CUTLASS 路持平**
（×0.84–1.07），相对既有 W8A16 GEMV 在 M=32/64 的 lm_head 形状上快 **4.9×/7.8×**；代价是
比 cuBLAS fp16 慢 1.1–1.3×。也就是说 int8 权重的收益是**显存容量与带宽**（权重字节减半），
prefill 吞吐不吃亏，但不是相对 fp16 的提速手段。数值上与「权重按 scale 反量化成激活 dtype
再 fp16 mma」的参考一致：fp16 相对误差 ~3e-4、bf16 ~2.5e-3（输出 dtype 舍入量级）。

### `rope` 的分派表

| 维度 | 实例 |
| --- | --- |
| dtype | fp16 / bf16 |
| head_dim | 64 / 128 / 256 |
| 配对风格 | NeoX（半拆分）/ GPT-J（交错） |
| rotary_dim | `== head_dim` 走向量化 kernel，更小走通用 kernel |
| positions | int32 / int64 |

GQA 感知：grid 覆盖 `max(q_heads, kv_heads)`，同一个 (token, head) 项同时处理 K 行。缓存布局
与 `RotaryEmbedding` 一致：`cos_sin_cache [max_position, head_dim]`，前半是 cos、后半是 sin。
表外的 head_dim 会静默退回 torch 实现（`RotaryEmbedding` 的 `_cuda_rope()` 只在这些实例存在时选中它）。

### `store_kv_cache` 的分派表

| 条件 | 内核 |
| --- | --- |
| 16-bit dtype、K/V 行等宽、行宽 ∈ {256, 512, 1024, 2048, 4096, 8192} 元素、行首 16B 对齐 | `StoreKVCacheCuteKernel<T, kRowElems>`：每线程一条连续的 16B 起跳段，用 `cute::copy` 自动选最宽访存 |
| 16B 对齐但行宽不在表内 | 原有 uint4 向量化内核 |
| 其它（非对齐/任意 dtype） | 字节内核 |

paged 布局不需要额外的页参数：页大小只影响调用方怎么算 `indices`。**目标 cache 的槽位步长取自张量
`stride(0)`**：页主序（`as_strided` 视图）下 CuTe 快路径不适用（要求目标 packed），自动走
uint4/字节回退；层主序的紧凑张量仍走快路径。`key`/`value` 只要求**行内连续**（行间可带 stride，
例如模型融合 qkv 的切分视图），内核消费它们的 `stride(0)`。

## CuTe 依赖与构建

```bash
./kernels/csrc/build.sh          # == python kernels/build.py
```

`kernels/build.py` 按以下顺序解析 CUTLASS（只用到 `cute/` 头文件，3.x/4.x 均可）：

1. `$MINIINFER_CUTLASS_DIR`（指向包含 `include/cutlass` 的目录）；
2. 仓库内 `third_party/cutlass`；
3. `~/cuda_learn/third_party/cutlass`（本地学习仓库的检出，便于直接复用）。

架构用 `torch.cuda.get_device_capability()` 探测（当前机器 sm_89），显式传
`-gencode=arch=compute_XY,code=sm_XY`；同时写死 `-std=c++17 --expt-relaxed-constexpr`。

## 调用

```python
from kernels import rope, store_kv_cache

store_kv_cache(key_cache, value_cache, indices, key, value)
rope(q, k, cos_sin_cache, positions, rotary_dim=128, is_neox_style=True)  # 就地旋转 q/k
```

`MHAKVCacheStorage.set_kv_buffer()` 已直接绑定 `store_kv_cache`。旧的
`kernels.triton.store.store_kv_cache` 导入路径保留为兼容别名，但同样调用 CUDA 实现。

`RotaryEmbedding` 在有编译产物时默认走 CuTe `rope`；`MINIINFER_DISABLE_CUDA_ROPE=1`
强制回退到 triton/torch 路径，用来做 A/B 与回滚。

CUDA 算子必须在入口校验 device、dtype、shape 和 layout，并通过
`TVMFFIEnvGetStream` 使用调用方的当前 stream。

## 与 cuda_learn 的关系

`rope` 的语义来自 cuda_learn 的 `src/rope.cu::rope_neox`（FP16、GQA 感知、cos/sin 查表、
支持部分旋转），这里重新包装成 `TensorView` + `TVM_FFI_DLL_EXPORT_TYPED_FUNC` 并补上按
(dtype, head_dim, 风格, 索引类型) 的模板实例分派；cuda_learn 自己的 `rope_norm_store_kv`
（RoPE+QK-Norm+paged 写融合）只实例化了两个 head 配置且限 sm90+，本机不可构建，仅作为
下一步「把 rope 与 store 合并成一次 paged 写」的设计参考。`store_kv_cache` 的 CuTe 行宽
快路径是本次新增，语义参考 cuda_learn `examples/kv_cache/simple.cu`（教学版、无绑定）。

## Qwen3-0.6B KV benchmark

模型的 KV 行形状为 `[8, 128]`，默认以 bfloat16 测试 decode batch 和 prefill token 数：

```bash
python benchmark/bench_store_kv_cache.py
python benchmark/profile_store_kv_cache.py --tokens 4096 --implementation cuda
```

带宽 roofline、CUPTI 结果及调优取舍见
[`docs/store_kv_cache_TVM_FFI_CUDA.md`](../../docs/store_kv_cache_TVM_FFI_CUDA.md)。

## int8 KV cache（`store_kv_cache_int8` / `attention_kv_int8`）

`ops/kv_int8.cu` 把 paged KV cache 存成 int8：布局与 fp16 路径完全一致（`[slots, kv_heads,
head_dim]`，`slot = page * page_size + offset`，page 0 保留），只是每行窄一半，另加一层 fp32
scale。**引擎接线（本轮）**：`MINIINFER_KV_DTYPE=int8` 选中这条路径 —— KV 用独立池（统一池没有 scale
平面，会打印一行说明后回落）、布局退回层主序、attention 走
`miniinfer/layers/attention_backend/int8_backend.py`（extend 调 `attention_kv_int8_extend`，decode
调 `attention_kv_int8`）、CUDA Graph 暂时关闭（实验路径，图化未验证）、容量记账按
`2·L·H·(D + 4)` 字节/token（含 fp32 scale 平面）。实测见
[`docs/KV量化_int方案与堆栈适配评估.md`](../../docs/KV量化_int方案与堆栈适配评估.md) 的「引擎接线实测」。

`attention_kv_int8_extend` 的绝对耗时（RTX 4060 Laptop，fp16，T=prefix=1024、q_len=1024、B=1、
q_heads=8/kv_heads=2/head_dim=128）：**5.42 ms**（`test_attention_kv_int8_extend_reports_absolute_time`
打印；纯 SIMT，每 (pair, KV row) 约 10 条指令花在 5 步 warp 规约与 2 个 exp 上）。这就是代价所在：
extend 段比 flashinfer 慢，int8 KV 赢在 decode 带宽（1.8–2.05×）与 2× 容量。

### 契约

写入（`store_kv_cache_int8(k_cache, k_scales, v_cache, v_scales, indices, key, value)`）：

```
k_cache / v_cache   [slots, kv_heads, head_dim]  int8
k_scales / v_scales [slots, kv_heads]            fp32     # 每个 (slot, kv_head) 一个
amax  = max|x| (head_dim 个元素)
scale = amax / 127      (amax == 0 时 scale = 0)
q     = clamp(round(x * (127 / amax)), -127, 127)
x    ~= q * scale
```

attention（`attention_kv_int8(q, k_cache, v_cache, k_scales, v_scales, page_table, seq_lens,
page_size=16, ...)`）：每请求 1 个 query token，`q` 为 `[requests, q_heads, head_dim]` fp16/bf16，
`page_table` 为 int32 `[requests, max_pages]`（逻辑页 → 物理页，page 0 永远不会被寻址），
`seq_lens` 为 int32 `[requests]`。只读 `ceil(seq_len / page_size)` 个页，末页只读前
`seq_len % page_size` 行（越界行连加载都不会发生，所以未初始化/NaN 的槽位不会污染结果）。
GQA 按 `q_heads % kv_heads` 分组，同一 KV 头下的多个 q 头共用一次 tile 加载。

extend（`attention_kv_int8_extend(q, k_cache, v_cache, k_scales, v_scales, qo_indptr, page_table,
seq_lens, page_size=16, ...)`）：`q` 是 `[total_q, q_heads, head_dim]`，请求 `i` 占行
`[qo_indptr[i], qo_indptr[i + 1])`；行 `j` 的绝对位置是 `prefix_i + j`（`prefix_i = seq_lens[i] -
q_len_i`），只对 `[0, prefix_i + j]` 做因果注意力，`page_table` 仍只提供
`ceil(seq_lens[i] / page_size)` 个有效页（末页按 `seq_lens % page_size` 截断，page 0 从不会被寻址）。
`qo_indptr` 为 int32 `[requests + 1]`、`seq_lens` 为 int32 `[requests]`。

### 实现与分派

| 环节 | 做法 |
| --- | --- |
| 量化 | 一个 warp 负责一行 `(token, head)`；16B（8 个 fp16/bf16）向量读入寄存器 → warp absmax → 单次遍历直接量化写回；行宽不是 8 的倍数时退化成标量两遍 |
| K/V tile | `cp.async` 双缓冲（16 行 × head_dim，int8 时 4 KB/warp），scale 也用 4B 的 `cp.async` 一起流水 |
| 计算 | 每 lane 持有 `head_dim/32` 个元素；`QK^T` 用 fp32 FMA + 5 次 warp shuffle 规约，K 的 scale 提到点积外只乘一次；在线 softmax 全程 fp32，`exp` 用 `__expf` |
| 序列切分 | 小 batch 时一个 (request, kv_head) 只有 8 个 warp，填不满 GPU：按页表宽度和 item 数自动把序列切成最多 64 段，各段写 partial (m, l, acc) 到 fp32 workspace，再由 `CombineAttentionSplitsKernel` 合并；`splits=1` 时直接写输出、无第二次启动 |
| head_dim | 64 / 128 / 256，其余报错 |
| extend tiling | 4 warp/CTA 覆盖 `kQRows` 个连续 q 行 × 一个 head item（`kGroup == group` 时按 KV 头，否则按 q 头）；窗口按「同请求最长 run」推进，一个 run 内 12–24 个 `(row, head)` 对共享一次 K/V tile 扫描；最深的行决定 KV 上界（对角线以上不 load），跨对角线的 tile 逐行 mask |
| q 行步长 | decode/extend 都只要求 `q` **行内连续**：核内按 `q.stride(0)` 取行（融合 qkv 的切分视图可直接传入），写回的 `out` 始终由 Python 包装按紧凑布局分配 |
| `attention_kv_f16` | 同一份模板、cache 为 fp16/bf16、无 scale —— 用于隔离「KV 流宽度」这一个变量 |

### 数值

对拍参考是「先把 int8 反量化成 fp32 再算 attention」（`tests/unittests/test_cuda_kernels.py`
的 int8 KV 段，覆盖多请求/多页/非连续页表/页边界/末页/空请求/`seq_len=0`/GQA 1:1..1:4/
head_dim 64..256/页大小 8..32，并对 `splits ∈ {1,2,3,4,8,16}` 做一致性对拍）：

| 指标 | 结果 |
| --- | --- |
| scale / 量化字节 | 与 torch 参考逐位一致（scale）；int8 相差 ≤ 1 LSB（仅 round-half 规则不同） |
| attention vs 反量化 fp32 参考 | fp16 输出最大绝对误差 9.4e-4，bf16 3.4e-3（阈值 5e-3 / 2e-2） |
| int8 KV vs 原 fp16 KV 的端到端损失 | 相对行幅值 max 1.5e-2 / p99 9e-3 |

### 微基准（RTX 4060 Laptop，8 GB；`python benchmark/bench_kv_int8.py --flashinfer`）

机器上同时有别的 GPU 任务，脚本每次测量都取 3 次最优并用同期的 device copy 带宽做归一
（下表 probe ≈ 170 GB/s；`%probe` > 100% 说明工作集部分命中 L2）。形状为 Qwen3-0.5B/0.6B：
`q_heads=16, kv_heads=8, head_dim=128, page_size=16`。

写入（`kv_heads=8, head_dim=128`，含读 fp16 K+V、写 int8 K+V、写 scale 的字节）：

| tokens | int8 µs | int8 GB/s | fp16 µs | fp16 GB/s | 提速 |
| --- | --- | --- | --- | --- | --- |
| 2048 | 41.3 | 308 | 54.4 | 308 | 1.32× |
| 8192 | 294 | 173 | 361 | 186 | 1.23× |
| 32768 | 1162 | 175 | 1435 | 187 | 1.23× |

decode attention：

| batch | seq | int8 µs | int8 GB/s | %probe | fp16 µs | fp16 GB/s | 提速 | flashinfer µs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 512 | 21.7 | 50 | 26% | 22.9 | 92 | 1.05× | 35.0 |
| 1 | 2048 | 30.5 | 142 | 84% | 44.5 | 189 | 1.46× | 92.7 |
| 1 | 8192 | 84.6 | 205 | 114% | 163.7 | 205 | 1.94× | 94.2 |
| 8 | 512 | 48.1 | 180 | 107% | 60.7 | 277 | 1.26× | 56.8 |
| 8 | 2048 | 184.0 | 188 | 112% | 372.1 | 180 | 2.02× | 363.2 |
| 8 | 8192 | 792 | 175 | 104% | 1502 | 179 | 1.90× | 1451 |
| 32 | 512 | 181.8 | 190 | 114% | 371.8 | 181 | 2.04× | 353.1 |
| 32 | 2048 | 773 | 179 | 107% | 1454 | 185 | 1.88× | 1408 |
| 32 | 8192 | 3180 | 174 | 103% | 5828 | 184 | 1.83× | 5687 |

### 结论：什么时候值得用

* **值得**：KV 流是瓶颈时（`batch ≥ 8` 的任意上下文，或 `batch = 1` 且 `seq ≥ ~2K`），
  实测 1.8–2.05×，且 int8 内核已经跑在 ~100% 的可用带宽上——省下的字节确实换成了时间。
  同时显存容量直接翻倍（该模型 8 个 KV 头 × 128 = 2 KB/token/层 fp16 → 1 KB int8），
  8 GB 卡上能多放一倍的上下文，这通常是比延迟更实际的收益。
* **不值得**：`batch = 1` 且 `seq ≲ 1K`。此时两边都是启动/延迟受限（22–26 µs 里只有 ~6 µs
  是真正搬 KV），int8 相对 fp16 是 0.87–1.05×，切分还会多一次 kernel 启动。
* **对标**：flashinfer 的 fp16 decode 在 `batch = 1, seq = 8192` 上仍比我这个同结构 fp16
  内核快（59–94 µs vs 164 µs，它大概用了更激进的 split / 常驻 CTA）；其他尺寸下两者相当。
  int8 版在同一张表里除那一点外全面领先，最大差距是 `batch = 1, seq = 8192`（84.6 vs 58.8 µs）。

