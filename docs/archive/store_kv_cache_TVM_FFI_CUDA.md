# store_kv_cache：TVM-FFI CUDA 重构与性能

## 测试形状

[Qwen3-0.6B 官方配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json)
使用 8 个 KV heads、head dimension 128、bfloat16。每个 token 的 K/V 输入共 4 KiB，读入并
写入 cache 的有效流量为 8 KiB。

MiniInfer 默认 `max_num_seqs=256`、`chunked_prefill_size=4096`，因此测试覆盖：

- decode：1～256 tokens；
- prefill / extend：512～4096 tokens。

## 实现

CUDA fast path 为每个 token 分配一个 CTA，K 和 V 在同一个 kernel 中写入。连续且 16-byte
对齐的行使用 `uint4` 搬运，K/V load 交错发射；线程数按行宽在 32/64/128/256 中选择。
输入支持 QKV projection split 产生的行间带 padding view，无需额外 `.contiguous()`；非
16-byte 对齐的形状走通用 byte-copy fallback。indices 支持 int32 和 int64。

FFI 入口使用 `tvm::ffi::TensorView`，检查 device、dtype、shape 和行内连续性，并通过
`TVMFFIEnvGetStream` 在 PyTorch 当前 stream 上 launch。输出预先分配，因此支持 CUDA Graph。

## RTX 4060 Laptop GPU 实测

环境：PyTorch 2.10.0+cu128、Triton 3.6.0、TVM-FFI 0.1.13.post3、CUDA driver/toolkit
13.0。K 使用 RoPE 后的紧凑布局，V 使用 QKV projection split 后的真实行间 padding 布局；
cache capacity 为 8192，indices 为 int32。使用 `triton.testing.do_bench`，warmup 200 ms、
测量 1000 ms、每轮清空 L2 cache，表中为 median。

| Tokens | CUDA (μs) | Triton (μs) | CUDA speedup | CUDA GB/s |
|---:|---:|---:|---:|---:|
| 1 | 6.14 | 5.12 | 0.83× | 1.3 |
| 2 | 6.14 | 5.12 | 0.83× | 2.7 |
| 4 | 7.17 | 5.12 | 0.71× | 4.6 |
| 8 | 7.17 | 6.14 | 0.86× | 9.1 |
| 16 | 7.17 | 7.17 | 1.00× | 18.3 |
| 32 | 8.19 | 7.17 | 0.88× | 32.0 |
| 64 | 11.26 | 10.24 | 0.91× | 46.5 |
| 128 | 10.24 | 9.22 | 0.90× | 102.4 |
| 256 | 20.48 | 19.46 | 0.95× | 102.4 |
| 512 | 33.79 | 32.77 | 0.97× | 124.1 |
| 1024 | 58.37 | 57.34 | 0.98× | 143.7 |
| 2048 | 101.38 | 100.35 | 0.99× | 165.5 |
| 4096 | 183.30 | 183.30 | 1.00× | 183.1 |

结论：极小 batch 下 Triton 快约 1～2 μs；从常见 decode batch 到 2K prefill，差距逐渐
收敛；4K prefill 时二者持平，CUDA 达到约 183 GB/s。这个算子是纯内存搬运，Triton 已能生成接近手写 CUDA
的访存代码；本次 CUDA 重构的主要收益是统一 TVM-FFI ABI、合并 K/V 写入、移除 PyTorch
extension ABI 依赖，并提供稳定的 stream / CUDA Graph 行为。

复现：

```bash
./kernels/csrc/build.sh
python benchmark/bench_store_kv_cache.py
```

## Profiler 与带宽上限

RTX 4060 Laptop GPU 的显存频率上限为 8001 MHz；按 128-bit GDDR6 总线计算，标称双向
有效带宽为 256 GB/s。这里按每个字节一次读、一次写计算 logical bandwidth。为了避免重复
访问同一批 tensor 命中 L2 而产生超过显存带宽的假象，Profiler 每次 kernel 前用 256 MiB
buffer 清空 cache。

PyTorch Profiler/CUPTI 的冷缓存 kernel 时间如下：

| Workload | Kernel (μs) | Logical GB/s | 标称带宽占比 |
|---|---:|---:|---:|
| CUDA，4096 tokens，随机 cache 行 | 183.45 | 182.9 | 71.4% |
| CUDA，4096 tokens，连续 cache 行 | 170.06 | 197.3 | 77.1% |
| Triton，4096 tokens，随机 cache 行 | 185.51 | 180.9 | 70.7% |
| CUDA，256 tokens，随机 cache 行 | 17.34 | 120.9 | 47.2% |

同一套冷缓存方法测得 16 MiB 连续 device-to-device copy 的实机 roofline 为 215.6 GB/s
（标称值的 84.2%）。因此 4096-token CUDA kernel 在随机行写入时达到实测 roofline 的
84.8%，连续行写入时达到 91.5%；随机 workload 下与 Triton 的差距约 1.4%。随机 scatter
无法完全合并目标写事务，而 256-token workload 也不足以完全隐藏显存延迟，所以二者均不应
以 256 GB/s 作为实际可达到的目标。

Profiler 驱动的调优保留了每 token 一个 128-thread CTA，并在 Qwen3 等 K/V 等宽 fast path
使用 streaming cache policy（`__ldcg` / `__stcg`）。反汇编确认核心路径使用两条
128-bit global load 和两条 128-bit global store，使用 30 registers/thread，没有 local-memory
spill 或 shared-memory 开销。64/256 threads、每 CTA 两个 token、K/V 分离 grid 均在相同
冷缓存测试中无收益或回退，因此没有保留。

复现 Profiler 数据：

```bash
python benchmark/profile_store_kv_cache.py --tokens 4096 --implementation cuda
python benchmark/profile_store_kv_cache.py --tokens 4096 --implementation cuda \
  --index-pattern contiguous
python benchmark/profile_store_kv_cache.py --tokens 4096 --implementation triton
```

Nsight Compute 2026.1 在当前机器上因 `ERR_NVGPUCTRPERM` 无法读取硬件 performance counters；
因此报告使用 CUPTI kernel timing、SASS/resource 检查及独立 D2D roofline，而没有虚构 DRAM
sector、occupancy 或 stall 指标。
