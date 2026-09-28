# Prefill Breakable CUDA Graph 设计

## 目标

Prefill 的 token 数、请求数与 varlen attention 元数据会变化，无法把整个
forward 当成单个静态 CUDA Graph。MiniInfer 使用 Breakable CUDA Graph（BCG）
将一次 forward 表示为：

```text
captured segment 0 -> eager breakable_fn 0 -> captured segment 1 -> ...
```

动态 attention、MoE router/grouped-GEMM 保持 eager；embedding、norm、线性层和
dense MLP 等稳定区间使用真实的 `torch.cuda.CUDAGraph` capture/replay。

## 核心机制

`miniinfer/engine/breakable_cuda_graph.py` 提供：

- `BreakableCUDAGraph`：按执行顺序保存 graph segment 与 eager break。
- `BreakableCUDAGraphCapture`：负责每段 `capture_begin/capture_end`。
- `eager_on_graph`：遇到 breakable function 时结束当前段，eager 执行一次并保存
  函数、参数以及输出 bridge buffer，然后开启下一段。
- `break_graph`：只分段、不执行额外计算的显式 break。

Replay 时严格交替执行 segment 与保存的 `breakable_fn`。eager replay 的新输出会
原地写回 capture 时的 bridge buffer，使后续 graph segment 始终读取相同地址。
bridge 输出与输入参数均保留强引用，避免 CUDA Graph 只保存地址而 Python 对象已被
释放。

## Fork / Join stream

BCG capture 期间临时跟踪 `torch.cuda.Stream.wait_stream`：

1. `side.wait_stream(capture_stream)` 记为 fork；
2. `capture_stream.wait_stream(side)` 记为 join；
3. graph break 或 capture 结束前，自动 join 仍参与当前 capture 的 side stream；
4. break 后源码中迟到的旧 join 会被忽略，因为该依赖已写入上一 graph segment；
5. eager breakable function 本身位于 capture 外，其 stream 同步保持普通 eager
   语义。

这样可避免 `capture_end()` 因未 join 的参与流失败，也不会把上一段的 side stream
错误接入下一段。

## Prefill runner

`PiecewiseCudaGraphRunner` 仍按 token bucket（默认 1024/2048/4096/8192）管理静态
输入，但每个 bucket 保存的是 BCG：

- `input_ids/positions/out_cache_loc` 补齐到 token bucket；
- `cu_seqlens_q/k` 使用 `[max_nseq + 2]` 固定容量，未使用请求表示为零长度序列；
- `last_token_indices` 使用固定地址 `[max_nseq]` buffer，replay 前更新内容，避免在
  captured forward 内创建 CPU→CUDA tensor；
- 每个 bucket 保存独立 attention metadata，replay 前显式切换，避免后捕获 bucket
  覆盖先前 graph 的 metadata；
- attention backend 的 `forward` 与所有 `FusedMoE.forward` 在 capture 期间临时
  包装为 eager break，capture 完成后恢复原方法；额外动态方法可用
  `register_breakable_fn(owner, method_name)` 注册。

目前只接纳无 prefix-cache 命中的 EXTEND batch。prefix hit、超过 bucket、请求数
超过容量或 bucket capture 失败时，`ModelRunner` 自动回退 eager prefill。

## 启用

BCG prefill 保持 opt-in：

```bash
MINIINFER_PREFILL_CG=1 python ...
```

Decode 继续使用原 `CudaGraphRunner`，不受 BCG eager decorator 影响。

## 验证

`tests/unittests/test_breakable_cuda_graph.py` 覆盖：

- 无 break 的普通 capture/replay；
- 单个与多个 eager `breakable_fn` 的顺序和输出桥接；
- breakable function 与 bridge buffer 的保存；
- side stream 跨 break 的自动 join；
- decorator 在 BCG 之外保持透明。
