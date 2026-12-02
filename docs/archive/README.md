# docs/archive —— 历史记录（不再对应当前源码）

本目录保存**曾经描述生产路径、但在 Rust 控制面成为唯一生产实现后已经失效**的文档。
保留它们是为了历史证据与踩坑记录，**不代表当前架构**。

归档判据（2026-10-13 清理）：

- 文中把已删除模块当作现行生产路径（`miniinfer/scheduler/scheduler.py`、
  `miniinfer/engine/overlap_executor.py`、`miniinfer/engine/piecewise_cuda_graph.py`、
  `miniinfer/engine/kv_cache.py` 等）；
- 且在当前 docs/、AGENTS.md、README.md、源码与测试中没有任何入链接。

当前权威文档：

| 主题 | 文档 |
| --- | --- |
| 本轮重构进度与剩余门禁 | `../Rust_ChunkedPrefill_Overlap_HiCache_重构进度.md` |
| 目标架构设计评审 | `../Rust_ChunkedPrefill_Overlap_HiCache_设计与审查.md` |
| 默认生产路径迁移与验收 | `../Rust默认生产路径_迁移与性能验收.md` |
| 物理 lease / 维护流 | `../独立维护流_物理Lease与性能验收.md` |
| 性能地图（接缝到 Roofline） | `../推理引擎性能优化_从接缝到Roofline.md` |

归档文件清单：

- `CPU_Schedule_优化分析.md` / `CPU_Schedule_优化总结.md` / `整体框架设计.md` —— Python Scheduler 时代的调度/框架描述。
- `CUDA_Stream_优化实现.md` / `Stream_优化总结.md` / `Overlap_CudaGraph_竞态修复.md` —— OverlapExecutor（已冻结为 `docs/reference/python_overlap_executor.py`）时代的流与竞态记录。
- `Pinned_Memory_优化方案.md` / `Pinned_Memory_优化实现总结.md` —— 固定内存方案（当前实现见 packet arena 与 `metadata_executor.py`）。
- `Piecewise_CudaGraph_Prefill设计.md` —— prefill graph 设计稿，对应模块已在重构中删除。
- `store_kv_cache_TVM_FFI_CUDA.md`、`RoPE 优化分析.md`、`Qwen2调优.md`、`rmsnorm 分析.md`、`性能优化_FA2对比_与长序列attention瓶颈.md` —— 内核/模型微基准历史记录。
- `Logger_Loader_MoE_与采样器乱码修复.md` / `README_本轮改动.md` —— 更早 commit（c684ced、8c064dc）的改动日志与索引。
- `img/scheduler_*.{png,svg}`、`img/perf_comparison.png` —— 仅被上述归档文档使用或已无引用。
