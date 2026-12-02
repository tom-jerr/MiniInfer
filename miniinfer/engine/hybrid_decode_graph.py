"""hybrid（Qwen3.5 GatedDeltaNet）decode 的整段 CUDA Graph。

与 ``cuda_graph_runner.CudaGraphRunner``（dense 路径）同构，但捕获的是池化前向
``Qwen35ForCausalLMWithState.forward_decode_graph``：linear-attention 层的运行态状态
从 active 状态池按 ``req_pool_indices`` 张量寻址（见 docs/SGLang对齐… §3.2 G3/G5）。

为什么需要它：实测 8 会话 decode 步时 ~44 ms，其中设备 kernel 只有 ~12 ms（GPU busy 27%），
其余全是主机侧的逐层 Python + ~1146 次 kernel launch。整段图把主机开销压到一次 replay。

静态 buffer 与复位约定（学 SGLang ``cuda_graph_buffer_registry`` 的索引语义）：
  input_ids / positions / out_cache_loc / req_pool_indices 每次 replay 前整块覆盖；
  padding 槽位写 0（token 0 / 槽位 0 / 页 0 哨兵），避免残留索引读写别人的状态或页。
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import torch

from miniinfer.engine.graph_buckets import graph_bucket_sizes
from miniinfer.models.base import BaseModelOutput
from miniinfer.utils import get_logger

logger = get_logger(__name__)


@dataclass
class HybridCapture:
  """一个 batch size 的图与静态 buffer。"""

  graph: torch.cuda.CUDAGraph
  input_ids: torch.Tensor  # [bs] int64
  positions: torch.Tensor  # [bs] int64
  out_cache_loc: torch.Tensor  # [bs] int64
  req_pool_indices: torch.Tensor  # [bs] int64
  block_table: torch.Tensor  # [bs, max_blocks] int32
  cache_seqlens: torch.Tensor  # [bs] int32
  output_logits: torch.Tensor  # [bs, vocab]
  seq_lens_int64: torch.Tensor  # [bs] int64
  graph_batch: Any = None
  attn_metadata: Any = None


class HybridDecodeGraphRunner:
  """按 batch size 捕获/回放 hybrid decode。"""

  def __init__(
    self,
    model_runner: Any,
    max_batch_size: int,
    max_context_len: int,
    page_size: int,
    vocab_size: int,
    dtype: torch.dtype,
    device: str = "cuda",
  ) -> None:
    self.model_runner = model_runner
    self.model = model_runner.model  # Qwen35ForCausalLMWithState
    self.attn_backend = model_runner.attn_backend
    self.kv_cache_mgr = model_runner.kv_cache_mgr
    self.max_batch_size = int(max_batch_size)
    self.page_size = int(page_size)
    self.vocab_size = int(vocab_size)
    self.dtype = dtype
    self.device = device
    self.max_blocks_per_seq = math.ceil(max_context_len / page_size)
    #: padding 槽位指向的哨兵状态槽（由模型分配 active 池时预留）
    self.pad_slot = int(getattr(model_runner.model, "pad_slot", lambda: 0)())
    self.graphs: dict[int, HybridCapture] = {}
    #: 实际回放次数（探针/日志用；图路径是否被用上一眼可见）
    self.replays = 0
    #: 早退原因计数（"图没被用上"必须有可见理由，不能静默回落）
    self.skips: dict[str, int] = defaultdict(int)
    # Same bucket policy as the dense runner (`graph_buckets.graph_bucket_sizes`):
    # a decoded row must not pay for a much larger captured bucket.
    self.capture_batch_sizes = graph_bucket_sizes(self.max_batch_size)

  # ------------------------------------------------------------------ utils
  def is_available(self) -> bool:
    return bool(self.graphs)

  def padded_batch_size(self, batch_size: int) -> int | None:
    """向上取最接近的已捕获桶；没有合适的桶时返回 None（调用方回落 eager）。"""
    for bs in self.capture_batch_sizes:
      if bs >= batch_size and bs in self.graphs:
        return bs
    return None

  def _new_capture(self, batch_size: int) -> HybridCapture:
    dev = self.device
    return HybridCapture(
      graph=torch.cuda.CUDAGraph(),
      input_ids=torch.zeros(batch_size, dtype=torch.int64, device=dev),
      positions=torch.zeros(batch_size, dtype=torch.int64, device=dev),
      out_cache_loc=torch.zeros(batch_size, dtype=torch.int64, device=dev),
      req_pool_indices=torch.zeros(batch_size, dtype=torch.int64, device=dev),
      block_table=torch.zeros(
        batch_size, self.max_blocks_per_seq, dtype=torch.int32, device=dev
      ),
      cache_seqlens=torch.zeros(batch_size, dtype=torch.int32, device=dev),
      output_logits=torch.zeros(batch_size, self.vocab_size, dtype=self.dtype, device=dev),
      seq_lens_int64=torch.zeros(batch_size, dtype=torch.int64, device=dev),
    )

  # ---------------------------------------------------------------- capture
  def capture(self) -> None:
    from miniinfer.scheduler.scheduler_batch import ForwardBatch, ForwardMode

    for batch_size in reversed(self.capture_batch_sizes):
      try:
        captured = self._new_capture(batch_size)
        # 捕获期填充合法占位值：token 0 / 位置 1 / 页 0 / 槽位 i / seq_len 2
        captured.positions.fill_(1)
        captured.cache_seqlens.fill_(2)
        captured.out_cache_loc.fill_(0)
        for i in range(batch_size):
          captured.req_pool_indices[i] = i
        captured.seq_lens_int64.copy_(captured.cache_seqlens.to(torch.int64))
        self.attn_backend.init_cuda_graph_metadata(
          batch_size=batch_size,
          block_table=captured.block_table,
          cache_seqlens=captured.cache_seqlens,
          max_seq_len_k=2,
        )
        captured.attn_metadata = self.attn_backend.forward_metadata
        graph_batch = ForwardBatch(
          forward_mode=ForwardMode.DECODE,
          batch_size=batch_size,
          input_ids=captured.input_ids,
          positions=captured.positions,
          req_pool_indices=captured.req_pool_indices,
          out_cache_loc=captured.out_cache_loc,
          seq_lens=captured.seq_lens_int64,
          all_seqs=None,  # 池化前向不需要请求对象
          attn_backend=self.attn_backend,
        )
        captured.graph_batch = graph_batch

        torch.cuda.synchronize()
        with torch.no_grad():
          # warmup（Triton/cutlass 的首次编译与 autotune 必须在捕获前发生）
          out = self.model.forward_decode_graph(
            captured.input_ids, captured.positions, graph_batch
          )
          captured.output_logits.copy_(out.logits)
        torch.cuda.synchronize()

        with torch.cuda.graph(captured.graph):
          out = self.model.forward_decode_graph(
            captured.input_ids, captured.positions, graph_batch
          )
          captured.output_logits.copy_(out.logits)
        torch.cuda.synchronize()
        self.graphs[batch_size] = captured
        logger.info("HybridDecodeGraph: captured batch_size=%d", batch_size)
      except Exception as error:  # noqa: BLE001 - 捕获失败必须回落 eager
        logger.warning("HybridDecodeGraph: capture bs=%d failed: %r; 回落 eager", batch_size, error)

  # ----------------------------------------------------------------- replay
  def replay(self, forward_batch: Any) -> BaseModelOutput | None:
    """回放一个 decode batch；不可用时返回 None。"""
    batch_size = int(forward_batch.input_ids.shape[0])
    bucket = self.padded_batch_size(batch_size)
    if bucket is None:
      self.skips["no_bucket"] += 1
      return None
    captured = self.graphs[bucket]
    # 一次 H2D 覆盖整块静态输入；padding 尾部写 0（哨兵）
    captured.input_ids[:batch_size].copy_(forward_batch.input_ids)
    captured.positions[:batch_size].copy_(forward_batch.positions)
    captured.out_cache_loc[:batch_size].copy_(forward_batch.out_cache_loc)
    captured.req_pool_indices[:batch_size].copy_(forward_batch.req_pool_indices)
    if bucket > batch_size:
      # padding 的 token/位置/页全部写哨兵 0；**状态槽位写池里的哨兵槽**
      # （padding 的 delta-rule 更新会落进它，绝不能覆盖真实请求的状态）
      captured.input_ids[batch_size:].zero_()
      captured.positions[batch_size:].zero_()
      captured.out_cache_loc[batch_size:].zero_()
      captured.req_pool_indices[batch_size:].fill_(self.pad_slot)

    # attention 图 metadata：block_table / seq_lens 逐 replay 重算。
    # 引擎（Python scheduler）不一定提供 native_block_table —— dense 跑器在这种情况下
    # 自己从 KV manager 建页表，这里必须同样处理，否则会一直在早退（假回放）。
    block_table = getattr(forward_batch, "native_block_table", None)
    if block_table is None:
      max_seq_len_cpu = getattr(forward_batch, "max_seq_len", None)
      if max_seq_len_cpu is None:
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        if seq_lens_cpu is None:
          self.skips["no_cpu_seq_lens"] += 1
          return None
        max_seq_len_cpu = int(seq_lens_cpu.max())
      raw = self.kv_cache_mgr.get_page_table(forward_batch, int(max_seq_len_cpu))
      block_table = (raw[:, :: self.page_size].contiguous() // self.page_size).to(torch.int32)
    rows = min(batch_size, block_table.shape[0])
    cols = min(captured.block_table.shape[1], block_table.shape[1])
    captured.block_table[:rows, :cols].copy_(block_table[:rows, :cols].to(torch.int32))
    if rows < bucket:
      captured.block_table[rows:].zero_()
    seq_lens_int32 = getattr(forward_batch, "seq_lens_int32", None)
    if seq_lens_int32 is None:
      seq_lens_int32 = forward_batch.seq_lens.to(torch.int32)
    captured.cache_seqlens[:batch_size].copy_(seq_lens_int32[:batch_size])
    if bucket > batch_size:
      captured.cache_seqlens[batch_size:].fill_(2)  # 哨兵：padding 槽位读 page 0 的假 KV
    # max_seq_len_k 必须来自 CPU 侧元数据（GPU .item() 会引入流同步、破坏 overlap）
    max_seq_len_k = getattr(forward_batch, "max_seq_len", None)
    if max_seq_len_k is None:
      seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
      if seq_lens_cpu is None:
        return None
      max_seq_len_k = int(seq_lens_cpu.max())
    self.attn_backend.forward_metadata = captured.attn_metadata
    update_native = getattr(self.attn_backend, "update_native_cuda_graph_metadata", None)
    if update_native is None or not update_native(forward_batch, bucket):
      self.attn_backend.update_cuda_graph_metadata(
        cache_seqlens=captured.cache_seqlens,
        max_seq_len_k=int(max_seq_len_k),
      )

    captured.graph.replay()
    # 必须 clone：这是静态 buffer 的视图，overlap/下一步 replay 会覆盖它（对齐 dense 跑器）
    self.replays += 1
    return BaseModelOutput(
      logits=captured.output_logits[:batch_size].clone(),
      last_hidden_state=None,
      hidden_states=None,
    )


__all__ = ["HybridCapture", "HybridDecodeGraphRunner"]
