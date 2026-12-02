"""MiniInfer 自带的 int8 KV attention 后端（extend + decode）。

KV 以 int8 存储，每个 ``(slot, kv_head)`` 行配一个 fp32 absmax scale（store 内核写入时
算出，见 ``kernels/csrc/ops/kv_int8.cu``）。这条路径**不用 flashinfer**：它的
``k_scale/v_scale`` 是 per-tensor 语义，读不了按行量化的 cache。

metadata 是稠密页表：``[rows, max_pages]`` int32，逻辑页 → 物理页，page 0 是哨兵、
永不被寻址（引擎的页号从 1 开始，与此一致）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .base_backend import AttentionBackend


@dataclass
class Int8KVMetadata:
  page_table: torch.Tensor | None = None  # int32 [rows, max_pages]
  seq_lens: torch.Tensor | None = None  # int32 [rows]
  qo_indptr: torch.Tensor | None = None  # int32 [rows + 1]，仅 extend 用


class Int8KVBackend(AttentionBackend):
  def __init__(self, kv_cache_mgr):
    super().__init__()
    # 延迟导入：extend 算子是后加的（kernels/ops.py），导入失败只应影响这条路径。
    from kernels.ops import attention_kv_int8, attention_kv_int8_extend

    self._attention_decode = attention_kv_int8
    self._attention_extend = attention_kv_int8_extend
    self.kv_cache_mgr = kv_cache_mgr
    self.page_size = kv_cache_mgr.page_size
    self.device = kv_cache_mgr.device
    self.forward_metadata: Int8KVMetadata | None = None

  def type(self) -> str:
    return "int8"

  def init_forward_metadata(self, forward_batch):
    max_seq_len = forward_batch.max_seq_len
    page_table = forward_batch.native_block_table
    if not isinstance(page_table, torch.Tensor):
      if max_seq_len is None:
        if forward_batch.seq_lens_cpu is not None:
          max_seq_len = int(forward_batch.seq_lens_cpu.max())
        else:
          max_seq_len = int(forward_batch.seq_lens.max().item())
      # 稠密页表：每页只取首 token 的位置，再换算成页号（token 表宽度 = max_seq_len）。
      # 超出本请求 seq_len 的列不会被内核读（只读 ceil(seq_len / page_size) 页）。
      raw = self.kv_cache_mgr.get_page_table(forward_batch, max_seq_len)
      page_table = (raw[:, :: self.page_size] // self.page_size).to(torch.int32)

    metadata = Int8KVMetadata(
      page_table=page_table,
      seq_lens=forward_batch.seq_lens.to(torch.int32),
    )
    if not forward_batch.forward_mode.is_decode():
      # MIXED 模式下 decode 请求以 extend_len=1 混在同一个 extend 里，
      # 所以 q 行数由 extend_seq_lens 决定（与 flashinfer 后端的 qo_indptr 同源）。
      extend_lens = forward_batch.extend_seq_lens
      qo_indptr = torch.zeros(extend_lens.numel() + 1, dtype=torch.int32, device=self.device)
      torch.cumsum(extend_lens, dim=0, out=qo_indptr[1:])
      metadata.qo_indptr = qo_indptr
    self.forward_metadata = metadata

  def _kv_tensors(self, layer):
    k_cache, v_cache = self.kv_cache_mgr.get_kv_buffer(layer.layer_id)
    k_scales, v_scales = self.kv_cache_mgr.get_kv_scales(layer.layer_id)
    return k_cache, v_cache, k_scales, v_scales

  def forward_decode(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer,
    forward_batch,
    save_kv_cache: bool = True,
    **kwargs,
  ) -> torch.Tensor:
    if k is not None and save_kv_cache:
      self.kv_cache_mgr.set_kv_buffer(layer.layer_id, forward_batch.out_cache_loc, k, v)
    metadata = self.forward_metadata
    k_cache, v_cache, k_scales, v_scales = self._kv_tensors(layer)
    output = self._attention_decode(
      q.view(-1, layer.tp_q_head_num, layer.head_dim),
      k_cache,
      v_cache,
      k_scales,
      v_scales,
      metadata.page_table,
      metadata.seq_lens,
      page_size=self.page_size,
      softmax_scale=layer.scaling,
    )
    return output.view(-1, layer.tp_q_head_num * layer.v_head_dim)

  def forward_extend(
    self,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer,
    forward_batch,
    save_kv_cache: bool = True,
    **kwargs,
  ) -> torch.Tensor:
    if k is not None and save_kv_cache:
      self.kv_cache_mgr.set_kv_buffer(layer.layer_id, forward_batch.out_cache_loc, k, v)
    metadata = self.forward_metadata
    k_cache, v_cache, k_scales, v_scales = self._kv_tensors(layer)
    output = self._attention_extend(
      q.view(-1, layer.tp_q_head_num, layer.head_dim),
      k_cache,
      v_cache,
      k_scales,
      v_scales,
      metadata.qo_indptr,
      metadata.page_table,
      metadata.seq_lens,
      page_size=self.page_size,
      softmax_scale=layer.scaling,
    )
    return output.view(-1, layer.tp_q_head_num * layer.v_head_dim)
