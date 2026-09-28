"""Convert a native scheduler packet into ModelRunner's forward input.

The native scheduler owns request and KV identities.  Its packed packet is
uploaded once; the device views below keep the upload alive after the CPU ring
lease is released.  The caller must use the same CUDA stream for page-table
materialization and this conversion, then order the model stream after it.
"""

from __future__ import annotations

from typing import Mapping

import torch

from miniinfer.scheduler.scheduler_batch import ForwardBatch, ForwardMode, Req


def forward_batch_from_native_packet(
  lease,
  device_packet,
  *,
  attn_backend=None,
  requests: Mapping[int, Req] | None = None,
  resources=None,
  direct_page_table: bool = True,
) -> ForwardBatch:
  """Build the complete prefill/decode metadata consumed by ``ModelRunner``.

  ``SchedulerCore.plan`` checks physical KV and future buffers before the model
  sees a plan.  The direct path passes a page-level table to attention; the
  legacy path requires ``materialize_packed_page_table`` first.  ``requests``
  is optional for a benchmark, but required when post-processing sampled rows.
  """
  if int(lease.metadata["abi_version"]) != 2:
    raise ValueError("native ModelRunner bridge requires compact packet ABI 2")
  mode = ForwardMode(int(lease.metadata["mode"]))
  if mode not in (ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.MIXED):
    raise ValueError("native ModelRunner bridge requires a nonempty forward plan")
  batch_size = int(lease.metadata["batch_size"])
  if batch_size < 1:
    raise ValueError("native ModelRunner bridge requires a nonempty batch")

  # Snapshot the few CPU fields needed after releasing the ring slot.  The
  # large token/block arrays stay as device views of the single packet upload.
  seq_lens_cpu = lease.field("seq_lens").clone()
  prefix_lens_cpu = lease.field("prefix_lens").tolist() if mode.is_extend() else None
  extend_lens_cpu = lease.field("extend_lens").tolist() if mode.is_extend() else None
  all_seqs = None
  if requests is not None:
    all_seqs = [requests[int(request_id)] for request_id in
                lease.field("request_ids").tolist()]

  device = device_packet.integers.device
  if device.type != "cuda" or device_packet.floats.device != device:
    raise ValueError("native ModelRunner bridge requires a single CUDA device")
  device_packet.wait_on(torch.cuda.current_stream(device))

  seq_lens = device_packet.field("seq_lens")
  input_ids = device_packet.field("input_ids")
  if bool(torch.any(lease.field("future_indices") != 0)):
    if resources is None:
      raise ValueError("native overlap input requires future-slot resources")
    # The resource bridge validates the slot generation and waits for the
    # producer's sample event before replacing a GPU input placeholder.
    input_ids = resources.resolve_input_ids(lease.packet_view(), input_ids)
  block_table = None
  if direct_page_table:
    blocks = device_packet.field("block_table")
    offsets = device_packet.field("block_table_offsets")
    max_cols = int(lease.metadata["max_block_cols"])
    if max_cols < 1 or blocks.numel() < max_cols:
      raise ValueError("native plan has no usable page table")
    if int(lease.metadata["uniform_block_cols"]):
      # Decode batches with equal context use a view: no GPU gather or token
      # table expansion.  Only the page-id dtype conversion remains.
      block_table = blocks.view(batch_size, max_cols).to(torch.int32)
    else:
      columns = torch.arange(max_cols, device=device).unsqueeze(0)
      row_widths = offsets[1:] - offsets[:-1]
      source = (offsets[:-1].unsqueeze(1) + columns).clamp(max=blocks.numel() - 1)
      block_table = blocks[source].masked_fill(
        columns >= row_widths.unsqueeze(1), 0).to(torch.int32)
  forward_batch = ForwardBatch(
    forward_mode=mode,
    batch_size=batch_size,
    input_ids=input_ids,
    positions=device_packet.field("positions"),
    req_pool_indices=device_packet.field("req_pool_indices"),
    out_cache_loc=device_packet.field("out_cache_loc"),
    attn_backend=attn_backend,
    native_block_table=block_table,
    all_seqs=all_seqs,
    sampling_temperatures=device_packet.field("temperatures"),
    sampling_top_ps=device_packet.field("top_ps"),
    sampling_top_ks=device_packet.field("top_ks"),
    seq_lens=seq_lens,
    seq_lens_int32=seq_lens.to(torch.int32),
    seq_lens_cpu=seq_lens_cpu,
    max_seq_len=int(lease.metadata["max_seq_len"]),
  )
  forward_batch.sampling_enable_top_k_top_p = bool(lease.metadata["sampling_filter"])
  forward_batch.sampling_all_greedy = bool(lease.metadata["sampling_all_greedy"])
  forward_batch.sampling_all_non_greedy = bool(lease.metadata["sampling_all_non_greedy"])

  if mode.is_extend():
    extend_lens = device_packet.field("extend_lens")
    forward_batch.extend_seq_lens = extend_lens
    forward_batch.extend_prefix_lens = device_packet.field("prefix_lens")
    forward_batch.extend_seq_lens_cpu = extend_lens_cpu
    forward_batch.extend_prefix_lens_cpu = prefix_lens_cpu
    forward_batch.last_token_indices = torch.clamp(
      torch.cumsum(extend_lens, dim=0) - 1, min=0)
  return forward_batch
