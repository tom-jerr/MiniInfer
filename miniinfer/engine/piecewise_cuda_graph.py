"""Breakable CUDA Graph runner for prefill.

Prefill contains graph-friendly dense work and dynamic operations such as
variable-length attention and MoE routing.  The runner pads token inputs to a
static bucket and captures the model as a :class:`BreakableCUDAGraph`:

* dense regions are real ``torch.cuda.CUDAGraph`` segments;
* attention and MoE ``forward`` functions are saved as eager graph breaks;
* fixed-address tensors bridge captured and eager regions;
* input/metadata buffers are updated in place before replay.

The current admission policy intentionally remains conservative: only EXTEND
batches without prefix-cache hits are replayed.  Unsupported shapes fall back
to the normal eager prefill path in ``ModelRunner``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from miniinfer.engine.breakable_cuda_graph import (
  BreakableCUDAGraph,
  BreakableCUDAGraphCapture,
  eager_on_graph,
)
from miniinfer.utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class BreakableMethod:
  """An object method that must stay eager between captured segments."""

  owner: Any
  method_name: str = "forward"


class PiecewiseCudaGraphRunner:
  """Capture and replay bucketed prefill as a breakable CUDA graph."""

  def __init__(
    self,
    model_runner: Any,
    buckets: list[int] | None = None,
    max_nseq: int = 256,
  ) -> None:
    self.model_runner = model_runner
    self.device = model_runner.device
    self.dtype = model_runner.config.dtype
    self.kv_cache_mgr = model_runner.kv_cache_mgr
    self.attn_backend = model_runner.attn_backend
    self.model = model_runner.model
    self.max_nseq = max_nseq
    self.vocab_size = model_runner.model_config.vocab_size

    max_extend = getattr(model_runner.config, "max_extend_len", 8192)
    if buckets is None:
      configured = os.getenv("MINIINFER_PREFILL_CG_BUCKETS", "").strip()
      if configured:
        buckets = [int(value) for value in configured.split(",") if value.strip()]
        if any(bucket <= 0 or bucket > max_extend for bucket in buckets):
          raise ValueError(
            "MINIINFER_PREFILL_CG_BUCKETS values must be in "
            f"[1, {max_extend}], got {buckets}"
          )
      else:
        buckets = []
        bucket = 1024
        while bucket <= max_extend:
          buckets.append(bucket)
          bucket *= 2
    self.buckets = sorted(set(buckets))

    self.graphs: dict[int, dict[str, Any]] = {}
    self._extra_breakable_methods: list[BreakableMethod] = []
    self._graph_pool: tuple[int, int] | None = None
    self._captured = False

  def register_breakable_fn(self, owner: Any, method_name: str = "forward") -> None:
    """Register an additional method to save and execute eagerly in BCG."""
    method = getattr(owner, method_name, None)
    if not callable(method):
      raise TypeError(f"{owner!r}.{method_name} is not callable")
    self._extra_breakable_methods.append(BreakableMethod(owner, method_name))

  def is_available(self) -> bool:
    return self._captured and bool(self.graphs)

  def _bucket_for(self, total_tokens: int) -> int | None:
    for bucket in self.buckets:
      if total_tokens <= bucket and (not self._captured or bucket in self.graphs):
        return bucket
    return None

  def capture(self) -> None:
    from miniinfer.scheduler.scheduler_batch import ForwardBatch, ForwardMode

    if not torch.cuda.is_available():
      logger.info("Breakable prefill CUDA graph disabled: CUDA is unavailable")
      self._captured = True
      return

    if self._graph_pool is None:
      self._graph_pool = torch.cuda.graph_pool_handle()

    for bucket in self.buckets:
      try:
        self._capture_bucket(bucket, ForwardBatch, ForwardMode)
      except Exception as error:  # noqa: BLE001 - one failed bucket must fall back
        logger.warning(f"BreakableCudaGraph: capture bucket={bucket} failed: {error!r}; skip")
    self._captured = True
    logger.info(
      "BreakableCudaGraph captured buckets=%s segments=%s eager_breaks=%s",
      list(self.graphs),
      {bucket: len(item["graph"].segments) for bucket, item in self.graphs.items()},
      {bucket: len(item["graph"].breakable_fns) for bucket, item in self.graphs.items()},
    )

  def _default_breakable_methods(self) -> list[BreakableMethod]:
    methods = [BreakableMethod(self.attn_backend)]

    # Grouped expert dispatch has dynamic routing/sorting and remains eager.
    # Import lazily so dense-only users do not pay the MoE import cost.
    try:
      from miniinfer.layers.fused_moe import FusedMoE

      methods.extend(
        BreakableMethod(module) for module in self.model.modules() if isinstance(module, FusedMoE)
      )
    except ImportError:
      pass
    methods.extend(self._extra_breakable_methods)
    return methods

  @contextmanager
  def _install_eager_breaks(self) -> Iterator[None]:
    originals: list[tuple[Any, str, Any]] = []
    seen: set[tuple[int, str]] = set()
    try:
      for spec in self._default_breakable_methods():
        key = (id(spec.owner), spec.method_name)
        if key in seen:
          continue
        seen.add(key)
        original = getattr(spec.owner, spec.method_name)
        originals.append((spec.owner, spec.method_name, original))
        setattr(
          spec.owner,
          spec.method_name,
          eager_on_graph(enable=True)(original),
        )
      yield
    finally:
      for owner, method_name, original in reversed(originals):
        setattr(owner, method_name, original)

  def _capture_bucket(self, bucket: int, ForwardBatch: Any, ForwardMode: Any) -> None:
    device = self.device
    capacity_nseq = self.max_nseq

    input_ids = torch.zeros(bucket, dtype=torch.int64, device=device)
    positions = torch.zeros(bucket, dtype=torch.int64, device=device)
    out_cache_loc = torch.zeros(bucket, dtype=torch.int64, device=device)
    seq_lens = torch.zeros(capacity_nseq, dtype=torch.int64, device=device)
    seq_lens[0] = bucket
    extend_seq_lens = torch.zeros(capacity_nseq, dtype=torch.int64, device=device)
    extend_seq_lens[0] = bucket
    extend_prefix_lens = torch.zeros(capacity_nseq, dtype=torch.int64, device=device)
    req_pool_indices = torch.zeros(capacity_nseq, dtype=torch.int64, device=device)
    # The model indexes this fixed-address tensor inside the final graph
    # segment.  Its contents, not its address/shape, change at replay.
    last_token_indices = torch.zeros(capacity_nseq, dtype=torch.int64, device=device)

    graph_batch = ForwardBatch(
      forward_mode=ForwardMode.EXTEND,
      batch_size=capacity_nseq,
      input_ids=input_ids,
      positions=positions,
      req_pool_indices=req_pool_indices,
      out_cache_loc=out_cache_loc,
      seq_lens=seq_lens,
      seq_lens_int32=seq_lens.to(torch.int32),
      all_seqs=None,
      attn_backend=self.attn_backend,
      last_token_indices=last_token_indices,
    )
    graph_batch.extend_seq_lens = extend_seq_lens
    graph_batch.extend_prefix_lens = extend_prefix_lens
    graph_batch.extend_seq_lens_cpu = [bucket] + [0] * (capacity_nseq - 1)
    graph_batch.extend_prefix_lens_cpu = [0] * capacity_nseq
    graph_batch.max_seq_len = bucket

    self.attn_backend.init_extend_cuda_graph_metadata(
      forward_batch=graph_batch,
      bucket=bucket,
      max_nseq=capacity_nseq,
    )
    attn_metadata = self.attn_backend.forward_metadata

    # Warm up kernels/JIT outside capture.  last_token_indices makes the model
    # return a fixed [capacity_nseq, vocab] tensor for every bucket.
    torch.cuda.synchronize()
    with torch.no_grad():
      warmup_output = self.model.forward(
        input_ids,
        positions,
        graph_batch,
        return_hidden_states=False,
      )
    torch.cuda.synchronize()

    output_logits = torch.empty_like(warmup_output.logits)
    graph = BreakableCUDAGraph()
    capture_stream = torch.cuda.Stream(device=torch.device(device))
    capture_stream.wait_stream(torch.cuda.current_stream())

    with (
      torch.no_grad(),
      self._install_eager_breaks(),
      BreakableCUDAGraphCapture(
        graph,
        pool=self._graph_pool,
        stream=capture_stream,
      ),
    ):
      output = self.model.forward(
        input_ids,
        positions,
        graph_batch,
        return_hidden_states=False,
      )
      output_logits.copy_(output.logits)

    torch.cuda.current_stream().wait_stream(capture_stream)
    self.graphs[bucket] = {
      "graph": graph,
      "graph_batch": graph_batch,
      "attn_metadata": attn_metadata,
      "input_ids": input_ids,
      "positions": positions,
      "out_cache_loc": out_cache_loc,
      "seq_lens": seq_lens,
      "extend_seq_lens": extend_seq_lens,
      "extend_prefix_lens": extend_prefix_lens,
      "req_pool_indices": req_pool_indices,
      "last_token_indices": last_token_indices,
      "output_logits": output_logits,
      # Retain the stream wrapper for the lifetime of its captured graphs.
      "capture_stream": capture_stream,
    }
    logger.debug(
      "BreakableCudaGraph captured bucket=%s with %s segments and %s eager breaks",
      bucket,
      len(graph.segments),
      len(graph.breakable_fns),
    )

  def replay(self, forward_batch: Any) -> Any:
    """Replay a supported prefill batch, or return ``None`` for eager fallback."""
    from miniinfer.models.base import BaseModelOutput

    if forward_batch.extend_prefix_lens_cpu and any(
      prefix > 0 for prefix in forward_batch.extend_prefix_lens_cpu
    ):
      return None

    total_tokens = forward_batch.input_ids.shape[0]
    bucket = self._bucket_for(total_tokens)
    if bucket is None or forward_batch.batch_size > self.max_nseq:
      return None

    captured = self.graphs[bucket]
    actual_nseq = forward_batch.batch_size

    captured["input_ids"][:total_tokens].copy_(forward_batch.input_ids)
    captured["positions"][:total_tokens].copy_(forward_batch.positions)
    captured["out_cache_loc"][:total_tokens].copy_(forward_batch.out_cache_loc)
    if total_tokens < bucket:
      captured["input_ids"][total_tokens:].zero_()
      captured["positions"][total_tokens:].zero_()
      # Page/slot zero is reserved and safe for dummy KV writes.
      captured["out_cache_loc"][total_tokens:].zero_()

    source_last_indices = getattr(forward_batch, "last_token_indices", None)
    if source_last_indices is None:
      last_indices = []
      offset = 0
      for length in forward_batch.extend_seq_lens_cpu or []:
        offset += int(length)
        last_indices.append(max(offset - 1, 0))
      source_last_indices = torch.as_tensor(
        last_indices,
        dtype=torch.int64,
        device=self.device,
      )
    captured["last_token_indices"][:actual_nseq].copy_(source_last_indices[:actual_nseq])
    captured["last_token_indices"][actual_nseq:].zero_()

    # The backend is shared by all buckets, so select this bucket's stable
    # metadata object before its saved eager attention functions run.
    self.attn_backend.forward_metadata = captured["attn_metadata"]
    self.attn_backend.update_extend_cuda_graph_metadata(
      forward_batch=forward_batch,
      bucket=bucket,
      static_buffers=captured,
    )

    captured["graph"].replay()
    logits = captured["output_logits"][:actual_nseq].clone()
    return BaseModelOutput(logits=logits, last_hidden_state=None, hidden_states=None)


__all__ = ["BreakableMethod", "PiecewiseCudaGraphRunner"]
