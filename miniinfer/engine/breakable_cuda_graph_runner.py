"""SGLang-style Breakable CUDA Graph runner for prefill / extend / mixed batches.

Supports both Dense (Qwen2 / Qwen3) and Hybrid (Qwen3.5 Full Attention + Gated DeltaNet):
  - Segment 0      : embedding + layer[0].pre_break
  - Break l        : eager variable-length sequence mixer on only `actual_T` tokens
                     (FlashInfer Attention for full layers; conv1d+GDN recurrence+norm for linear layers)
  - Segment l + 1  : layer[l].post_break (o_proj/out_proj -> norm -> MLP) + layer[l+1].pre_break
  - Final Segment  : layer[L-1].post_break + final_norm
  - Post-Graph     : last-token gather + lm_head

All token-wise compute (Embedding, RMSNorm, QKV/InProj/O/OutProj/MLP GEMMs, RoPE, SiLU*Mul)
runs inside captured CUDA Graphs padded to bucket T, while variable-length Attention / GDN
runs eagerly on only `actual_T` tokens.
"""

from __future__ import annotations

from typing import Any

import torch

from miniinfer.layers.linear import linear
from miniinfer.models.base import BaseModelOutput
from miniinfer.scheduler.scheduler_batch import ForwardBatch
from miniinfer.utils import get_logger

logger = get_logger(__name__)


def _get_inner_model(model: Any) -> Any | None:
  for attr in ("qwen3", "qwen2"):
    inner = getattr(model, attr, None)
    if inner is not None and hasattr(inner, "layers") and hasattr(inner, "embedding"):
      return inner
  if hasattr(model, "layers") and hasattr(model, "embedding") and hasattr(model, "norm"):
    return model
  return None


# ---------------- Dense (Qwen2 / Qwen3) layer hooks ----------------


def _dense_pre_attn(attn: Any, positions: torch.Tensor, hidden_states: torch.Tensor):
  qkv = linear(hidden_states, attn.qkv_proj.weight, kind="qkv")
  if getattr(attn.qkv_proj, "bias", None) is not None:
    qkv = qkv + attn.qkv_proj.bias
  q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
  if hasattr(attn, "q_norm") and hasattr(attn, "k_norm"):
    t = q.shape[0]
    q = attn.q_norm(q.reshape(-1, attn.head_dim)).reshape(t, -1)
    k = attn.k_norm(k.reshape(-1, attn.head_dim)).reshape(t, -1)
  q, k = attn.rope(positions, q, k)
  return q, k, v


def _dense_post_attn(
  layer: Any, attn_output: torch.Tensor, residual: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  hidden_states = linear(attn_output, layer.self_attn.o_proj.weight, kind="dense")
  hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
  hidden_states = layer.mlp(hidden_states)
  return hidden_states, residual


# ---------------- Hybrid (Qwen3.5 Full + Gated DeltaNet) layer hooks ----------------


def _hybrid_full_pre(attn: Any, positions: torch.Tensor, hidden_states: torch.Tensor):
  t = hidden_states.shape[0]
  q_gate = linear(hidden_states, attn.q_proj.weight, kind="qkv").view(
    t, attn.num_heads, 2 * attn.head_dim
  )
  q, gate = torch.chunk(q_gate, 2, dim=-1)
  k = linear(hidden_states, attn.k_proj.weight, kind="qkv").view(
    t, attn.num_kv_heads, attn.head_dim
  )
  v = linear(hidden_states, attn.v_proj.weight, kind="qkv").view(
    t, attn.num_kv_heads, attn.head_dim
  )
  q = attn.q_norm(q)
  k = attn.k_norm(k)
  q, k = attn.rope(positions, q, k)
  return q.reshape(t, -1), k.reshape(t, -1), v.reshape(t, -1), gate.reshape(t, -1)


def _hybrid_post(
  layer: Any,
  attn_out: torch.Tensor,
  gate_out: torch.Tensor,
  gdn_out: torch.Tensor,
  residual: torch.Tensor,
) -> torch.Tensor:
  if layer.layer_type == "full_attention":
    x = linear(attn_out * torch.sigmoid(gate_out), layer.self_attn.o_proj.weight, kind="dense")
  else:
    x = linear(gdn_out, layer.linear_attn.out_proj.weight, kind="dense")
  h = residual + x
  return h + layer.mlp(layer.post_attention_layernorm(h))


class BreakableCudaGraphRunner:
  """Captures and replays breakable CUDA Graphs split at Attention / GDN for prefill & mixed."""

  DEFAULT_BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)

  def __init__(
    self,
    model: Any,
    *,
    max_capture_tokens: int = 1024,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
  ) -> None:
    self.model = model
    self.inner = _get_inner_model(model)
    self.dtype = dtype
    self.device = torch.device(device)
    self.max_capture_tokens = int(max_capture_tokens)
    self.capture_tokens: list[int] = [
      t for t in self.DEFAULT_BUCKETS if t <= self.max_capture_tokens
    ]
    if not self.capture_tokens:
      self.capture_tokens = [self.max_capture_tokens]

    # Bucket T -> list of (num_layers + 1) captured CUDAGraphs.
    self.graphs: dict[int, list[torch.cuda.CUDAGraph]] = {}
    self.graph_pool = None
    self._captured = False
    self.replay_count = 0

    if self.inner is None:
      return

    self.num_layers = len(self.inner.layers)
    self.is_hybrid = hasattr(self.inner.layers[0], "layer_type")
    self.hidden_size = int(self.inner.config.hidden_size)

    max_t = max(self.capture_tokens)
    self.input_ids_buf = torch.zeros(max_t, dtype=torch.int64, device=self.device)
    self.positions_buf = torch.zeros(max_t, dtype=torch.int64, device=self.device)
    self.hidden_buf = torch.empty((max_t, self.hidden_size), dtype=self.dtype, device=self.device)
    self.residual_buf = torch.empty((max_t, self.hidden_size), dtype=self.dtype, device=self.device)

    if not self.is_hybrid:
      layer0_attn = self.inner.layers[0].self_attn
      self.q_size = int(layer0_attn.q_size)
      self.kv_size = int(layer0_attn.kv_size)
      self.q_buf = torch.empty((max_t, self.q_size), dtype=self.dtype, device=self.device)
      self.k_buf = torch.empty((max_t, self.kv_size), dtype=self.dtype, device=self.device)
      self.v_buf = torch.empty((max_t, self.kv_size), dtype=self.dtype, device=self.device)
      self.attn_out_buf = torch.zeros((max_t, self.q_size), dtype=self.dtype, device=self.device)
      self.gate_buf = None
      self.gdn_fused_buf = None
      self.gdn_out_buf = None
    else:
      full_layer = next(l for l in self.inner.layers if l.layer_type == "full_attention")
      lin_layer = next(l for l in self.inner.layers if l.layer_type != "full_attention")
      fa = full_layer.self_attn
      la = lin_layer.linear_attn
      self.q_size = int(fa.num_heads * fa.head_dim)
      self.kv_size = int(fa.num_kv_heads * fa.head_dim)
      self.gdn_fused_dim = int(la.in_proj_fused.out_features)
      self.gdn_value_dim = int(la.value_dim)
      self.q_buf = torch.empty((max_t, self.q_size), dtype=self.dtype, device=self.device)
      self.k_buf = torch.empty((max_t, self.kv_size), dtype=self.dtype, device=self.device)
      self.v_buf = torch.empty((max_t, self.kv_size), dtype=self.dtype, device=self.device)
      self.gate_buf = torch.empty((max_t, self.q_size), dtype=self.dtype, device=self.device)
      self.attn_out_buf = torch.zeros((max_t, self.q_size), dtype=self.dtype, device=self.device)
      self.gdn_fused_buf = torch.empty(
        (max_t, self.gdn_fused_dim), dtype=self.dtype, device=self.device
      )
      self.gdn_out_buf = torch.zeros(
        (max_t, self.gdn_value_dim), dtype=self.dtype, device=self.device
      )

  def is_available(self) -> bool:
    return self._captured and len(self.graphs) > 0

  def _find_bucket(self, num_tokens: int) -> int | None:
    for t in self.capture_tokens:
      if t >= num_tokens:
        return t
    return None

  def _capture_segment(self, fn, stream: torch.cuda.Stream) -> torch.cuda.CUDAGraph:
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=self.graph_pool, stream=stream):
      fn()
    return g

  def _build_dense_segments(self, t: int):
    ids = self.input_ids_buf[:t]
    pos = self.positions_buf[:t]
    hid = self.hidden_buf[:t]
    res = self.residual_buf[:t]
    q_out = self.q_buf[:t]
    k_out = self.k_buf[:t]
    v_out = self.v_buf[:t]
    a_out = self.attn_out_buf[:t]
    layers = self.inner.layers

    def seg_0() -> None:
      h = self.inner.embedding(ids)
      res.copy_(h)
      h = layers[0].input_layernorm(h)
      q, k, v = _dense_pre_attn(layers[0].self_attn, pos, h)
      q_out.copy_(q)
      k_out.copy_(k)
      v_out.copy_(v)

    def make_seg_mid(idx: int):
      cur_layer = layers[idx]
      next_layer = layers[idx + 1]

      def seg_mid() -> None:
        h, r = _dense_post_attn(cur_layer, a_out, res)
        h, r = next_layer.input_layernorm(h, r)
        res.copy_(r)
        q, k, v = _dense_pre_attn(next_layer.self_attn, pos, h)
        q_out.copy_(q)
        k_out.copy_(k)
        v_out.copy_(v)

      return seg_mid

    def seg_last() -> None:
      h, r = _dense_post_attn(layers[-1], a_out, res)
      h = self.inner.norm(h + r)
      hid.copy_(h)

    return [seg_0] + [make_seg_mid(i) for i in range(self.num_layers - 1)] + [seg_last]

  def _build_hybrid_segments(self, t: int):
    ids = self.input_ids_buf[:t]
    pos = self.positions_buf[:t]
    hid = self.hidden_buf[:t]
    res = self.residual_buf[:t]
    q_out = self.q_buf[:t]
    k_out = self.k_buf[:t]
    v_out = self.v_buf[:t]
    g_out = self.gate_buf[:t]
    a_out = self.attn_out_buf[:t]
    gdn_f = self.gdn_fused_buf[:t]
    gdn_o = self.gdn_out_buf[:t]
    layers = self.inner.layers

    def run_pre(layer: Any, h: torch.Tensor) -> None:
      x = layer.input_layernorm(h)
      if layer.layer_type == "full_attention":
        q, k, v, gate = _hybrid_full_pre(layer.self_attn, pos, x)
        q_out.copy_(q)
        k_out.copy_(k)
        v_out.copy_(v)
        g_out.copy_(gate)
      else:
        gdn_f.copy_(linear(x, layer.linear_attn.in_proj_fused.weight, kind="dense"))

    def seg_0() -> None:
      h = self.inner.embedding(ids)
      res.copy_(h)
      run_pre(layers[0], h)

    def make_seg_mid(idx: int):
      cur_layer = layers[idx]
      next_layer = layers[idx + 1]

      def seg_mid() -> None:
        h = _hybrid_post(cur_layer, a_out, g_out, gdn_o, res)
        res.copy_(h)
        run_pre(next_layer, h)

      return seg_mid

    def seg_last() -> None:
      h = _hybrid_post(layers[-1], a_out, g_out, gdn_o, res)
      hid.copy_(self.inner.norm(h))

    return [seg_0] + [make_seg_mid(i) for i in range(self.num_layers - 1)] + [seg_last]

  def _capture_bucket(self, t: int, stream: torch.cuda.Stream) -> list[torch.cuda.CUDAGraph]:
    segs = self._build_hybrid_segments(t) if self.is_hybrid else self._build_dense_segments(t)

    # Warmup all segments once on the capture stream so cuBLAS/Triton workspaces are initialized.
    with torch.cuda.stream(stream), torch.no_grad():
      for fn in segs:
        fn()
    stream.synchronize()

    captured: list[torch.cuda.CUDAGraph] = []
    with torch.no_grad():
      for fn in segs:
        captured.append(self._capture_segment(fn, stream))
    stream.synchronize()
    return captured

  def warmup(self) -> None:
    if self.inner is None or self.device.type != "cuda":
      return
    logger.info(
      "Capturing Breakable CUDA Graphs for token buckets: %s (%d layers, hybrid=%s)",
      self.capture_tokens,
      self.num_layers,
      self.is_hybrid,
    )
    self.graph_pool = torch.cuda.graph_pool_handle()
    capture_stream = torch.cuda.Stream(device=self.device)
    torch.cuda.synchronize(self.device)

    # Capture largest bucket first so the shared memory pool allocates at peak size.
    for t in reversed(self.capture_tokens):
      self.graphs[t] = self._capture_bucket(t, capture_stream)

    self._captured = True
    logger.info(
      "Breakable CUDA Graph warmup complete: %d buckets × %d segments",
      len(self.graphs),
      self.num_layers + 1,
    )

  @torch.no_grad()
  def replay(self, forward_batch: ForwardBatch) -> BaseModelOutput | None:
    """Replays breakable graphs for `forward_batch`. Returns None if token count exceeds max bucket."""
    if not self.is_available():
      return None

    actual_t = int(forward_batch.input_ids.shape[0])
    bucket_t = self._find_bucket(actual_t)
    if bucket_t is None:
      return None

    # Copy actual inputs into static buffers (keep padding slice valid with zeros).
    self.input_ids_buf[:actual_t].copy_(forward_batch.input_ids, non_blocking=True)
    self.positions_buf[:actual_t].copy_(forward_batch.positions, non_blocking=True)

    segs = self.graphs[bucket_t]
    layers = self.inner.layers
    q_view = self.q_buf[:actual_t]
    k_view = self.k_buf[:actual_t]
    v_view = self.v_buf[:actual_t]
    a_view = self.attn_out_buf[:actual_t]

    # Segment 0: embedding + layer 0 pre-break
    segs[0].replay()

    if not self.is_hybrid:
      for l in range(self.num_layers):
        attn_out = layers[l].self_attn.attn(q_view, k_view, v_view, forward_batch)
        a_view.copy_(attn_out)
        segs[l + 1].replay()
    else:
      gdn_f_view = self.gdn_fused_buf[:actual_t]
      gdn_o_view = self.gdn_out_buf[:actual_t]
      for l in range(self.num_layers):
        layer = layers[l]
        if layer.layer_type == "full_attention":
          attn_out = layer.self_attn.attn(q_view, k_view, v_view, forward_batch)
          a_view.copy_(attn_out)
        else:
          gdn_out = layer.linear_attn.forward_prefill_core(gdn_f_view, forward_batch)
          gdn_o_view.copy_(gdn_out)
        segs[l + 1].replay()

    hidden_states = self.hidden_buf[:actual_t]
    hidden_states_for_logits = hidden_states
    if forward_batch.forward_mode.is_extend():
      static_last_idx = getattr(forward_batch, "last_token_indices", None)
      extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None) or []
      if static_last_idx is not None:
        hidden_states_for_logits = hidden_states.index_select(0, static_last_idx)
      elif extend_lens:
        last_indices = []
        cumsum = 0
        for length in extend_lens:
          last_indices.append(cumsum + int(length) - 1)
          cumsum += int(length)
        idx_t = torch.tensor(last_indices, device=self.device, dtype=torch.int64)
        hidden_states_for_logits = hidden_states.index_select(0, idx_t)
      forward_batch.logits_are_selected = True

    logits = self.model.lm_head(hidden_states_for_logits)
    self.replay_count += 1
    return BaseModelOutput(logits=logits, hidden_states=None)
