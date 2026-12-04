"""TokenSpeed-style stateless Qwen3.5 hybrid model (Gated DeltaNet + Full Attention).

Every layer's state lives in the unified `CacheArena` (zero per-request Python state dict,
zero separate StatePool):
  - `full_attention` layers -> `AttentionImpl(layer_id=...)` -> `FlashInferBackend` -> `CacheArena` group 0 (AttnKind.Full)
  - `linear_attention` layers -> `CacheArena.get_state_buffers(layer_id)` indexed by C++ scheduler
    `block_tables[1]` (AttnKind.MambaState), sharing LCM parent blocks with group 0!
"""

from __future__ import annotations

import glob
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from miniinfer.config.model.qwen3_5 import Qwen35Config
from miniinfer.layers import AttentionImpl, LMHead, VocabEmbedding
from miniinfer.layers.linear import linear
from miniinfer.loader.weight import WeightLoaderMixin
from miniinfer.scheduler.scheduler_batch import ForwardBatch

from .base import BaseModelOutput

_TEXT_TOWER_PREFIXES = ("model.language_model.", "language_model.", "model.", "")

_FLA_OPS: tuple | bool | None = None


def _fla_ops() -> tuple | None:
  global _FLA_OPS
  if _FLA_OPS is None:
    if os.environ.get("MINIINFER_HYBRID_FLA", "1").strip().lower() in ("0", "false", "off", "no"):
      _FLA_OPS = False
    else:
      try:
        from fla.modules import FusedRMSNormGated
        from fla.ops.gated_delta_rule import (
          chunk_gated_delta_rule,
          fused_recurrent_gated_delta_rule,
        )

        _FLA_OPS = (fused_recurrent_gated_delta_rule, FusedRMSNormGated, chunk_gated_delta_rule)
      except Exception:  # pragma: no cover
        _FLA_OPS = False
  return None if _FLA_OPS is False else _FLA_OPS


def load_qwen35_text_state_dict(model_path: str) -> dict[str, torch.Tensor]:
  import safetensors

  files = sorted(glob.glob(f"{model_path}/*.safetensors"))
  if not files:
    raise RuntimeError(f"Cannot find any *.safetensors weights under {model_path!r}")
  raw: dict[str, torch.Tensor] = {}
  for st_file in files:
    with safetensors.safe_open(st_file, framework="pt", device="cpu") as f:
      for name in f.keys():  # noqa: SIM118
        if name.startswith(("model.visual.", "visual.", "mtp.")):
          continue
        raw[name] = f.get_tensor(name)

  prefix = ""
  for candidate in _TEXT_TOWER_PREFIXES:
    if any(k.startswith(candidate + "layers.") for k in raw):
      prefix = candidate
      break

  out: dict[str, torch.Tensor] = {}
  for name, tensor in raw.items():
    if not name.startswith(prefix):
      continue
    stripped = name[len(prefix) :]
    if stripped.startswith(("visual.", "mtp.")):
      continue
    out[stripped] = tensor
  return out


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
  return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  half = x.shape[-1] // 2
  return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _causal_conv1d_step(
  x: torch.Tensor, conv_state: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
  """Depthwise causal conv on `x: [B, C, L]` with `conv_state: [B, C, K]`, returns `(silu_out, new_state)`."""
  kernel = weight.shape[-1]
  # conv_state holds the last `kernel` raw pre-conv inputs (left-zero-padded when cold).
  # New window needs the last `kernel - 1` old inputs prepended to `x`.
  prefix = conv_state[:, :, -(kernel - 1) :] if kernel > 1 else x[:, :, :0]
  window = torch.cat([prefix, x], dim=-1)  # [B, C, K-1+L]
  new_state = window[:, :, -kernel:]
  if new_state.shape[-1] < kernel:
    new_state = F.pad(new_state, (kernel - new_state.shape[-1], 0))
  taps = window.float().unfold(-1, kernel, 1)  # [B, C, L, K]
  w = weight.reshape(1, -1, 1, kernel).float()
  out = F.silu((taps * w).sum(-1)).to(x.dtype)
  return out, new_state.to(conv_state.dtype)


@triton.jit
def _gdn_conv1d_decode_arena_kernel(
  x_ptr,
  conv_ptr,
  w_ptr,
  out_ptr,
  src_slots_ptr,
  dst_slots_ptr,
  x_stride_b,
  out_stride_b,
  conv_stride_slot,
  conv_stride_c,
  C: tl.constexpr,
  BLOCK_C: tl.constexpr,
):
  """In-place depthwise causal conv1d (K=4) + SiLU directly on CacheArena strided conv_buf."""
  b = tl.program_id(0)
  cb = tl.program_id(1)
  c_offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
  mask = c_offs < C

  src = tl.load(src_slots_ptr + b).to(tl.int64)
  dst = tl.load(dst_slots_ptr + b).to(tl.int64)

  src_base = src * conv_stride_slot + c_offs * conv_stride_c
  c1 = tl.load(conv_ptr + src_base + 1, mask=mask, other=0.0).to(tl.float32)
  c2 = tl.load(conv_ptr + src_base + 2, mask=mask, other=0.0).to(tl.float32)
  c3 = tl.load(conv_ptr + src_base + 3, mask=mask, other=0.0).to(tl.float32)
  x0 = tl.load(x_ptr + b * x_stride_b + c_offs, mask=mask, other=0.0).to(tl.float32)

  w_base = c_offs * 4
  w0 = tl.load(w_ptr + w_base + 0, mask=mask, other=0.0).to(tl.float32)
  w1 = tl.load(w_ptr + w_base + 1, mask=mask, other=0.0).to(tl.float32)
  w2 = tl.load(w_ptr + w_base + 2, mask=mask, other=0.0).to(tl.float32)
  w3 = tl.load(w_ptr + w_base + 3, mask=mask, other=0.0).to(tl.float32)

  acc = c1 * w0 + c2 * w1 + c3 * w2 + x0 * w3
  y = acc * tl.sigmoid(acc)
  tl.store(out_ptr + b * out_stride_b + c_offs, y, mask=mask)

  if dst > 0:
    dst_base = dst * conv_stride_slot + c_offs * conv_stride_c
    tl.store(conv_ptr + dst_base + 0, c1, mask=mask)
    tl.store(conv_ptr + dst_base + 1, c2, mask=mask)
    tl.store(conv_ptr + dst_base + 2, c3, mask=mask)
    tl.store(conv_ptr + dst_base + 3, x0, mask=mask)


@triton.jit
def _gdn_conv1d_varlen_prefill_arena_kernel(
  x_ptr,
  conv_ptr,
  w_ptr,
  out_ptr,
  src_slots_ptr,
  tok_in_req_ptr,
  ckpt_dst_ptr,
  x_stride_t,
  out_stride_t,
  conv_stride_slot,
  conv_stride_c,
  C: tl.constexpr,
  BLOCK_C: tl.constexpr,
):
  """Batched varlen causal conv1d (K=4) + SiLU + checkpoint state write directly on CacheArena."""
  t = tl.program_id(0)
  cb = tl.program_id(1)
  c_offs = cb * BLOCK_C + tl.arange(0, BLOCK_C)
  mask = c_offs < C

  t0 = tl.load(tok_in_req_ptr + t).to(tl.int64)
  src = tl.load(src_slots_ptr + t).to(tl.int64)
  dst = tl.load(ckpt_dst_ptr + t).to(tl.int64)

  src_base = src * conv_stride_slot + c_offs * conv_stride_c
  x3 = tl.load(x_ptr + t * x_stride_t + c_offs, mask=mask, other=0.0).to(tl.float32)

  if t0 >= 1:
    x2 = tl.load(x_ptr + (t - 1) * x_stride_t + c_offs, mask=mask, other=0.0).to(tl.float32)
  else:
    x2 = tl.load(conv_ptr + src_base + 3, mask=mask, other=0.0).to(tl.float32)

  if t0 >= 2:
    x1 = tl.load(x_ptr + (t - 2) * x_stride_t + c_offs, mask=mask, other=0.0).to(tl.float32)
  else:
    x1 = tl.load(conv_ptr + src_base + (2 + t0), mask=mask, other=0.0).to(tl.float32)

  if t0 >= 3:
    x0 = tl.load(x_ptr + (t - 3) * x_stride_t + c_offs, mask=mask, other=0.0).to(tl.float32)
  else:
    x0 = tl.load(conv_ptr + src_base + (1 + t0), mask=mask, other=0.0).to(tl.float32)

  w_base = c_offs * 4
  w0 = tl.load(w_ptr + w_base + 0, mask=mask, other=0.0).to(tl.float32)
  w1 = tl.load(w_ptr + w_base + 1, mask=mask, other=0.0).to(tl.float32)
  w2 = tl.load(w_ptr + w_base + 2, mask=mask, other=0.0).to(tl.float32)
  w3 = tl.load(w_ptr + w_base + 3, mask=mask, other=0.0).to(tl.float32)

  acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
  y = acc * tl.sigmoid(acc)
  tl.store(out_ptr + t * out_stride_t + c_offs, y, mask=mask)

  if dst > 0:
    dst_base = dst * conv_stride_slot + c_offs * conv_stride_c
    tl.store(conv_ptr + dst_base + 0, x0, mask=mask)
    tl.store(conv_ptr + dst_base + 1, x1, mask=mask)
    tl.store(conv_ptr + dst_base + 2, x2, mask=mask)
    tl.store(conv_ptr + dst_base + 3, x3, mask=mask)


@triton.jit
def _gdn_recurrent_decode_arena_kernel(
  qkv_ptr,
  b_raw_ptr,
  a_raw_ptr,
  a_log_ptr,
  dt_bias_ptr,
  rec_ptr,
  src_slots_ptr,
  dst_slots_ptr,
  out_ptr,
  qkv_stride_b,
  ba_stride_b,
  rec_stride_slot,
  rec_stride_h,
  rec_stride_k,
  out_stride_b,
  out_stride_h,
  KEY_DIM: tl.constexpr,
  DK: tl.constexpr,
  DV: tl.constexpr,
  RATIO: tl.constexpr,
  BLOCK_V: tl.constexpr,
):
  """Fused in-place Gated DeltaNet decode directly on CacheArena strided rec_buf (zero memcpy)."""
  b = tl.program_id(0)
  h = tl.program_id(1)
  vb = tl.program_id(2)

  hk = h // RATIO
  k_offs = tl.arange(0, DK)
  v_offs = vb * BLOCK_V + tl.arange(0, BLOCK_V)
  v_mask = v_offs < DV

  q_base = b * qkv_stride_b + hk * DK
  k_base = b * qkv_stride_b + KEY_DIM + hk * DK
  v_base = b * qkv_stride_b + 2 * KEY_DIM + h * DV

  q = tl.load(qkv_ptr + q_base + k_offs).to(tl.float32)
  k = tl.load(qkv_ptr + k_base + k_offs).to(tl.float32)
  v = tl.load(qkv_ptr + v_base + v_offs, mask=v_mask, other=0.0).to(tl.float32)

  q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (DK**-0.5)
  k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)

  b_val = tl.load(b_raw_ptr + b * ba_stride_b + h).to(tl.float32)
  a_val = tl.load(a_raw_ptr + b * ba_stride_b + h).to(tl.float32)
  a_log = tl.load(a_log_ptr + h).to(tl.float32)
  dt_b = tl.load(dt_bias_ptr + h).to(tl.float32)

  beta = tl.sigmoid(b_val)
  sp_in = a_val + dt_b
  sp = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
  decay = tl.exp(-tl.exp(a_log) * sp)

  src = tl.load(src_slots_ptr + b).to(tl.int64)
  dst = tl.load(dst_slots_ptr + b).to(tl.int64)

  s_src_ptrs = (
    rec_ptr
    + src * rec_stride_slot
    + h * rec_stride_h
    + k_offs[:, None] * rec_stride_k
    + v_offs[None, :]
  )
  S = tl.load(s_src_ptrs, mask=v_mask[None, :], other=0.0).to(tl.float32)

  S = S * decay
  kv_mem = tl.sum(S * k[:, None], axis=0)
  delta = (v - kv_mem) * beta
  S = S + k[:, None] * delta[None, :]
  y = tl.sum(S * q[:, None], axis=0)

  tl.store(out_ptr + b * out_stride_b + h * out_stride_h + v_offs, y, mask=v_mask)
  if dst > 0:
    s_dst_ptrs = (
      rec_ptr
      + dst * rec_stride_slot
      + h * rec_stride_h
      + k_offs[:, None] * rec_stride_k
      + v_offs[None, :]
    )
    tl.store(s_dst_ptrs, S, mask=v_mask[None, :])


def _torch_recurrent_gdn(
  q: torch.Tensor,
  k: torch.Tensor,
  v: torch.Tensor,
  g: torch.Tensor,
  beta: torch.Tensor,
  state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Exact HF reference recurrent Gated DeltaNet (`[B, T, Hv, Dk/Dv]`, `state: [B, Hv, Dk, Dv]` fp32)."""
  dtype = q.dtype
  q = _l2norm(q, dim=-1).transpose(1, 2).float() * (q.shape[-1] ** -0.5)
  k = _l2norm(k, dim=-1).transpose(1, 2).float()
  v = v.transpose(1, 2).float()
  g = g.transpose(1, 2).float()
  beta = beta.transpose(1, 2).float()
  S = state.float().clone()
  B, H, T, Dv = v.shape
  out = torch.empty((B, H, T, Dv), dtype=torch.float32, device=q.device)
  for t in range(T):
    qt = q[:, :, t]  # [B, H, Dk]
    kt = k[:, :, t]
    vt = v[:, :, t]  # [B, H, Dv]
    gt = g[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
    bt = beta[:, :, t].unsqueeze(-1)
    S = S * gt
    kv_mem = (S * kt.unsqueeze(-1)).sum(dim=-2)  # [B, H, Dv]
    delta = (vt - kv_mem) * bt
    S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
    out[:, :, t] = (S * qt.unsqueeze(-1)).sum(dim=-2)
  return out.transpose(1, 2).contiguous().to(dtype), S


class Qwen35RMSNorm(nn.Module, WeightLoaderMixin):
  """Zero-centered RMSNorm: `(x * rsqrt(mean(x^2)+eps)) * (1 + w)`."""

  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.eps = eps
    self.weight = nn.Parameter(torch.zeros(dim))

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      self.weight.copy_(self._to_device(state_dict[f"{prefix}.weight"], device, dtype))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
    return (y * (1.0 + self.weight.float())).type_as(x)


class Qwen35RMSNormGated(nn.Module, WeightLoaderMixin):
  def __init__(self, hidden_size: int, eps: float = 1e-6):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.eps = eps
    self._fla_norm = None

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      self.weight.copy_(self._to_device(state_dict[f"{prefix}.weight"], device, dtype))

  def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    ops = _fla_ops() if x.is_cuda else None
    if ops is not None and x.shape[-1] == self.weight.numel():
      if self._fla_norm is None:
        self._fla_norm = ops[1](self.weight.numel(), eps=self.eps, activation="swish").to(
          x.device, x.dtype
        )
        self._fla_norm.weight = self.weight
      shape = x.shape
      return self._fla_norm(x.reshape(-1, shape[-1]), gate.reshape(-1, shape[-1])).reshape(shape)
    dtype = x.dtype
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
    y = self.weight * y.to(dtype)
    return (y * F.silu(gate.float())).to(dtype)


class Qwen35PartialRoPE(nn.Module):
  def __init__(self, config: Qwen35Config):
    super().__init__()
    self.rotary_dim = config.rotary_dim
    inv_freq = 1.0 / (
      config.rope_theta
      ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / self.rotary_dim)
    )
    self.register_buffer("inv_freq", inv_freq, persistent=False)

  def _apply(self, fn, recurse=True):
    inv = self.inv_freq
    super()._apply(fn, recurse=recurse)
    self.inv_freq = fn(inv).to(torch.float32)
    return self

  def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor):
    # q: [T, Hq, D], k: [T, Hkv, D], positions: [T]
    freqs = torch.outer(positions.float(), self.inv_freq.to(positions.device))
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(q.dtype).unsqueeze(1)
    sin = emb.sin().to(q.dtype).unsqueeze(1)
    rd = self.rotary_dim
    q_rot = q[..., :rd] * cos + _rotate_half(q[..., :rd]) * sin
    k_rot = k[..., :rd] * cos + _rotate_half(k[..., :rd]) * sin
    return torch.cat([q_rot, q[..., rd:]], dim=-1), torch.cat([k_rot, k[..., rd:]], dim=-1)


class Qwen35Attention(nn.Module, WeightLoaderMixin):
  def __init__(self, config: Qwen35Config, layer_id: int):
    super().__init__()
    self.layer_id = layer_id
    self.num_heads = config.num_attention_heads
    self.num_kv_heads = config.num_key_value_heads
    self.head_dim = config.head_dim
    self.scaling = self.head_dim**-0.5

    self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
    self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
    self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
    self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
    self.q_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.k_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.rope = Qwen35PartialRoPE(config)
    self.attn = AttentionImpl(
      self.num_heads,
      self.head_dim,
      self.scaling,
      num_kv_heads=self.num_kv_heads,
      layer_id=layer_id,
    )

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      self.q_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.q_proj.weight"], device, dtype)
      )
      self.k_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.k_proj.weight"], device, dtype)
      )
      self.v_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.v_proj.weight"], device, dtype)
      )
      self.o_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.o_proj.weight"], device, dtype)
      )
    self.q_norm.load_weights(state_dict, f"{prefix}.q_norm", device, dtype)
    self.k_norm.load_weights(state_dict, f"{prefix}.k_norm", device, dtype)

  def forward(
    self, positions: torch.Tensor, hidden_states: torch.Tensor, forward_batch: ForwardBatch
  ):
    t = hidden_states.shape[0]
    q_gate = linear(hidden_states, self.q_proj.weight, kind="qkv").view(
      t, self.num_heads, 2 * self.head_dim
    )
    q, gate = torch.chunk(q_gate, 2, dim=-1)
    k = linear(hidden_states, self.k_proj.weight, kind="qkv").view(
      t, self.num_kv_heads, self.head_dim
    )
    v = linear(hidden_states, self.v_proj.weight, kind="qkv").view(
      t, self.num_kv_heads, self.head_dim
    )

    q = self.q_norm(q)
    k = self.k_norm(k)
    q, k = self.rope(positions, q, k)

    attn_out = self.attn(q.reshape(t, -1), k.reshape(t, -1), v.reshape(t, -1), forward_batch)
    attn_out = attn_out * torch.sigmoid(gate.reshape(t, -1))
    return linear(attn_out, self.o_proj.weight, kind="dense")


class Qwen35GatedDeltaNet(nn.Module, WeightLoaderMixin):
  """Stateless Gated DeltaNet reading/writing `(conv, recurrent)` directly in `CacheArena`."""

  def __init__(self, config: Qwen35Config, layer_id: int):
    super().__init__()
    self.layer_id = layer_id
    self.num_v_heads = config.linear_num_value_heads
    self.num_k_heads = config.linear_num_key_heads
    self.head_k_dim = config.linear_key_head_dim
    self.head_v_dim = config.linear_value_head_dim
    self.key_dim = self.head_k_dim * self.num_k_heads
    self.value_dim = self.head_v_dim * self.num_v_heads
    self.conv_kernel_size = config.linear_conv_kernel_dim
    self.conv_dim = self.key_dim * 2 + self.value_dim
    self.ratio = self.num_v_heads // self.num_k_heads

    self.in_proj_fused = nn.Linear(
      config.hidden_size, self.conv_dim + self.value_dim + 2 * self.num_v_heads, bias=False
    )
    self._splits = [self.conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads]
    self.conv1d_weight = nn.Parameter(torch.empty(self.conv_dim, 1, self.conv_kernel_size))
    self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
    self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))
    self.norm = Qwen35RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
    self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      fused = self.in_proj_fused.weight
      off = 0
      for name, width in zip(("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"), self._splits):
        fused[off : off + width].copy_(
          self._to_device(state_dict[f"{prefix}.{name}.weight"], device, dtype)
        )
        off += width
      self.out_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.out_proj.weight"], device, dtype)
      )
      self.A_log.copy_(self._to_device(state_dict[f"{prefix}.A_log"], device, dtype))
      self.dt_bias.copy_(self._to_device(state_dict[f"{prefix}.dt_bias"], device, dtype))
      self.conv1d_weight.copy_(
        self._to_device(state_dict[f"{prefix}.conv1d.weight"], device, dtype)
      )
    self.norm.load_weights(state_dict, f"{prefix}.norm", device, dtype)

  def _run_rule(self, qkv_conv, b_raw, a_raw, state):
    q, k, v = torch.split(qkv_conv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    B, T, _ = q.shape
    q = q.reshape(B, T, self.num_k_heads, self.head_k_dim)
    k = k.reshape(B, T, self.num_k_heads, self.head_k_dim)
    v = v.reshape(B, T, self.num_v_heads, self.head_v_dim)
    if self.ratio > 1:
      q = q.repeat_interleave(self.ratio, dim=2)
      k = k.repeat_interleave(self.ratio, dim=2)
    beta = torch.sigmoid(b_raw.float())
    g = -self.A_log.float().exp() * F.softplus(a_raw.float() + self.dt_bias.float())

    ops = _fla_ops() if q.is_cuda else None
    if ops is not None:
      fused_rec, _, chunk_rule = ops
      if T == 1:
        y, new_s = fused_rec(
          q,
          k,
          v,
          g=g,
          beta=beta,
          initial_state=state.float(),
          output_final_state=True,
          use_qk_l2norm_in_kernel=True,
        )
        return y.to(q.dtype), new_s
      y, new_s = chunk_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=state.float(),
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
      )
      return y.to(q.dtype), new_s
    return _torch_recurrent_gdn(q, k, v, g, beta, state)

  def _decode_step_arena(
    self,
    qkv: torch.Tensor,
    b_raw: torch.Tensor,
    a_raw: torch.Tensor,
    conv_buf: torch.Tensor,
    rec_buf: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
  ) -> torch.Tensor:
    """Zero-copy in-place Triton decode directly on CacheArena strided views (CUDA-Graph safe)."""
    B = qkv.shape[0]
    qkv_conv = torch.empty_like(qkv)
    _gdn_conv1d_decode_arena_kernel[(B, triton.cdiv(self.conv_dim, 256))](
      qkv,
      conv_buf,
      self.conv1d_weight,
      qkv_conv,
      src_slots,
      dst_slots,
      qkv.stride(0),
      qkv_conv.stride(0),
      conv_buf.stride(0),
      conv_buf.stride(1),
      C=self.conv_dim,
      BLOCK_C=256,
    )
    y = torch.empty((B, self.num_v_heads, self.head_v_dim), dtype=qkv.dtype, device=qkv.device)
    block_v = 32
    _gdn_recurrent_decode_arena_kernel[
      (B, self.num_v_heads, triton.cdiv(self.head_v_dim, block_v))
    ](
      qkv_conv,
      b_raw,
      a_raw,
      self.A_log,
      self.dt_bias,
      rec_buf,
      src_slots,
      dst_slots,
      y,
      qkv_conv.stride(0),
      b_raw.stride(0),
      rec_buf.stride(0),
      rec_buf.stride(1),
      rec_buf.stride(2),
      y.stride(0),
      y.stride(1),
      KEY_DIM=self.key_dim,
      DK=self.head_k_dim,
      DV=self.head_v_dim,
      RATIO=self.ratio,
      BLOCK_V=block_v,
    )
    return y

  def forward_prefill_core(self, fused: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
    """Variable-length conv1d + GDN recurrence + gated norm on `fused` (`[T, fused_dim]`), returns `[T, value_dim]`."""
    arena = forward_batch.attn_backend.kv_cache_mgr
    conv_buf, rec_buf = arena.get_state_buffers(self.layer_id)
    qkv_all, z_all, b_all, a_all = torch.split(fused, self._splits, dim=-1)

    plan_items = forward_batch.state_prefill_plans
    T = fused.shape[0]

    # Fast path for single 1-token prefix-cached extend: uses the exact same in-place Triton
    # kernel as decode so Turn 2 continuation is bit-for-bit identical to Turn 1 decode.
    if (
      T == 1
      and len(plan_items) == 1
      and len(plan_items[0][1]) == 1
      and fused.is_cuda
      and self.conv_kernel_size == 4
    ):
      src_slot, checkpoints, _ = plan_items[0]
      dst_slot = checkpoints[0][1]
      src_t = torch.tensor([src_slot], dtype=torch.int64, device=fused.device)
      dst_t = torch.tensor([dst_slot], dtype=torch.int64, device=fused.device)
      y_r = self._decode_step_arena(qkv_all, b_all, a_all, conv_buf, rec_buf, src_t, dst_t)
      y_r = self.norm(y_r, z_all.reshape(1, self.num_v_heads, self.head_v_dim))
      return y_r.reshape(1, self.value_dim)

    # Batched varlen GPU prefill: 1 Triton conv1d+checkpoint launch + wave-batched FLA chunk_gated_delta_rule.
    varlen = getattr(forward_batch, "state_prefill_varlen", None)
    ops = _fla_ops() if fused.is_cuda else None
    if varlen is not None and ops is not None and self.conv_kernel_size == 4:
      _, _, chunk_rule = ops
      qkv_conv = torch.empty_like(qkv_all)
      _gdn_conv1d_varlen_prefill_arena_kernel[(T, triton.cdiv(self.conv_dim, 256))](
        qkv_all,
        conv_buf,
        self.conv1d_weight,
        qkv_conv,
        varlen["conv_src_slots"],
        varlen["conv_tok_in_req"],
        varlen["conv_ckpt_dst"],
        qkv_all.stride(0),
        qkv_conv.stride(0),
        conv_buf.stride(0),
        conv_buf.stride(1),
        C=self.conv_dim,
        BLOCK_C=256,
      )
      q, k, v = torch.split(qkv_conv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
      q = q.reshape(1, T, self.num_k_heads, self.head_k_dim)
      k = k.reshape(1, T, self.num_k_heads, self.head_k_dim)
      v = v.reshape(1, T, self.num_v_heads, self.head_v_dim)
      beta = torch.sigmoid(b_all.float()).unsqueeze(0)
      g = (-self.A_log.float().exp() * F.softplus(a_all.float() + self.dt_bias.float())).unsqueeze(
        0
      )

      # Sentinel slot 0 in CacheArena is permanently zero, so index_select handles cold & warm uniformly.
      cur_rec = rec_buf.index_select(0, varlen["init_src_slots"]).float()  # [N, Hv, Dk, Dv]
      waves = varlen["waves"]
      if len(waves) == 1:
        w = waves[0]
        y_w, s_out = chunk_rule(
          q,
          k,
          v,
          g=g,
          beta=beta,
          initial_state=cur_rec,
          output_final_state=True,
          use_qk_l2norm_in_kernel=True,
          cu_seqlens=w["cu_seqlens_gpu"],
          cu_seqlens_cpu=w["cu_seqlens_cpu"],
        )
        if w["valid_dst_slots"].numel() > 0:
          rec_buf.index_copy_(
            0, w["valid_dst_slots"], s_out.index_select(0, w["valid_dst_pos"]).to(rec_buf.dtype)
          )
        y_all = y_w.squeeze(0).to(fused.dtype)
      else:
        y_all = torch.empty(
          (T, self.num_v_heads, self.head_v_dim), dtype=fused.dtype, device=fused.device
        )
        for w in waves:
          g_idx = w["gather_idx"]
          active_idx = w["active_idx"]
          s_in = cur_rec if active_idx is None else cur_rec.index_select(0, active_idx)
          y_w, s_out = chunk_rule(
            q[:, g_idx],
            k[:, g_idx],
            v[:, g_idx],
            g=g[:, g_idx],
            beta=beta[:, g_idx],
            initial_state=s_in,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=w["cu_seqlens_gpu"],
            cu_seqlens_cpu=w["cu_seqlens_cpu"],
          )
          y_all.index_copy_(0, g_idx, y_w.squeeze(0).to(fused.dtype))
          if active_idx is None:
            cur_rec = s_out
          else:
            cur_rec.index_copy_(0, active_idx, s_out)
          if w["valid_dst_slots"].numel() > 0:
            rec_buf.index_copy_(
              0, w["valid_dst_slots"], s_out.index_select(0, w["valid_dst_pos"]).to(rec_buf.dtype)
            )

      y_all = self.norm(y_all, z_all.reshape(T, self.num_v_heads, self.head_v_dim))
      return y_all.reshape(T, self.value_dim)

    outputs = []
    offset = 0
    for item in plan_items:
      src_slot, checkpoints, extend_len = item
      qkv_r = qkv_all[offset : offset + extend_len]
      z_r = z_all[offset : offset + extend_len]
      b_r = b_all[offset : offset + extend_len]
      a_r = a_all[offset : offset + extend_len]
      offset += extend_len

      if src_slot > 0:
        cur_conv = conv_buf[src_slot].unsqueeze(0)
        cur_rec = rec_buf[src_slot].unsqueeze(0)
      else:
        cur_conv = torch.zeros(
          (1, self.conv_dim, self.conv_kernel_size), dtype=conv_buf.dtype, device=fused.device
        )
        cur_rec = torch.zeros(
          (1, self.num_v_heads, self.head_k_dim, self.head_v_dim),
          dtype=rec_buf.dtype,
          device=fused.device,
        )

      seg_start = 0
      req_outs = []
      for seg_end, dst_slot in checkpoints:
        seg_qkv = qkv_r[seg_start:seg_end].transpose(0, 1).unsqueeze(0)  # [1, C, seg_len]
        seg_b = b_r[seg_start:seg_end].unsqueeze(0)
        seg_a = a_r[seg_start:seg_end].unsqueeze(0)
        seg_conv, cur_conv = _causal_conv1d_step(seg_qkv, cur_conv, self.conv1d_weight)
        y_seg, cur_rec = self._run_rule(seg_conv.transpose(1, 2), seg_b, seg_a, cur_rec)
        if dst_slot > 0:
          conv_buf[dst_slot].copy_(cur_conv[0])
          rec_buf[dst_slot].copy_(cur_rec[0].to(rec_buf.dtype))
        req_outs.append(y_seg.squeeze(0))
        seg_start = seg_end

      y_r = torch.cat(req_outs, dim=0)  # [extend_len, Hv, Dv]
      y_r = self.norm(y_r, z_r.reshape(extend_len, self.num_v_heads, self.head_v_dim))
      outputs.append(y_r.reshape(extend_len, self.value_dim))
    return torch.cat(outputs, dim=0)

  def forward(self, hidden_states: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
    fused = linear(hidden_states, self.in_proj_fused.weight, kind="dense")
    if forward_batch.forward_mode.is_decode():
      arena = forward_batch.attn_backend.kv_cache_mgr
      conv_buf, rec_buf = arena.get_state_buffers(self.layer_id)
      qkv_all, z_all, b_all, a_all = torch.split(fused, self._splits, dim=-1)
      src_slots: torch.Tensor = forward_batch.state_src_slots  # [B] int64
      dst_slots: torch.Tensor = forward_batch.state_dst_slots  # [B] int64
      B = hidden_states.shape[0]
      if hidden_states.is_cuda and self.conv_kernel_size == 4:
        y = self._decode_step_arena(qkv_all, b_all, a_all, conv_buf, rec_buf, src_slots, dst_slots)
        y = self.norm(y, z_all.reshape(B, self.num_v_heads, self.head_v_dim))
        return linear(y.reshape(B, self.value_dim), self.out_proj.weight, kind="dense")

      conv_in = conv_buf.index_select(0, src_slots)  # [B, C, K]
      rec_in = rec_buf.index_select(0, src_slots)  # [B, Hv, Dk, Dv]
      qkv_conv, new_conv = _causal_conv1d_step(qkv_all.unsqueeze(-1), conv_in, self.conv1d_weight)
      y, new_rec = self._run_rule(
        qkv_conv.transpose(1, 2), b_all.unsqueeze(1), a_all.unsqueeze(1), rec_in
      )
      conv_buf.index_copy_(0, dst_slots, new_conv)
      rec_buf.index_copy_(0, dst_slots, new_rec.to(rec_buf.dtype))
      y = self.norm(y.squeeze(1), z_all.reshape(B, self.num_v_heads, self.head_v_dim))
      return linear(y.reshape(B, self.value_dim), self.out_proj.weight, kind="dense")

    y = self.forward_prefill_core(fused, forward_batch)
    return linear(y, self.out_proj.weight, kind="dense")


class Qwen35MLP(nn.Module, WeightLoaderMixin):
  def __init__(self, config: Qwen35Config):
    super().__init__()
    self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
    self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
    self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      self.gate_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.gate_proj.weight"], device, dtype)
      )
      self.up_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.up_proj.weight"], device, dtype)
      )
      self.down_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.down_proj.weight"], device, dtype)
      )

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    gate = linear(x, self.gate_proj.weight, kind="dense")
    up = linear(x, self.up_proj.weight, kind="dense")
    return linear(F.silu(gate) * up, self.down_proj.weight, kind="dense")


class Qwen35DecoderLayer(nn.Module, WeightLoaderMixin):
  def __init__(self, config: Qwen35Config, layer_id: int):
    super().__init__()
    self.layer_type = config.layer_types[layer_id]
    self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    if self.layer_type == "full_attention":
      self.self_attn = Qwen35Attention(config, layer_id=layer_id)
    else:
      self.linear_attn = Qwen35GatedDeltaNet(config, layer_id=layer_id)
    self.mlp = Qwen35MLP(config)

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    self.input_layernorm.load_weights(state_dict, f"{prefix}.input_layernorm", device, dtype)
    self.post_attention_layernorm.load_weights(
      state_dict, f"{prefix}.post_attention_layernorm", device, dtype
    )
    if self.layer_type == "full_attention":
      self.self_attn.load_weights(state_dict, f"{prefix}.self_attn", device, dtype)
    else:
      self.linear_attn.load_weights(state_dict, f"{prefix}.linear_attn", device, dtype)
    self.mlp.load_weights(state_dict, f"{prefix}.mlp", device, dtype)

  def forward(
    self, positions: torch.Tensor, hidden_states: torch.Tensor, forward_batch: ForwardBatch
  ):
    residual = hidden_states
    x = self.input_layernorm(hidden_states)
    if self.layer_type == "full_attention":
      x = self.self_attn(positions, x, forward_batch)
    else:
      x = self.linear_attn(x, forward_batch)
    hidden_states = residual + x
    residual = hidden_states
    hidden_states = residual + self.mlp(self.post_attention_layernorm(hidden_states))
    return hidden_states


class Qwen35ForCausalLM(nn.Module, WeightLoaderMixin):
  """Stateless Qwen3.5 text tower wired directly to `CacheArena` + C++20 Scheduler."""

  needs_raw_text_weights = True

  def __init__(
    self,
    config: Qwen35Config,
    device: str | torch.device = "cuda",
    precision: torch.dtype = torch.bfloat16,
  ):
    super().__init__()
    self.config = config
    self.device = torch.device(device)
    self.precision = precision
    self.embedding = VocabEmbedding(config.vocab_size, config.hidden_size).to(device)
    self.layers = nn.ModuleList(
      [
        Qwen35DecoderLayer(config, layer_id=i).to(device).to(precision)
        for i in range(config.num_hidden_layers)
      ]
    )
    self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device).to(precision)
    self.lm_head = LMHead(config.vocab_size, config.hidden_size).to(device)

  def load_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
    self.embedding.load_weights(state_dict, "embed_tokens", self.device, self.precision)
    for i, layer in enumerate(self.layers):
      layer.load_weights(state_dict, f"layers.{i}", self.device, self.precision)
    self.norm.load_weights(state_dict, "norm", self.device, self.precision)
    lm_key = "lm_head" if "lm_head.weight" in state_dict else "embed_tokens"
    self.lm_head.load_weights(state_dict, lm_key, self.device, self.precision)

  @torch.no_grad()
  def forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch: ForwardBatch,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    hidden = self.embedding(input_ids).to(self.precision)
    for layer in self.layers:
      hidden = layer(positions, hidden, forward_batch)
    hidden = self.norm(hidden)

    if forward_batch.forward_mode.is_extend():
      idx = getattr(forward_batch, "last_token_indices", None)
      if idx is not None:
        hidden = hidden.index_select(0, idx)
      else:
        extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None) or []
        last_idx, acc = [], 0
        for length in extend_lens:
          last_idx.append(acc + int(length) - 1)
          acc += int(length)
        hidden = hidden.index_select(
          0, torch.tensor(last_idx, device=hidden.device, dtype=torch.int64)
        )
      forward_batch.logits_are_selected = True

    logits = self.lm_head(hidden)
    return BaseModelOutput(logits=logits, hidden_states=None)
