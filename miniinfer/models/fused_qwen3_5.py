"""Qwen3.5 文本塔参考实现（hybrid: gated DeltaNet + full attention）。

逐层 ``layer_types`` 决定 mixer:
- ``linear_attention``: gated DeltaNet，depthwise causal conv(4) + delta rule
  （prefill 走 chunked，decode 走 recurrent），最后过 gated RMSNorm。
- ``full_attention``: GQA + partial RoPE + 输出 gate（``sigmoid``，作用在 o_proj 之前）。

要点（严格对齐 HF ``transformers/models/qwen3_5/modeling_qwen3_5.py``）:
1. RMSNorm 是 zero-centered 的: ``(x.float()*rsqrt(mean(x^2)+eps)) * (1 + w.float())``，
   而 gated norm（``out_norm``）用普通 ``w``，再乘 ``silu(gate)``。
2. ``in_proj_qkv`` 输出为 ``[q(key_dim) | k(key_dim) | v(value_dim)]`` 拼接，
   conv1d 只作用在这一路；``z/a/b`` 不参与卷积。
3. ``g = -exp(A_log) * softplus(a + dt_bias)`` 全程 fp32；delta rule 的 recurrent
   state 也是 fp32。
4. q_proj 输出按 **每头交错** 拆成 ``[q(head_dim) | gate(head_dim)]``。
5. partial RoPE: ``head_dim`` 里只有前 ``partial_rotary_factor*head_dim`` 维旋转；
   文本场景 mrope 退化（三行 position 相同），实现仍保留 interleaved-mrope 的取法。

本文件有两个入口：
- ``Qwen35ForCausalLM``：参考实现 + HF 对拍，自管全部状态（``cache``）。
- ``Qwen35ForCausalLMWithState``：引擎包装。full-attention 层走引擎 paged KV
  （``AttentionImpl`` + attention backend），linear-attention 层的 conv/recurrent
  状态按请求维护；前缀复用需要「页命中 ∧ 状态快照」，见
  ``docs/混合模型_KV与递归状态共存的缓存设计.md``。
"""

import glob
import itertools
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from miniinfer.config.model.qwen3_5 import Qwen35Config
from miniinfer.layers import AttentionImpl, LMHead, VocabEmbedding
from miniinfer.layers.linear import linear, quantize_weight_in_place_
from miniinfer.loader.weight import WeightLoaderMixin
from miniinfer.utils.profiler_utils import stage

from .base import BaseModelOutput

_TEXT_TOWER_PREFIXES = ("model.language_model.", "language_model.", "model.", "")


def _proj(x: torch.Tensor, module: nn.Module, kind: str | None = None) -> torch.Tensor:
  """线性层入口：兼容 fp16 权重与「加载时量化」的 int8 权重（带 ``weight_scale``）。"""
  return linear(x, module.weight, kind=kind, weight_scale=getattr(module, "weight_scale", None))


#: GDN（线性注意力）recurrent 状态的存储精度：``auto``/``fp32`` 保持 fp32，
#: ``fp16``/``bf16`` 省一半状态显存，``fp8`` 再省一半。状态每步都要被读回、再写回，
#: 量化误差会在序列上累积——掉点程度由 GSM8K 全集实测（见性能复盘的优化 12）。
_GDN_STATE_DTYPES: dict[str, torch.dtype] = {
  "fp32": torch.float32,
  "float32": torch.float32,
  "fp16": torch.float16,
  "bf16": torch.bfloat16,
  "fp8": torch.float8_e4m3fn,
  "e4m3": torch.float8_e4m3fn,
}


def resolve_gdn_state_dtype(name: str | torch.dtype | None = None) -> torch.dtype:
  """解析 ``MINIINFER_GDN_STATE_DTYPE``（默认 ``fp32``）。"""
  if isinstance(name, torch.dtype):
    return name
  if name is None:
    name = os.environ.get("MINIINFER_GDN_STATE_DTYPE", "auto")
  key = str(name).strip().lower()
  if key in ("", "auto", "model"):
    return torch.float32
  if key not in _GDN_STATE_DTYPES:
    raise ValueError(
      f"未知 gdn_state_dtype={name!r}，可选: auto/{'/'.join(sorted(_GDN_STATE_DTYPES))}"
    )
  return _GDN_STATE_DTYPES[key]


#: `flash-linear-attention` 的融合算子（可选依赖）。Torch 参考实现里 recurrent decode 的
#: gate/beta/l2norm/state 更新是几十个逐元素 kernel，端侧 decode 完全被 launch 开销主导
#: （profile：8.8k launches/step，`delta_rule` 占 39% device 时间）；FLA 把它压成每层 1 个 kernel。
#: 语义已与 `torch_recurrent_gated_delta_rule` 对拍（bf16 噪声级）；导入失败或
#: `MINIINFER_HYBRID_FLA=0` 时自动回退。
_FLA_OPS: tuple | None | bool = None


def _fla_ops() -> tuple | None:
  """(fused_recurrent_gated_delta_rule, FusedRMSNormGated, chunk_gated_delta_rule)，不可用时 None。"""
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
      except Exception as exc:  # pragma: no cover - optional dependency
        from miniinfer.utils import get_logger

        get_logger(__name__).warning(
          "flash-linear-attention 不可用(%r)，hybrid 走 torch 参考路径", exc
        )
        _FLA_OPS = False
  return None if _FLA_OPS is False else _FLA_OPS


# ---------------------------------------------------------------------------
# HF 参考实现的数学工具（逐行对齐 modeling_qwen3_5.py）
# ---------------------------------------------------------------------------
def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
  """FLA l2norm: ``x * rsqrt(sum(x^2) + eps)``。"""
  inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
  return x * inv_norm


def rotate_half(x: torch.Tensor) -> torch.Tensor:
  x1 = x[..., : x.shape[-1] // 2]
  x2 = x[..., x.shape[-1] // 2 :]
  return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
  """partial RoPE: 只旋转最后维的前 ``cos.shape[-1]`` 维，其余原样透传。"""
  cos = cos.unsqueeze(unsqueeze_dim)
  sin = sin.unsqueeze(unsqueeze_dim)

  rotary_dim = cos.shape[-1]
  q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
  k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

  q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
  k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

  q_embed = torch.cat([q_embed, q_pass], dim=-1)
  k_embed = torch.cat([k_embed, k_pass], dim=-1)
  return q_embed, k_embed


def _store_conv_state(layer_cache, new: torch.Tensor) -> None:
  """写 conv 状态：池化时写回池行（地址不变），否则重新绑定。"""
  if layer_cache is None:
    return
  if layer_cache.pooled and layer_cache.conv_state is not None:
    layer_cache.conv_state.copy_(new)
  else:
    layer_cache.conv_state = new


def _store_recurrent_state(layer_cache, new: torch.Tensor) -> None:
  """写 recurrent 状态：池化时写回池行（地址不变），否则重新绑定。"""
  if layer_cache is None:
    return
  if layer_cache.pooled and layer_cache.recurrent_state is not None:
    layer_cache.recurrent_state.copy_(new)
  else:
    layer_cache.recurrent_state = new


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
  """GQA: 连续分组复制（q head i 使用 kv head i // n_rep）。"""
  batch, num_key_value_heads, slen, head_dim = hidden_states.shape
  if n_rep == 1:
    return hidden_states
  hidden_states = hidden_states[:, :, None, :, :].expand(
    batch, num_key_value_heads, n_rep, slen, head_dim
  )
  return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def causal_conv1d_fn(hidden_states: torch.Tensor, weight, bias=None, activation: str | None = None):
  """(b, C, S) 的 depthwise causal conv：左侧 pad ``kernel-1`` 后截断到 S。"""
  _, hidden_size, seq_len = hidden_states.shape
  padding = weight.shape[-1] - 1
  out = F.conv1d(
    hidden_states.to(weight.dtype),
    weight=weight.unsqueeze(1) if weight.dim() == 2 else weight,
    bias=bias,
    padding=padding,
    groups=hidden_size,
  )[:, :, :seq_len]
  if activation == "silu":
    out = F.silu(out)
  return out.to(hidden_states.dtype)


def causal_conv1d_update(
  hidden_states: torch.Tensor, conv_state: torch.Tensor, weight, bias=None, activation=None
):
  """decode 的 depthwise causal conv：``(b, C, s)`` 新输入 + 原地更新 ``conv_state (b, C, k-1+s)``。

  手动展开成「最近 k 个输入的内积」而不是 ``F.conv1d``：k=4、s=1 的深度可分离卷积
  在 cuDNN 里会走 NCHW general 分支，实测 ~1.8 ms/层/步（profile: conv1d 占整步 40%），
  这里退化成 2 个逐元素 kernel，fp32 累加，误差与 cuDNN 同量级。
  """
  batch, hidden_size, seq_len = hidden_states.shape
  kernel = weight.shape[-1]
  state_len = conv_state.shape[-1]

  window = torch.cat([conv_state, hidden_states], dim=-1)  # [b, C, k-1+s]
  conv_state.copy_(window[:, :, -state_len:])
  taps = window.float().unfold(-1, kernel, 1)  # [b, C, L, k]
  w = (
    weight.reshape(1, hidden_size, 1, kernel)
    if weight.dim() == 3
    else weight.reshape(1, hidden_size, 1, kernel)
  ).float()
  out = (taps * w).sum(-1)[:, :, -seq_len:]
  if bias is not None:
    out = out + bias.reshape(1, -1, 1).float()
  if activation == "silu":
    out = F.silu(out)
  return out.to(hidden_states.dtype)


def torch_chunk_gated_delta_rule(
  query,
  key,
  value,
  g,
  beta,
  chunk_size=64,
  initial_state=None,
  output_final_state=False,
  use_qk_l2norm_in_kernel=False,
):
  """HF ``torch_chunk_gated_delta_rule`` 的逐行搬移（prefill 路径）。"""
  initial_dtype = query.dtype
  if use_qk_l2norm_in_kernel:
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
  query, key, value, beta, g = [
    x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
  ]

  batch_size, num_heads, sequence_length, k_head_dim = key.shape
  v_head_dim = value.shape[-1]
  pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
  query = F.pad(query, (0, 0, 0, pad_size))
  key = F.pad(key, (0, 0, 0, pad_size))
  value = F.pad(value, (0, 0, 0, pad_size))
  beta = F.pad(beta, (0, pad_size))
  g = F.pad(g, (0, pad_size))
  total_sequence_length = sequence_length + pad_size
  scale = 1 / (query.shape[-1] ** 0.5)
  query = query * scale

  v_beta = value * beta.unsqueeze(-1)
  k_beta = key * beta.unsqueeze(-1)
  query, key, value, k_beta, v_beta = [
    x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
    for x in (query, key, value, k_beta, v_beta)
  ]
  g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
  mask = torch.triu(
    torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
  )

  g = g.cumsum(dim=-1)
  decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
  attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
  for i in range(1, chunk_size):
    row = attn[..., i, :i].clone()
    sub = attn[..., :i, :i].clone()
    attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
  attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
  value = attn @ v_beta
  k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
  last_recurrent_state = (
    torch.zeros(
      batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device
    )
    if initial_state is None
    else initial_state.to(value)
  )
  core_attn_out = torch.zeros_like(value)
  mask = torch.triu(
    torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1
  )

  for i in range(total_sequence_length // chunk_size):
    q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
    attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
    v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
    v_new = v_i - v_prime
    attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
    core_attn_out[:, :, i] = attn_inter + attn @ v_new
    last_recurrent_state = (
      last_recurrent_state * g[:, :, i, -1, None, None].exp()
      + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
    )

  if not output_final_state:
    last_recurrent_state = None
  core_attn_out = core_attn_out.reshape(
    core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
  )
  core_attn_out = core_attn_out[:, :, :sequence_length]
  core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
  return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
  query,
  key,
  value,
  g,
  beta,
  initial_state=None,
  output_final_state=False,
  use_qk_l2norm_in_kernel=False,
):
  """HF ``torch_recurrent_gated_delta_rule`` 的逐行搬移（decode 路径）。

  ``S <- exp(g)·S + k̂·(β·(v - Sᵀk̂))ᵀ``，输出用 **更新后** 的 S。
  """
  initial_dtype = query.dtype
  if use_qk_l2norm_in_kernel:
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
  query, key, value, beta, g = [
    x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
  ]

  batch_size, num_heads, sequence_length, k_head_dim = key.shape
  v_head_dim = value.shape[-1]
  scale = 1 / (query.shape[-1] ** 0.5)
  query = query * scale

  core_attn_out = torch.zeros(
    batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
  )
  last_recurrent_state = (
    torch.zeros(
      batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device
    )
    if initial_state is None
    else initial_state.to(value)
  )

  for i in range(sequence_length):
    q_t = query[:, :, i]
    k_t = key[:, :, i]
    v_t = value[:, :, i]
    g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
    beta_t = beta[:, :, i].unsqueeze(-1)

    last_recurrent_state = last_recurrent_state * g_t
    kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
    delta = (v_t - kv_mem) * beta_t
    last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
    core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

  if not output_final_state:
    last_recurrent_state = None
  core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
  return core_attn_out, last_recurrent_state


# ---------------------------------------------------------------------------
# Cache（最简结构：每个 linear 层存 conv/recurrent state，每个 full 层存 KV）
# ---------------------------------------------------------------------------
@dataclass
class Qwen35LayerCache:
  # linear_attention
  conv_state: torch.Tensor | None = None  # (b, conv_dim, kernel_size) bf16
  recurrent_state: torch.Tensor | None = None  # (b, Hv, Dk, Dv) fp32/16/8
  # full_attention
  key_cache: torch.Tensor | None = None  # (b, Hkv, L, D) bf16
  value_cache: torch.Tensor | None = None
  #: True 表示两个状态张量是 active 状态池某一行的视图：写回必须 copy_ 而不能重新绑定，
  #: 否则池化（进而 CUDA Graph）失去地址稳定性。
  pooled: bool = False


class Qwen35Cache:
  """逐层 cache。``seq_len`` 记录已经处理过的 token 数（用于推导 position_ids）。"""

  def __init__(self, config: Qwen35Config):
    self.config = config
    self.layers = [Qwen35LayerCache() for _ in range(config.num_hidden_layers)]
    self.seq_len = 0
    # 引擎模式：最近一次页边界快照（槽位 + 覆盖长度，见 StatePool）。
    self.snapshot_slot: int | None = None
    self.snapshot_len: int = 0
    #: 这条 cache 正在运行的状态的来源深度（0 = 精确）。从量化/打包快照恢复后 >0，
    #: 之后任何再捕获都必须继承它——把有损状态重新存成 FP32 不会让它变回精确。
    self.state_lineage_depth: int = 0

  def __getitem__(self, layer_id: int) -> Qwen35LayerCache:
    return self.layers[layer_id]

  def __len__(self) -> int:
    return len(self.layers)

  def has_previous_state(self) -> bool:
    return self.seq_len > 0

  def reset(self) -> None:
    for layer in self.layers:
      if layer.conv_state is not None:
        # 池化时张量是池行视图：原地清零，保持绑定（清零状态与「无状态」在数学上等价）
        layer.conv_state.zero_()
      if layer.recurrent_state is not None:
        layer.recurrent_state.zero_()
      layer.key_cache = None
      layer.value_cache = None
    self.seq_len = 0


# ---------------------------------------------------------------------------
# 权重加载
# ---------------------------------------------------------------------------
def load_qwen35_text_state_dict(model_path: str) -> dict[str, torch.Tensor]:
  """从 HF Qwen3.5 checkpoint 目录读取**文本塔**权重并去掉前缀。

  剥掉 ``model.language_model.``（多模态 ForConditionalGeneration 布局），
  同时忽略 ``model.visual.*`` / ``mtp.*`` 等与本实现无关的权重。
  """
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

  state_dict: dict[str, torch.Tensor] = {}
  for name, tensor in raw.items():
    if not name.startswith(prefix):
      continue
    stripped = name[len(prefix) :]
    if stripped.startswith(("visual.", "mtp.")):
      continue
    state_dict[stripped] = tensor
  return state_dict


# ---------------------------------------------------------------------------
# 基础模块
# ---------------------------------------------------------------------------
class Qwen35RMSNorm(nn.Module, WeightLoaderMixin):
  """Zero-centered RMSNorm: ``(1 + w)``（Qwen3.5 全塔 norm 都是这种）。"""

  def __init__(self, dim: int, eps: float = 1e-6):
    super().__init__()
    self.dim = dim
    self.eps = eps
    self.weight = nn.Parameter(torch.zeros(dim))

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      self.weight.copy_(self._to_device(state_dict[f"{prefix}.weight"], device, dtype))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    output = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
    output = output * (1.0 + self.weight.float())
    return output.type_as(x)


class Qwen35RMSNormGated(nn.Module, WeightLoaderMixin):
  """DeltaNet 输出 norm: 普通 ``w``（无 +1），再乘 ``silu(gate)``。"""

  def __init__(self, hidden_size: int, eps: float = 1e-6):
    super().__init__()
    self.weight = nn.Parameter(torch.ones(hidden_size))
    self.variance_epsilon = eps
    self._fla_norm = None  # 懒加载的 FLA 融合 gated-RMSNorm

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      self.weight.copy_(self._to_device(state_dict[f"{prefix}.weight"], device, dtype))

  def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if hidden_states.is_cuda and hidden_states.shape[-1] == self.weight.numel():
      ops = _fla_ops()
      if ops is not None:
        # 融合 kernel：RMSNorm + weight + silu(gate) 一次完成（省掉 ~8 个逐元素 kernel/层/步）
        if self._fla_norm is None:
          self._fla_norm = ops[1](
            self.weight.numel(), eps=self.variance_epsilon, activation="swish"
          ).to(hidden_states.device, hidden_states.dtype)
          self._fla_norm.weight = self.weight  # 与 torch 路径共享同一份参数
        shape = hidden_states.shape
        out = self._fla_norm(hidden_states.reshape(-1, shape[-1]), gate.reshape(-1, shape[-1]))
        return out.reshape(shape)
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    hidden_states = self.weight * hidden_states.to(input_dtype)
    hidden_states = hidden_states * F.silu(gate.to(torch.float32))
    return hidden_states.to(input_dtype)


class Qwen35RotaryEmbedding(nn.Module):
  """Partial RoPE + interleaved mrope 取法（文本场景三行 position 相同 → 退化为 1D RoPE）。"""

  def __init__(self, config: Qwen35Config):
    super().__init__()
    self.rotary_dim = config.rotary_dim
    self.rope_theta = config.rope_theta
    self.mrope_section = list(config.mrope_section)
    self.attention_scaling = 1.0
    self.register_buffer("inv_freq", self._compute_inv_freq(), persistent=False)

  def _compute_inv_freq(self) -> torch.Tensor:
    return 1.0 / (
      self.rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim)
    )

  def _apply(self, fn, recurse=True):
    """``inv_freq`` 必须始终是 fp32。

    HF 的 ``Qwen3_5TextRotaryEmbedding.inv_freq`` 是 fp32 buffer（``from_pretrained(dtype=bf16)``
    不会把它压到 bf16），而 64 维 inv_freq 一旦被压到 bf16，舍入误差会直接改掉 cos/sin
    （实测 cos 最大差 ~0.08），所以这里在模块级 dtype/device 转换后按 fp32 重新计算。
    """
    super()._apply(fn, recurse)
    self.inv_freq = self._compute_inv_freq().to(self.inv_freq.device, torch.float32)
    return self

  def apply_interleaved_mrope(self, freqs: torch.Tensor, mrope_section) -> torch.Tensor:
    freqs_t = freqs[0].clone()  # T 行直接覆盖
    for dim, offset in enumerate((1, 2), start=1):  # H, W
      length = mrope_section[dim] * 3
      idx = slice(offset, length, 3)
      freqs_t[..., idx] = freqs[dim, ..., idx]
    return freqs_t

  def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
    if position_ids.ndim == 2:
      position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)
    inv_freq_expanded = (
      self.inv_freq[None, None, :, None]
      .float()
      .expand(3, position_ids.shape[1], -1, 1)
      .to(x.device)
    )
    position_ids_expanded = position_ids[:, :, None, :].float()
    freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
    freqs = self.apply_interleaved_mrope(freqs, self.mrope_section)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * self.attention_scaling
    sin = emb.sin() * self.attention_scaling
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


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
    with stage("model::mlp.gate_up_proj"):
      gate = _proj(x, self.gate_proj, kind="dense")
      up = _proj(x, self.up_proj, kind="dense")
    with stage("model::mlp.activation"):
      hidden = F.silu(gate) * up
    with stage("model::mlp.down_proj"):
      return _proj(hidden, self.down_proj, kind="dense")


# ---------------------------------------------------------------------------
# Full attention
# ---------------------------------------------------------------------------
class Qwen35Attention(nn.Module, WeightLoaderMixin):
  """GQA + partial RoPE + 输出 gate（``sigmoid`` 在 o_proj 之前）。"""

  def __init__(self, config: Qwen35Config, layer_id: int = 0):
    super().__init__()
    self.layer_id = layer_id
    self.hidden_size = config.hidden_size
    self.num_heads = config.num_attention_heads
    self.num_kv_heads = config.num_key_value_heads
    self.head_dim = config.head_dim
    self.num_key_value_groups = config.num_key_value_groups
    self.scaling = self.head_dim**-0.5

    self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
    self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
    self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
    self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
    self.q_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.k_norm = Qwen35RMSNorm(self.head_dim, eps=config.rms_norm_eps)
    self.rope = Qwen35RotaryEmbedding(config)
    # 引擎 paged KV 的层槽位：只有 full_attention 层占 KV，按出现顺序编号 0..n-1
    # （KVCacheManager 只为这些层分配 storage）。forward_engine 走 attention backend。
    self.kv_layer_id = sum(1 for t in config.layer_types[:layer_id] if t == "full_attention")
    self.attn = AttentionImpl(
      self.num_heads,
      self.head_dim,
      self.scaling,
      num_kv_heads=self.num_kv_heads,
      layer_id=self.kv_layer_id,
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
    self,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    layer_cache: Qwen35LayerCache | None = None,
  ) -> torch.Tensor:
    batch, seq_len, _ = hidden_states.shape

    with stage("model::attention.qkv_proj"):
      # 每头交错: [q(head_dim) | gate(head_dim)] * num_heads
      q_gate = _proj(hidden_states, self.q_proj, kind="qkv").view(
        batch, seq_len, self.num_heads, 2 * self.head_dim
      )
      query, gate = torch.chunk(q_gate, 2, dim=-1)
      gate = gate.reshape(batch, seq_len, -1)
      key = _proj(hidden_states, self.k_proj, kind="qkv").view(
        batch, seq_len, self.num_kv_heads, self.head_dim
      )
      value = _proj(hidden_states, self.v_proj, kind="qkv").view(
        batch, seq_len, self.num_kv_heads, self.head_dim
      )

    with stage("model::attention.qk_norm"):
      query = self.q_norm(query).transpose(1, 2)
      key = self.k_norm(key).transpose(1, 2)
      value = value.transpose(1, 2)

    with stage("model::attention.rope"):
      cos, sin = self.rope(hidden_states, positions)
      query, key = apply_rotary_pos_emb(query, key, cos, sin)

    if layer_cache is not None:
      if layer_cache.key_cache is None:
        layer_cache.key_cache = key
        layer_cache.value_cache = value
      else:
        layer_cache.key_cache = torch.cat([layer_cache.key_cache, key], dim=2)
        layer_cache.value_cache = torch.cat([layer_cache.value_cache, value], dim=2)
      key, value = layer_cache.key_cache, layer_cache.value_cache

    with stage("model::attention.core"):
      key_rep = repeat_kv(key, self.num_key_value_groups)
      value_rep = repeat_kv(value, self.num_key_value_groups)
      attn_weights = torch.matmul(query, key_rep.transpose(2, 3)) * self.scaling
      kv_len = key.shape[2]
      if seq_len > 1:
        kv_pos = torch.arange(kv_len, device=hidden_states.device).view(1, 1, 1, kv_len)
        q_pos = positions.view(batch, 1, seq_len, 1)
        attn_weights = attn_weights.masked_fill(kv_pos > q_pos, float("-inf"))
      attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
      attn_output = torch.matmul(attn_weights, value_rep)
      attn_output = attn_output.transpose(1, 2).contiguous()

    with stage("model::attention.o_proj"):
      attn_output = attn_output.reshape(batch, seq_len, -1)
      attn_output = attn_output * torch.sigmoid(gate)
      return _proj(attn_output, self.o_proj, kind="dense")

  def forward_engine(
    self,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
  ) -> torch.Tensor:
    """引擎路径：``hidden_states``/``positions`` 是整批扁平 ``[T, *]`` 拼接。

    K/V 由 attention backend 写入引擎的 paged KV（``out_cache_loc``），因此
    前缀命中时直接读回匹配页，无需按请求自管 KV。
    """
    total_tokens = hidden_states.shape[0]
    with stage("model::attention.qkv_proj"):
      # 每头交错: [q(head_dim) | gate(head_dim)] * num_heads
      q_gate = _proj(hidden_states, self.q_proj, kind="qkv").view(
        total_tokens, self.num_heads, 2 * self.head_dim
      )
      query, gate = torch.chunk(q_gate, 2, dim=-1)
      gate = gate.reshape(total_tokens, -1)
      key = _proj(hidden_states, self.k_proj, kind="qkv").view(
        total_tokens, self.num_kv_heads, self.head_dim
      )
      value = _proj(hidden_states, self.v_proj, kind="qkv").view(
        total_tokens, self.num_kv_heads, self.head_dim
      )

    with stage("model::attention.qk_norm"):
      query = self.q_norm(query)
      key = self.k_norm(key)

    with stage("model::attention.rope"):
      cos, sin = self.rope(hidden_states, positions.view(1, -1))
      query, key = apply_rotary_pos_emb(
        query.transpose(0, 1).unsqueeze(0), key.transpose(0, 1).unsqueeze(0), cos, sin
      )
      query = query[0].transpose(0, 1).contiguous()
      key = key[0].transpose(0, 1).contiguous()

    with stage("model::attention.core"):
      attn_output = self.attn(
        query,
        key.reshape(total_tokens, -1),
        value.reshape(total_tokens, -1),
        forward_batch,
      )

    with stage("model::attention.o_proj"):
      attn_output = attn_output.view(total_tokens, -1) * torch.sigmoid(gate)
      return _proj(attn_output, self.o_proj, kind="dense")


# ---------------------------------------------------------------------------
# Gated DeltaNet
# ---------------------------------------------------------------------------
class Qwen35GatedDeltaNet(nn.Module, WeightLoaderMixin):
  """linear_attention mixer（chunked prefill / recurrent decode）。"""

  def __init__(self, config: Qwen35Config, layer_id: int = 0):
    super().__init__()
    self.layer_id = layer_id
    self.hidden_size = config.hidden_size
    self.num_v_heads = config.linear_num_value_heads
    self.num_k_heads = config.linear_num_key_heads
    self.head_k_dim = config.linear_key_head_dim
    self.head_v_dim = config.linear_value_head_dim
    self.key_dim = self.head_k_dim * self.num_k_heads
    self.value_dim = self.head_v_dim * self.num_v_heads
    self.conv_kernel_size = config.linear_conv_kernel_dim
    self.conv_dim = self.key_dim * 2 + self.value_dim
    self.ratio = self.num_v_heads // self.num_k_heads

    # 融合投影：qkv|z|b|a 一次 GEMM（4 次 kernel 变 1 次；prefill/decode 都受益）。
    # 权重布局与 HF 的四份权重一致，按 [conv_dim | value_dim | Hv | Hv] 拼接，加载时切片拷入。
    self.in_proj_fused = nn.Linear(
      self.hidden_size, self.conv_dim + self.value_dim + 2 * self.num_v_heads, bias=False
    )
    self._in_proj_splits = [self.conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads]

    self.conv1d_weight = nn.Parameter(torch.empty(self.conv_dim, 1, self.conv_kernel_size))
    self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
    self.A_log = nn.Parameter(torch.zeros(self.num_v_heads))

    self.norm = Qwen35RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps)
    self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    with torch.no_grad():
      fused = self.in_proj_fused.weight
      offset = 0
      for name, width in zip(
        ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"), self._in_proj_splits
      ):
        fused[offset : offset + width].copy_(
          self._to_device(state_dict[f"{prefix}.{name}.weight"], device, dtype)
        )
        offset += width
      self.out_proj.weight.copy_(
        self._to_device(state_dict[f"{prefix}.out_proj.weight"], device, dtype)
      )
      # A_log / dt_bias 按模型 dtype 存放（HF 加载 bf16 时同样会把 fp32 的 A_log 转成 bf16），
      # 计算时再 upcast 到 fp32。
      self.A_log.copy_(self._to_device(state_dict[f"{prefix}.A_log"], device, dtype))
      self.dt_bias.copy_(self._to_device(state_dict[f"{prefix}.dt_bias"], device, dtype))
      self.conv1d_weight.copy_(
        self._to_device(state_dict[f"{prefix}.conv1d.weight"], device, dtype)
      )
    self.norm.load_weights(state_dict, f"{prefix}.norm", device, dtype)

  def _in_proj_split(self, x: torch.Tensor):
    """一次融合 GEMM -> (qkv, z, b, a)。形状与融合前的四次投影一致。"""
    fused = _proj(x, self.in_proj_fused, kind="dense")
    return torch.split(fused, self._in_proj_splits, dim=-1)

  def forward_batched_decode(self, x: torch.Tensor, layer_caches: list) -> torch.Tensor:
    """批量 decode：``x`` 为 ``[B, D]``（每个活跃序列本步 1 个 token）。

    与逐序列 ``forward`` 数学等价，但把投影/卷积/rule/norm 合成 1 次批量调用：
    权重只读一遍（逐序列 M=1 的 GEMM 会把每层权重读 B 遍），FLA 融合 kernel 的
    工作量也从 1 个 token 变成 B 个 token（端侧 decode 原本是 launch 受限）。
    状态仍逐请求保存：进入时 stack、结束时 copy_ 回各自的 layer_cache。
    """
    ops = _fla_ops()
    if ops is None or not x.is_cuda or x.shape[0] == 0:
      return None
    fused_rule = ops[0]
    B = x.shape[0]
    xb = x.unsqueeze(1)  # [B, 1, D]
    with stage("model::linear_attn.in_proj"):
      mixed_qkv, z, b_raw, a_raw = self._in_proj_split(xb)  # [B,1,conv_dim|value_dim|Hv|Hv]
      z = z.reshape(B, 1, -1, self.head_v_dim)

    with stage("model::linear_attn.conv1d"):
      conv_in = mixed_qkv.transpose(1, 2)  # [B, conv_dim, 1]
      k = self.conv_kernel_size
      conv_states = [lc.conv_state for lc in layer_caches]
      if all(cs is not None for cs in conv_states):
        state = torch.cat(conv_states, dim=0).to(conv_in.dtype)  # [B, conv_dim, k]（最近 k 个输入）
      else:  # 没有历史状态（理论上不该出现在 decode）：左侧补零
        state = torch.zeros((B, self.conv_dim, k), dtype=conv_in.dtype, device=conv_in.device)
      out = causal_conv1d_update(conv_in, state, self.conv1d_weight, None, activation="silu")
      for i, lc in enumerate(layer_caches):
        _store_conv_state(lc, state[i : i + 1])
      mixed_qkv = out.transpose(1, 2)  # [B,1,conv_dim]

    with stage("model::linear_attn.delta_rule"):
      query, key, value = torch.split(
        mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
      )
      query = query.reshape(B, 1, -1, self.head_k_dim)
      key = key.reshape(B, 1, -1, self.head_k_dim)
      value = value.reshape(B, 1, -1, self.head_v_dim)
      # 16/8 bit 存储 -> delta rule 要 fp32 初始状态（量化误差在这里只表现为初始值噪声）
      rec = torch.stack([lc.recurrent_state[0] for lc in layer_caches], dim=0).float()
      core_attn_out, last_state = fused_rule(
        query,
        key,
        value,
        g=a_raw,
        beta=b_raw,
        A_log=self.A_log.float(),
        dt_bias=self.dt_bias.float(),
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        initial_state=rec,
        output_final_state=True,
      )
      for i, lc in enumerate(layer_caches):
        _store_recurrent_state(lc, last_state[i : i + 1])

    with stage("model::linear_attn.out_norm"):
      o = core_attn_out.reshape(-1, self.head_v_dim)
      zg = z.reshape(-1, self.head_v_dim)
      o = self.norm(o, zg).reshape(B, 1, -1)

    with stage("model::linear_attn.out_proj"):
      return _proj(o, self.out_proj, kind="dense").squeeze(1)

  def _conv_zero_prefix(self, like: torch.Tensor) -> torch.Tensor:
    """新序列的卷积前缀（k 个零）。按 dtype/device 缓存，避免每次分配。"""
    cached = getattr(self, "_conv_zero_cache", None)
    key = (like.dtype, like.device)
    if cached is None:
      cached = {}
      self._conv_zero_cache = cached
    if key not in cached:
      cached[key] = torch.zeros(
        1, like.shape[1], self.conv_kernel_size, dtype=like.dtype, device=like.device
      )
    return cached[key]

  def forward_batched_decode_pooled(
    self,
    x: torch.Tensor,
    slots: torch.Tensor,
    active: dict,
    layer_id: int,
  ) -> torch.Tensor | None:
    """池化版批量 decode：状态从 active 池按 ``slots`` gather/scatter，全程张量操作。

    这是 CUDA Graph 的前置：没有 Python 对象、没有逐层拷贝、地址稳定。
    """
    ops = _fla_ops()
    if ops is None or not x.is_cuda or x.shape[0] == 0:
      return None
    fused_rule = ops[0]
    rank = None
    for i, lid in enumerate(getattr(self, "_pool_layer_ids", ())):
      if lid == layer_id:
        rank = i
        break
    if rank is None:
      return None
    rec_pool = active["recurrent"][rank]
    conv_pool = active["conv"][rank]
    B = x.shape[0]
    xb = x.unsqueeze(1)

    with stage("model::linear_attn.in_proj"):
      mixed_qkv, z, b_raw, a_raw = self._in_proj_split(xb)
      z = z.reshape(B, 1, -1, self.head_v_dim)

    with stage("model::linear_attn.conv1d"):
      conv_in = mixed_qkv.transpose(1, 2)  # [B, conv_dim, 1]
      state = conv_pool.index_select(0, slots).to(conv_in.dtype)  # [B, conv_dim, k]
      out = causal_conv1d_update(conv_in, state, self.conv1d_weight, None, activation="silu")
      conv_pool.index_copy_(0, slots, state)
      mixed_qkv = out.transpose(1, 2)

    with stage("model::linear_attn.delta_rule"):
      query, key, value = torch.split(
        mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
      )
      query = query.reshape(B, 1, -1, self.head_k_dim)
      key = key.reshape(B, 1, -1, self.head_k_dim)
      value = value.reshape(B, 1, -1, self.head_v_dim)
      rec = rec_pool.index_select(0, slots).float()  # [B, Hv, Dk, Dv]
      core_attn_out, last_state = fused_rule(
        query,
        key,
        value,
        g=a_raw,
        beta=b_raw,
        A_log=self.A_log.float(),
        dt_bias=self.dt_bias.float(),
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        initial_state=rec,
        output_final_state=True,
      )
      new_state = (
        last_state if last_state.dtype == rec_pool.dtype else last_state.to(rec_pool.dtype)
      )
      rec_pool.index_copy_(0, slots, new_state)

    with stage("model::linear_attn.out_norm"):
      o = core_attn_out.reshape(-1, self.head_v_dim)
      zg = z.reshape(-1, self.head_v_dim)
      o = self.norm(o, zg).reshape(B, 1, -1)

    with stage("model::linear_attn.out_proj"):
      return _proj(o, self.out_proj, kind="dense").squeeze(1)

  def forward_batched_extend(
    self, x: torch.Tensor, seq_slices: list, slots: torch.Tensor | None = None
  ) -> torch.Tensor | None:
    """批量 prefill：ragged 整批一次算完（``x`` 为 ``[T_total, D]``，按序列首尾相接）。

    与逐序列 ``forward`` 等价，但 delta rule 换成 FLA 的 **chunk 规则 + cu_seqlens**：
    agent 场景里 prefill 占了 wall 的绝大部分，而逐序列的 torch chunked 参考实现
    是这部分的主瓶颈。conv 仍逐序列（每序列 1 次 kernel，读各自的 conv_state，
    1300 token 的 depthwise 卷积在 cuDNN 里是一次调用，不是逐 token 开销）。

    状态语义与逐序列路径一致：有 conv_state 的序列用其 recurrent 状态做初值，
    没有的用零；结束后把 ``output_final_state`` 按 state_dtype 写回各自 layer_cache。
    """
    ops = _fla_ops()
    if ops is None or not x.is_cuda or x.shape[0] == 0:
      return None
    if os.environ.get("MINIINFER_HYBRID_BATCHED_PREFILL", "1").strip().lower() in (
      "0",
      "false",
      "off",
      "no",
    ):
      return None  # 实验开关：回退逐序列 torch 路径（A/B 用）
    fused_chunk = ops[2]
    state_dtype = resolve_gdn_state_dtype()
    total = x.shape[0]
    lens = [end - start for start, end, _c in seq_slices]
    device = x.device
    # 池化下标可用时，状态 gather/scatter 从 2N 次 Python 拷贝降到 2 次 index 操作
    pool = getattr(self, "_active_pool", None)
    rank = getattr(self, "_pool_rank", None)
    conv_pool = rec_pool = None
    if pool is not None and slots is not None and rank is not None:
      conv_pool, rec_pool = pool["conv"][rank], pool["recurrent"][rank]
    xb = x.unsqueeze(0)  # [1, T, D]

    with stage("model::linear_attn.in_proj"):
      mixed_qkv, z, b_raw, a_raw = self._in_proj_split(xb)  # [1,T,conv_dim|value_dim|Hv|Hv]

    with stage("model::linear_attn.conv1d"):
      mixed_t = mixed_qkv.transpose(1, 2)  # [1, conv_dim, T]
      k = self.conv_kernel_size
      # 一次拼接 + 一次 depthwise conv 覆盖整批。每个序列拼成两个 blob：
      #   [前缀 blob] [段 blob]     有状态: 前缀 = conv_state(k)；新序列: 前缀 = 零(k)
      #   （新序列的前缀必须是零，否则段首 k-1 个输出会被上一个序列的尾部污染；
      #     这与 causal_conv1d_fn 自己的左侧补零语义等价）
      # 每段前面的 k 个真实历史值已隔离相邻序列，短段不能再补零，
      # 否则会抹掉 continuation 的卷积历史。新状态取 [历史, 输入] 的尾 k 个。
      blocks, keep = [], []
      pooled_prev = (
        conv_pool.index_select(0, slots).to(mixed_t.dtype) if conv_pool is not None else None
      )
      for index, (start, end, lc) in enumerate(seq_slices):
        seg = mixed_t[:, :, start:end]
        length = seg.shape[-1]
        if pooled_prev is not None:
          # 池行在绑定时就清过零：新序列天然是零前缀（与 _conv_zero_prefix 等价）
          blocks.append(pooled_prev[index : index + 1])
        elif lc is not None and lc.conv_state is not None:
          blocks.append(lc.conv_state.to(seg.dtype))
        else:
          blocks.append(self._conv_zero_prefix(seg))
        blobs_before = len(blocks)
        blocks.append(seg)
        keep.append((lc, length, blobs_before))
      joined = torch.cat(blocks, dim=-1)
      conv_out = causal_conv1d_fn(joined, self.conv1d_weight, None, activation="silu")
      pieces = torch.split(conv_out, [b.shape[-1] for b in blocks], dim=-1)
      outs = []
      new_states = []
      for lc, length, index in keep:
        blob_in, blob_out = blocks[index], pieces[index]
        outs.append(blob_out[:, :, -length:])
        tail = (
          torch.cat((blocks[index - 1], blob_in), dim=-1)[:, :, -k:]
          if length < k
          else blob_in[:, :, -k:]
        )
        if pooled_prev is not None:
          new_states.append(tail)
        elif lc is not None:
          _store_conv_state(lc, tail.contiguous())
      if pooled_prev is not None:
        conv_pool.index_copy_(0, slots, torch.cat(new_states, dim=0))
      mixed_qkv = torch.cat(outs, dim=-1).transpose(1, 2)  # [1, T, conv_dim]

    with stage("model::linear_attn.delta_rule"):
      query, key, value = torch.split(
        mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
      )
      query = query.reshape(1, total, self.num_k_heads, self.head_k_dim)
      key = key.reshape(1, total, self.num_k_heads, self.head_k_dim)
      value = value.reshape(1, total, self.num_v_heads, self.head_v_dim)

      if rec_pool is not None:
        initial_state = rec_pool.index_select(0, slots).float()
      elif any(lc is not None and lc.recurrent_state is not None for _s, _e, lc in seq_slices):
        rows = []
        for _start, _end, lc in seq_slices:
          if lc is not None and lc.recurrent_state is not None:
            rows.append(lc.recurrent_state[0])
          else:  # 全新序列：零初始状态（混在同一个 cu_seqlens 批里）
            rows.append(
              torch.zeros(
                (self.num_v_heads, self.head_k_dim, self.head_v_dim),
                dtype=torch.float32,
                device=device,
              )
            )
        initial_state = torch.stack(rows, dim=0).float()
      else:
        initial_state = None

      cu_seqlens = torch.tensor([0, *itertools.accumulate(lens)], dtype=torch.int32, device=device)
      core_attn_out, last_state = fused_chunk(
        query,
        key,
        value,
        g=a_raw,
        beta=b_raw,
        A_log=self.A_log.float(),
        dt_bias=self.dt_bias.float(),
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens.cpu(),
      )
      if rec_pool is not None:
        new_states = (
          last_state if last_state.dtype == rec_pool.dtype else last_state.to(rec_pool.dtype)
        )
        rec_pool.index_copy_(0, slots, new_states)
      else:
        for i, (_start, _end, lc) in enumerate(seq_slices):
          if lc is None:
            continue
          new = last_state[i : i + 1]
          if new.dtype != state_dtype:
            new = new.to(state_dtype)
          _store_recurrent_state(lc, new)

    with stage("model::linear_attn.out_norm"):
      o = core_attn_out.reshape(-1, self.head_v_dim)
      zg = z.reshape(-1, self.head_v_dim)
      o = self.norm(o, zg).reshape(1, total, self.value_dim)

    with stage("model::linear_attn.out_proj"):
      return _proj(o, self.out_proj, kind="dense").reshape(-1, self.hidden_size)

  def forward(
    self, hidden_states: torch.Tensor, layer_cache: Qwen35LayerCache | None = None
  ) -> torch.Tensor:
    batch, seq_len, _ = hidden_states.shape
    # 状态的存储精度（fp32 / 16 bit / 8 bit）：每次更新后落到该精度，
    # 进 delta rule 前由 kernel 侧或显式 upcast 回 fp32。
    state_dtype = resolve_gdn_state_dtype()

    with stage("model::linear_attn.in_proj"):
      mixed_qkv, z, b, a = self._in_proj_split(hidden_states)
      mixed_qkv = mixed_qkv.transpose(1, 2)
      z = z.reshape(batch, seq_len, -1, self.head_v_dim)

    use_state = layer_cache is not None and layer_cache.conv_state is not None
    with stage("model::linear_attn.conv1d"):
      if use_state and seq_len == 1:
        mixed_qkv = causal_conv1d_update(
          mixed_qkv, layer_cache.conv_state, self.conv1d_weight, None, activation="silu"
        )
      else:
        if use_state:
          # 状态可能来自 bf16/fp32 的快照池：先对齐 dtype，否则 cat 会把 fp16
          # 提升到 fp32，delta rule / out_proj 跟着变 fp32（int8 权重路径直接报错）。
          conv_state = layer_cache.conv_state
          if conv_state.dtype != mixed_qkv.dtype:
            conv_state = conv_state.to(mixed_qkv.dtype)
          full = torch.cat([conv_state, mixed_qkv], dim=-1)
        else:
          full = mixed_qkv
          if layer_cache is not None and full.shape[-1] < self.conv_kernel_size:
            pad_len = self.conv_kernel_size - full.shape[-1]
            full = F.pad(full, (pad_len, 0), value=0)
        out = causal_conv1d_fn(full, self.conv1d_weight, None, activation="silu")
        mixed_qkv = out[:, :, -seq_len:]
        if layer_cache is not None:
          _store_conv_state(layer_cache, full[:, :, -self.conv_kernel_size :].contiguous())
      mixed_qkv = mixed_qkv.transpose(1, 2)

    with stage("model::linear_attn.delta_rule"):
      query, key, value = torch.split(
        mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
      )
      query = query.reshape(batch, seq_len, -1, self.head_k_dim)
      key = key.reshape(batch, seq_len, -1, self.head_k_dim)
      value = value.reshape(batch, seq_len, -1, self.head_v_dim)

      initial_state = layer_cache.recurrent_state if use_state else None
      # output_final_state=True: prefill 的 chunked 结果要落进 cache 供 decode 的 recurrent 续算
      output_final_state = layer_cache is not None

      fused = _fla_ops()[0] if (_fla_ops() is not None and use_state and seq_len == 1) else None
      if fused is not None:
        # 融合 decode：gate = -exp(A_log)*softplus(a+dt_bias) 与 beta = sigmoid(b) 都在 kernel 内，
        # q/k 的 l2norm 与 GVA（ratio>1 的 repeat_interleave）也由 kernel 处理。
        core_attn_out, last_state = fused(
          query,
          key,
          value,
          g=a,
          beta=b,
          A_log=self.A_log.float(),
          dt_bias=self.dt_bias.float(),
          use_gate_in_kernel=True,
          use_beta_sigmoid_in_kernel=True,
          use_qk_l2norm_in_kernel=True,
          initial_state=initial_state,
          output_final_state=output_final_state,
        )
      else:
        beta = b.sigmoid()
        # fp32，避免 fp16 下 A_log 变 -inf
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.ratio > 1:
          query = query.repeat_interleave(self.ratio, dim=2)
          key = key.repeat_interleave(self.ratio, dim=2)
        if use_state and seq_len == 1:
          core_attn_out, last_state = torch_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
          )
        else:
          core_attn_out, last_state = torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=64,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=True,
          )
      if last_state is not None and last_state.dtype != state_dtype:
        # 状态存储精度（fp16/bf16/fp8 实验档）：量化误差会在序列上累积
        last_state = last_state.to(state_dtype)
      _store_recurrent_state(layer_cache, last_state) if last_state is not None else None

    with stage("model::linear_attn.out_norm"):
      core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
      z = z.reshape(-1, self.head_v_dim)
      core_attn_out = self.norm(core_attn_out, z)
      core_attn_out = core_attn_out.reshape(batch, seq_len, -1)

    with stage("model::linear_attn.out_proj"):
      return _proj(core_attn_out, self.out_proj, kind="dense")


# ---------------------------------------------------------------------------
# Decoder layer / Model / ForCausalLM
# ---------------------------------------------------------------------------
class Qwen35DecoderLayer(nn.Module, WeightLoaderMixin):
  def __init__(self, config: Qwen35Config, layer_id: int = 0):
    super().__init__()
    self.layer_id = layer_id
    self.block_type = config.layer_types[layer_id]
    if self.block_type == "linear_attention":
      self.linear_attn = Qwen35GatedDeltaNet(config, layer_id)
    elif self.block_type == "full_attention":
      self.self_attn = Qwen35Attention(config, layer_id)
    else:
      raise ValueError(f"不支持的 layer type: {self.block_type}")
    self.mlp = Qwen35MLP(config)
    self.input_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    self.post_attention_layernorm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

  def load_weights(self, state_dict: dict[str, torch.Tensor], prefix: str, device, dtype):
    self.input_layernorm.load_weights(state_dict, f"{prefix}.input_layernorm", device, dtype)
    self.post_attention_layernorm.load_weights(
      state_dict, f"{prefix}.post_attention_layernorm", device, dtype
    )
    if self.block_type == "linear_attention":
      self.linear_attn.load_weights(state_dict, f"{prefix}.linear_attn", device, dtype)
    else:
      self.self_attn.load_weights(state_dict, f"{prefix}.self_attn", device, dtype)
    self.mlp.load_weights(state_dict, f"{prefix}.mlp", device, dtype)

  def forward(
    self,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    layer_cache: Qwen35LayerCache | None = None,
  ) -> torch.Tensor:
    residual = hidden_states
    with stage("model::block.input_norm"):
      hidden_states = self.input_layernorm(hidden_states)

    if self.block_type == "linear_attention":
      hidden_states = self.linear_attn(hidden_states, layer_cache)
    else:
      hidden_states = self.self_attn(hidden_states, positions, layer_cache)

    return self._mlp_block(hidden_states, residual)

  def _mlp_block(self, hidden_states: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    hidden_states = residual + hidden_states
    residual = hidden_states
    with stage("model::block.post_attention_norm"):
      hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    return residual + hidden_states

  def forward_engine(
    self,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    seq_slices: list,
  ) -> torch.Tensor:
    """引擎批路径：整批扁平 ``hidden_states``。

    full-attention 层直接用整批 attend（K/V 进引擎 paged KV）；linear-attention
    层按 ``seq_slices`` 逐序列切片，喂各自请求的 conv/recurrent 状态。
    """
    residual = hidden_states
    with stage("model::block.input_norm"):
      hidden_states = self.input_layernorm(hidden_states)

    if self.block_type == "linear_attention":
      if all(end - start == 1 for start, end, _ in seq_slices):
        # decode：所有序列各 1 token -> 批量算（权重只读一遍、kernel 数 / B）
        hidden_states = self._linear_attn_batched_decode(hidden_states, seq_slices)
      else:
        # prefill：ragged 整批一次算（FLA chunk + cu_seqlens）；不可用时回退逐序列
        hidden_states = self._linear_attn_batched_extend(
          hidden_states, seq_slices, slots=getattr(forward_batch, "req_pool_indices", None)
        )
    else:
      hidden_states = self.self_attn.forward_engine(hidden_states, positions, forward_batch)

    return self._mlp_block(hidden_states, residual)

  def forward_engine_pooled(
    self,
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    active: dict,
  ) -> torch.Tensor:
    """池化 decode 层前向：linear 层从 active 池按槽位取状态（无 Python 对象）。"""
    residual = hidden_states
    with stage("model::block.input_norm"):
      hidden_states = self.input_layernorm(hidden_states)

    if self.block_type == "linear_attention":
      hidden_states = self.linear_attn.forward_batched_decode_pooled(
        hidden_states,
        forward_batch.req_pool_indices,
        active,
        self.layer_id,
      )
    else:
      hidden_states = self.self_attn.forward_engine(hidden_states, positions, forward_batch)

    return self._mlp_block(hidden_states, residual)

  def _linear_attn_batched_decode(
    self, hidden_states: torch.Tensor, seq_slices: list
  ) -> torch.Tensor:
    """decode 的批量路径；FLA 不可用 / 状态未就绪时回退逐序列。"""
    layer_caches, ready = [], True
    for _start, _end, cache in seq_slices:
      layer_cache = None if cache is None else cache[self.layer_id]
      layer_caches.append(layer_cache)
      ready = ready and layer_cache is not None
      ready = ready and (
        layer_cache.conv_state is not None and layer_cache.recurrent_state is not None
      )
    if not ready:
      return self._linear_attn_engine(hidden_states, seq_slices)
    out = self.linear_attn.forward_batched_decode(hidden_states, layer_caches)
    if out is None:
      return self._linear_attn_engine(hidden_states, seq_slices)
    return out

  def _linear_attn_batched_extend(
    self, hidden_states: torch.Tensor, seq_slices: list, slots: torch.Tensor | None = None
  ) -> torch.Tensor:
    """prefill 的批量路径；FLA/状态未就绪时回退逐序列。"""
    if any(cache is None for _s, _e, cache in seq_slices):
      return self._linear_attn_engine(hidden_states, seq_slices)
    out = self.linear_attn.forward_batched_extend(
      hidden_states,
      [(s, e, cache[self.layer_id]) for s, e, cache in seq_slices],
      slots=slots,
    )
    if out is None:
      return self._linear_attn_engine(hidden_states, seq_slices)
    return out

  def _linear_attn_engine(self, hidden_states: torch.Tensor, seq_slices: list) -> torch.Tensor:
    out = torch.empty_like(hidden_states)
    for start, end, cache in seq_slices:
      layer_cache = None if cache is None else cache[self.layer_id]
      out[start:end] = self.linear_attn(hidden_states[start:end].unsqueeze(0), layer_cache)[0]
    return out


class Qwen35Model(nn.Module, WeightLoaderMixin):
  def __init__(
    self, config: Qwen35Config, device: torch.device, precision: torch.dtype = torch.bfloat16
  ):
    super().__init__()
    self.config = config
    self.device = device
    self.precision = precision
    # 线性注意力层 id 与它们在 active 状态池里的下标（池按 linear 层顺序排列）
    self.linear_layer_ids = [i for i, t in enumerate(config.layer_types) if t == "linear_attention"]
    self.linear_rank: dict[int, int] = {
      layer_id: rank for rank, layer_id in enumerate(self.linear_layer_ids)
    }
    #: 按 req_pool_idx 索引的 active 状态池（见 attach_engine_cache / G3 设计）
    self.active_state_pool: dict | None = None

    self.embedding = VocabEmbedding(
      vocab_size=config.vocab_size, embedding_dim=config.hidden_size
    ).to(device)
    self.layers = nn.ModuleList(
      [
        Qwen35DecoderLayer(config, layer_id).to(device).to(precision)
        for layer_id in range(config.num_hidden_layers)
      ]
    )
    self.norm = Qwen35RMSNorm(config.hidden_size, eps=config.rms_norm_eps).to(device).to(precision)

  def load_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
    device, dtype = self.device, self.precision
    has_model_prefix = "model.embed_tokens.weight" in state_dict
    p = "model." if has_model_prefix else ""

    self.embedding.load_weights(state_dict, f"{p}embed_tokens", device, dtype)
    for layer_id, layer in enumerate(self.layers):
      layer.load_weights(state_dict, f"{p}layers.{layer_id}", device, dtype)
    self.norm.load_weights(state_dict, f"{p}norm", device, dtype)

  def forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor | None = None,
    cache: Qwen35Cache | None = None,
    return_hidden_states: bool = False,
  ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
    with stage("model::embedding"):
      hidden_states = self.embedding(input_ids)

    batch, seq_len = input_ids.shape
    if positions is None:
      past_len = cache.seq_len if cache is not None else 0
      positions = (
        torch.arange(past_len, past_len + seq_len, device=input_ids.device)
        .view(1, -1)
        .expand(batch, -1)
      )

    all_hidden_states = [] if return_hidden_states else None
    for layer_id, layer in enumerate(self.layers):
      with stage(f"model::layer.{layer_id}"):
        if return_hidden_states:
          all_hidden_states.append(hidden_states)
        hidden_states = layer(
          hidden_states,
          positions,
          cache[layer_id] if cache is not None else None,
        )

    with stage("model::final_norm"):
      hidden_states = self.norm(hidden_states)

    if cache is not None:
      cache.seq_len += seq_len

    if return_hidden_states:
      return hidden_states, all_hidden_states
    return hidden_states

  def forward_engine(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    seq_slices: list,
    pooled: bool = False,
  ) -> torch.Tensor:
    """引擎批路径：``input_ids`` 是整批扁平 ``[T]``（EXTEND）或 ``[bs]``（DECODE）。

    ``pooled=True`` 走池化 decode：状态只按 ``forward_batch.req_pool_indices`` 张量寻址
    （无 Python 对象、无逐层拷贝、地址稳定 ⇒ CUDA Graph 前置）。此时 ``seq_slices``
    只用于调用方自己的记账，模型不读。不维护 ``cache.seq_len``。
    """
    with stage("model::embedding"):
      hidden_states = self.embedding(input_ids)

    pooled = bool(pooled) and self.active_state_pool is not None
    for layer_id, layer in enumerate(self.layers):
      with stage(f"model::layer.{layer_id}"):
        if pooled:
          # 池化 decode：状态只依赖 forward_batch.req_pool_indices 张量
          hidden_states = layer.forward_engine_pooled(
            hidden_states, positions, forward_batch, self.active_state_pool
          )
        else:
          hidden_states = layer.forward_engine(hidden_states, positions, forward_batch, seq_slices)

    with stage("model::final_norm"):
      return self.norm(hidden_states)


class Qwen35ForCausalLM(nn.Module, WeightLoaderMixin):
  def __init__(
    self, config: Qwen35Config, device: torch.device, precision: torch.dtype = torch.bfloat16
  ):
    super().__init__()
    self.config = config
    self.device = device
    self.precision = precision

    self.model = Qwen35Model(config=config, device=device, precision=precision).to(device)
    self.lm_head = LMHead(vocab_size=config.vocab_size, embedding_dim=config.hidden_size).to(device)

  @classmethod
  def from_pretrained(
    cls,
    model_path: str,
    device: torch.device | str = "cuda",
    precision: torch.dtype = torch.bfloat16,
  ) -> "Qwen35ForCausalLM":
    """从 HF checkpoint 目录（含嵌套 ``text_config``）构造并加载文本塔。"""
    config = Qwen35Config.from_pretrained(model_path)
    model = cls(config, torch.device(device), precision)
    model.load_weights(load_qwen35_text_state_dict(model_path))
    return model.eval()

  def load_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
    device, dtype = self.device, self.precision

    self.model.load_weights(state_dict)

    # tie_word_embeddings=True 时 lm_head 与 embed_tokens 共享权重
    if "lm_head.weight" not in state_dict:
      if not self.config.tie_word_embeddings:
        raise ValueError("checkpoint 缺少 lm_head.weight 且 tie_word_embeddings=False")
      self.lm_head.weight = self.model.embedding.weight
    else:
      self.lm_head.load_weights(state_dict, "lm_head", device, dtype)

  def make_cache(self) -> Qwen35Cache:
    return Qwen35Cache(self.config)

  def quantize_weights(self) -> int:
    """把所有投影换成 int8 + per-channel scale，返回省下的字节数。

    基类和引擎子类共用这一路径：量化实验的直接 torch model 也需要用
    int8 权重在 8 GB 设备上评估 4B checkpoint。`tie_word_embeddings`
    时 embedding 查表保持原精度，`lm_head` 通过重新绑定获得独立 int8 副本。
    """
    saved = 0
    for module in self.modules():
      if isinstance(module, nn.Linear):
        saved += quantize_weight_in_place_(module)
    head = self.lm_head
    if getattr(head, "weight", None) is not None and head.weight.dtype != torch.int8:
      saved += quantize_weight_in_place_(head)
    return saved

  @torch.no_grad()
  def forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor | None = None,
    cache: Qwen35Cache | None = None,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    output = self.model(
      input_ids=input_ids,
      positions=positions,
      cache=cache,
      return_hidden_states=return_hidden_states,
    )
    if return_hidden_states:
      hidden_states, all_hidden_states = output
    else:
      hidden_states, all_hidden_states = output, None

    with stage("model::lm_head"):
      logits = self.lm_head(hidden_states)

    return BaseModelOutput(
      logits=logits,
      last_hidden_state=hidden_states,
      hidden_states=all_hidden_states,
    )


# ---------------------------------------------------------------------------
# 引擎包装：按请求维护 KV / recurrent 状态（不复用引擎 paged KV）
# ---------------------------------------------------------------------------
class Qwen35ForCausalLMWithState(Qwen35ForCausalLM):
  """给 ``LLMEngine`` / ``ModelRunner`` 用的有状态包装。

  引擎 ``ForwardBatch`` 的实际语义（见 ``scheduler_batch.ForwardBatch.init_new``）:
  - EXTEND: ``input_ids`` / ``positions`` 是 batch 内所有序列 **扁平拼接** 的一维
    tensor（总长 = sum(extend_lens)）；``extend_seq_lens_cpu`` 给出每序列长度，
    ``extend_prefix_lens_cpu`` 给出已缓存前缀长度（本实现要求全 0）。
  - DECODE: 每序列恰好 1 个 token，``positions`` = ``seq_lens - 1``。
  - ``req_pool_indices`` 是每序列的请求池槽位（shape ``[bs]``）。

  状态槽位用 ``req_pool_indices``，并记录 ``req_id``：槽位被引擎回收后分配给新请求
  时 ``req_id`` 变化 → 自动丢弃旧状态重建（避免串状态）。

  两种运行模式：
  - **引擎模式**（``LLMEngine`` 装配了 state pool + attention backend）：full-attention
    层走引擎 paged KV（前缀命中直接读匹配页），linear-attention 层的 conv/recurrent
    状态按请求维护；长前缀复用要求「页命中 ∧ 状态快照」，见
    ``docs/混合模型_KV与递归状态共存的缓存设计.md``。
  - **自管模式**（测试/无引擎直接调用）：KV 也由模型自己管（``Qwen35Cache``），
    不支持前缀命中。
  """

  # ModelRunner 读取的标记（见 model_runner.init_load_model / forward）:
  # - needs_raw_text_weights: 需要文本塔原始 state_dict（HF 的 q/k/v、gate/up 不能
  #   被 _merge_state_dict 融合，Qwen3.5 的 Attention/MLP 用独立投影）。
  # - manages_own_state: forward 接收 ForwardBatch 并自管 hybrid 状态（conv/recurrent）。
  needs_raw_text_weights = True
  manages_own_state = True

  def __init__(
    self,
    config: Qwen35Config,
    device: torch.device,
    precision: torch.dtype = torch.bfloat16,
  ):
    super().__init__(config=config, device=device, precision=precision)
    # req_pool_idx -> (req_id, Qwen35Cache)
    self._req_states: dict[int, tuple[int, Qwen35Cache]] = {}
    #: hybrid decode 的整段 CUDA Graph 跑器（ModelRunner 装配；None = 不用图）
    self._decode_graph_runner = None
    # 可选计时（测试用）：记录每次 prefill / decode forward 的墙钟时间（CUDA event）。
    self.record_timing = False
    self.prefill_times_ms: list[float] = []
    self.decode_times_ms: list[float] = []
    # 层分类：full-attention 层占 paged KV，linear-attention 层占 conv/recurrent 状态。
    self.full_attention_layer_ids = list(config.full_attention_layer_ids)
    self.linear_layer_ids = [i for i, t in enumerate(config.layer_types) if t == "linear_attention"]
    # 引擎装配（LLMEngine）：状态快照池 + 页大小。为 None 时走自管模式。
    self.state_pool = None
    self.page_size = None
    # 快照采样间隔（页）：1 = 每个页边界都存，数值越大拷贝越省、复用粒度越粗。
    self.snapshot_stride_pages = int(os.environ.get("MINIINFER_HYBRID_SNAPSHOT_STRIDE_PAGES", "1"))
    # 每个请求保留的最近快照数（见 _capture_state_snapshot）。
    self.snapshot_keep = int(os.environ.get("MINIINFER_HYBRID_SNAPSHOT_KEEP", "2"))

  # ------------------------------ 引擎装配 ------------------------------
  def attach_engine_cache(
    self, state_pool, page_size: int, max_num_seqs: int | None = None
  ) -> None:
    """注入状态池：此后 forward 走引擎 paged KV + 快照复用路径。

    ``max_num_seqs`` 给出时额外分配**按槽位的 active 状态池**（G3）：运行态状态从
    「逐请求张量」变成池行视图，前向只依赖 ``req_pool_indices`` 张量，为 CUDA Graph
    做准备（``MINIINFER_HYBRID_POOLED_DECODE=0`` 可关掉池化前向、退回逐请求张量）。
    """
    self.state_pool = state_pool
    self.page_size = int(page_size)
    if max_num_seqs:
      self._alloc_active_state_pool(int(max_num_seqs))
    self._warmup_fla_kernels()

  def pad_slot(self) -> int:
    """CUDA Graph padding 槽位的哨兵下标（= 最后一个槽位，不属于任何请求）。"""
    pool = getattr(self.model, "active_state_pool", None)
    return max((pool["slots"] - 1) if pool else 0, 0)

  def _alloc_active_state_pool(self, slots: int) -> None:
    """按 ``req_pool_idx`` 索引的 active 状态池（与 checkpoint 池分离）。

    每个槽位 = 全部 linear 层的一份运行态（recurrent + conv）；池行是唯一存储，
    ``Qwen35Cache`` 里的张量只是它的视图。显存与「逐请求各分配一份」相同，但地址稳定。
    """
    model = self.model
    if getattr(model, "active_state_pool", None) is not None:
      return
    cfg = self.config
    device = next(self.parameters()).device
    conv_dim = (
      cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2
      + cfg.linear_value_head_dim * cfg.linear_num_value_heads
    )
    # 多留一个哨兵槽给 CUDA Graph 的 padding 槽位：padding 的 delta-rule 更新会写进它，
    # 绝不能落到真实请求的槽位上（那会把两份状态叠加，静默算错）。
    slots = int(slots) + 1
    model.active_state_pool = {
      "slots": slots,
      "recurrent": [
        torch.zeros(
          slots,
          cfg.linear_num_value_heads,
          cfg.linear_key_head_dim,
          cfg.linear_value_head_dim,
          dtype=resolve_gdn_state_dtype(),
          device=device,
        )
        for _ in self.linear_layer_ids
      ],
      "conv": [
        torch.zeros(
          slots, conv_dim, cfg.linear_conv_kernel_dim, dtype=self.precision, device=device
        )
        for _ in self.linear_layer_ids
      ],
    }
    for rank, layer_id in enumerate(self.linear_layer_ids):
      net = model.layers[layer_id].linear_attn
      net._pool_layer_ids = tuple(self.linear_layer_ids)
      net._pool_rank = rank
      net._active_pool = model.active_state_pool

  def _bind_cache_to_pool(self, cache: Qwen35Cache, slot: int) -> None:
    """把请求的层状态张量绑成 active 池行的视图（写回必须走 copy_）。"""
    pool = getattr(self.model, "active_state_pool", None)
    if pool is None or slot >= pool["slots"]:
      return
    for rank, layer_id in enumerate(self.linear_layer_ids):
      layer = cache[layer_id]
      layer.recurrent_state = pool["recurrent"][rank][slot].unsqueeze(0)
      layer.conv_state = pool["conv"][rank][slot].unsqueeze(0)
      layer.pooled = True
    # 关键：拿到槽位后必须清零池行。池行会被上一个请求/图捕获的 warmup 写过，
    # 而 `_forward_engine` 的 extend 分支只在 `cache.seq_len != reuse_len` 时 reset——
    # 新 cache 的 seq_len=0 == reuse_len ⇒ 不会 reset ⇒ 新请求会继承残存状态（静默算错）。
    cache.reset()

  @torch.no_grad()
  def forward_decode_graph(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
  ) -> BaseModelOutput:
    """图内 decode 前向：池化模型前向 + lm_head。

    只允许张量操作（捕获时主机代码会执行一次、replay 时不再执行）：
    无 ``.item()``/``.tolist()``、无按请求的 Python 分支；快照与 ``seq_len`` 记账
    在 replay 之后由 ``_forward_engine`` 的主机侧完成。
    """
    hidden = self.model.forward_engine(input_ids, positions, forward_batch, [], pooled=True)
    with stage("model::lm_head"):
      logits = self.lm_head(hidden)
    return BaseModelOutput(logits=logits, last_hidden_state=None, hidden_states=None)

  @torch.no_grad()
  def _warmup_fla_kernels(self) -> None:
    """按真实形状预热 FLA 融合算子（Triton JIT + autotune）。

    FLA 的 chunk/recurrent kernel 是 Triton 编译的，编译 + autotune 的代价（冷 Triton
    缓存实测 ~15 s，见 `benchmark/` 的 agent profile）会整段落在**首个请求的 TTFT** 上。
    这里在引擎初始化阶段把生产形状各跑一遍，把编译挪到启动期。

    形状来自 agent 工作负载的实际取值，而不是「随便一个大形状」：
    - ``[budget]``：单条长 prompt 走满步预算；
    - ``[budget // n] * n``：n 并发会话同轮到达（ragged prefill，生产主路径）；
    - ``[8, 4]``：decode + 小 prefill 混合波；
    - ``[1] * n``：decode 批（每行一个 cache，与 ``forward_batched_decode`` 的逐行状态一致）。

    前提是把状态缓冲准备好：active 池在 `attach_engine_cache(..., max_num_seqs)` 时才分配，
    而预热可能先于它发生——池缺失时按 spec 现造零缓冲（`_fill_working_buffers_from_spec`），
    否则融合算子会直接报 ``'NoneType'``，这正是修复前预热在引擎初始化阶段全部失败、
    首请求承担 JIT 的原因。预热只依赖形状/精度，与池是否存在无关。
    """
    if getattr(self, "_fla_warmed", False) or _fla_ops() is None or not torch.cuda.is_available():
      return
    if os.environ.get("MINIINFER_HYBRID_FLA_WARMUP", "1").strip().lower() in (
      "0",
      "false",
      "off",
      "no",
    ):
      # 调试/对照用：跳过预热（首个长 prefill 会承担 Triton JIT）。
      self._fla_warmed = True
      return
    layer_ids = self.linear_layer_ids
    if not layer_ids:
      return
    net = self.model.layers[layer_ids[0]].linear_attn
    device = next(self.parameters()).device
    dtype = next(self.parameters()).dtype
    pool = getattr(self.model, "active_state_pool", None)
    # 并发数优先取 active 池槽数（含一个哨兵槽）；池未就绪时用常见并发 8 的形状。
    n = max(int(pool["slots"]) - 1, 1) if pool else 8
    budget = 8192
    shapes = ([budget], [budget // n] * n, [8, 4], [1] * n)
    failures: list[str] = []
    for seq_lens in shapes:
      cache = Qwen35Cache(self.config)
      # 池化后状态存在 active 池里：把临时 cache 绑到哨兵槽，状态即池行视图
      self._bind_cache_to_pool(cache, self.pad_slot())
      layer = cache[layer_ids[0]]
      if layer.conv_state is None or layer.recurrent_state is None:
        if self.state_pool is None:
          failures.append(f"{seq_lens}: no state pool to size warmup buffers")
          continue
        self._fill_working_buffers_from_spec(cache)
      slices, start = [], 0
      for length in seq_lens:
        slices.append((start, start + length, layer))
        start += length
      x = torch.zeros(start, net.hidden_size, dtype=dtype, device=device)
      try:
        if all(length == 1 for length in seq_lens):
          # 每行一个 layer cache（同一份池行即可：预热只编译内核）
          net.forward_batched_decode(x, [layer] * len(seq_lens))
        else:
          net.forward_batched_extend(x, slices)
      except Exception as exc:  # noqa: BLE001 - 预热失败不影响正确性，但要留下证据
        failures.append(f"{seq_lens}: {exc!r}")
    torch.cuda.synchronize()
    # 预热峰值（长形状的 chunk kernel 中间量可达数百 MiB）会留在 caching allocator 里，
    # 而紧随其后的 KV 预算探测读的是 mem_get_info：不还回去就会把「同一进程里的下一个引擎」
    # 挤成 0 字节可用（实测 0.5/0.4 util 的第二个引擎直接起不来）。
    torch.cuda.empty_cache()
    self._fla_warmed = True
    if failures:
      from miniinfer.utils import get_logger

      get_logger(__name__).warning(
        "FLA 预热未覆盖全部形状(%s)；对应形状的首个 prefill 会承担 JIT 编译开销",
        "; ".join(failures),
      )

  @property
  def kv_num_layers(self) -> int:
    """引擎 KV storage 需要的层数（只有 full-attention 层占 KV）。"""
    return len(self.full_attention_layer_ids)

  def hybrid_state_spec(self):
    """状态池的形状描述（``miniinfer.kvcache.StatePool`` 用）。

    conv 状态跟随模型精度：池里的 conv 缓冲会直接拷进请求的运行缓冲，两者 dtype
    不一致时 ``torch.cat([conv_state, mixed_qkv])`` 会按类型提升规则升到 fp32，
    之后 delta rule 与 out_proj 全变成 fp32（int8 权重的 scale 是 fp16 → 直接报错）。
    """
    from miniinfer.kvcache import HybridStateSpec
    from miniinfer.kvcache.recovery_codec import load_recovery_codec

    cfg = self.config
    recurrent_store = os.environ.get("MINIINFER_HYBRID_STATE_COMPRESS", "none").strip().lower()
    group = int(os.environ.get("MINIINFER_HYBRID_STATE_GROUP", "128") or "128")
    transform = os.environ.get("MINIINFER_HYBRID_STATE_TRANSFORM", "none").strip().lower()
    layer_bits = layer_clips = None
    codec_sha256 = ""
    if recurrent_store == "mixed46":
      artifact_path = os.environ.get("MINIINFER_HYBRID_STATE_ARTIFACT", "").strip()
      if not artifact_path:
        raise ValueError(
          "MINIINFER_HYBRID_STATE_COMPRESS=mixed46 needs MINIINFER_HYBRID_STATE_ARTIFACT"
        )
      artifact = load_recovery_codec(
        artifact_path,
        linear_layer_ids=self.linear_layer_ids,
        num_heads=cfg.linear_num_value_heads,
        expected_model=getattr(self, "_checkpoint_path", None),
      )
      group = artifact.group
      transform = artifact.transform
      layer_bits = artifact.layer_bits
      layer_clips = artifact.layer_clips
      codec_sha256 = artifact.sha256
    return HybridStateSpec(
      num_layers=len(self.linear_layer_ids),
      num_value_heads=cfg.linear_num_value_heads,
      key_head_dim=cfg.linear_key_head_dim,
      value_head_dim=cfg.linear_value_head_dim,
      conv_dim=cfg.linear_key_head_dim * cfg.linear_num_key_heads * 2
      + cfg.linear_value_head_dim * cfg.linear_num_value_heads,
      conv_kernel=cfg.linear_conv_kernel_dim,
      conv_dtype=self.precision,
      # recurrent 状态：运行缓冲精度（MINIINFER_GDN_STATE_DTYPE，默认 fp32）
      recurrent_dtype=resolve_gdn_state_dtype(),
      # 快照存储方式：none（原样）| int8（per-(head,k-channel) 对称）| packed6/packed4
      # （真 bitstream，MINIINFER_HYBRID_STATE_COMPRESS）。运行缓冲仍是上一条的精度。
      # packed 的实测质量与字节见 experiments/quantization/REPORT.md：
      # 6 bit + Hadamard 在 4 篇自然文档上 ΔNLL ≤0.01 nat（近无损）。
      recurrent_store=recurrent_store,
      recurrent_group=group,
      recurrent_transform=transform,
      recurrent_layer_bits=layer_bits,
      recurrent_layer_clips=layer_clips,
      recurrent_codec_sha256=codec_sha256,
      recurrent_scale_dtype=torch.float16 if recurrent_store == "mixed46" else None,
    )

  # ------------------------------ 状态管理 ------------------------------
  def clear_states(self) -> None:
    """释放所有请求状态（引擎停止 / 测试收尾用）。"""
    self._req_states.clear()

  def reset_timing(self) -> None:
    self.prefill_times_ms.clear()
    self.decode_times_ms.clear()

  def _state_for(self, req_pool_idx: int, req_id: int) -> Qwen35Cache:
    entry = self._req_states.get(req_pool_idx)
    if entry is None or entry[0] != req_id:
      cache = Qwen35Cache(self.config)
      self._bind_cache_to_pool(cache, req_pool_idx)
      self._req_states[req_pool_idx] = (req_id, cache)
      return cache
    return entry[1]

  # ---------------------- 状态快照（hybrid 前缀复用） ----------------------
  def _working_state_lists(self, cache: Qwen35Cache) -> tuple[list, list]:
    """按 linear 层顺序取 conv/recurrent 运行缓冲的 2-D 视图（未分配为 None）。

    运行缓冲带 batch 维（``[1, H, Dk, Dv]``，delta rule 直接吃），而 StatePool
    的槽位是不带 batch 维的 2-D 张量；``copy_`` 不接受 src 比 dst 多一维，所以
    这里统一取 ``[0]`` 视图，``load`` 会就地写回运行缓冲。
    """
    recurrent, conv = [], []
    for layer_id in self.linear_layer_ids:
      layer_cache = cache[layer_id]
      recurrent.append(
        None if layer_cache.recurrent_state is None else layer_cache.recurrent_state[0]
      )
      conv.append(None if layer_cache.conv_state is None else layer_cache.conv_state[0])
    return recurrent, conv

  def _fill_working_buffers_from_spec(self, cache: Qwen35Cache) -> None:
    """按 spec（工作精度/形状）给请求分配运行缓冲，不依赖任何快照槽。

    L2 直达恢复用：``restore_into`` 需要目标张量先存在，而池满时又拿不到临时设备槽，
    所以这里从 spec 造缓冲（形状/精度与池内快照一致，量化存储也能装下反量化结果）。
    """
    spec = self.state_pool.spec
    reference = self.state_pool.recurrent(0, 0)
    for layer_id in self.linear_layer_ids:
      layer_cache = cache[layer_id]
      if layer_cache.conv_state is None:
        layer_cache.conv_state = torch.zeros(
          (spec.conv_dim, spec.conv_kernel), dtype=spec.conv_dtype, device=reference.device
        ).unsqueeze(0)
      if layer_cache.recurrent_state is None:
        layer_cache.recurrent_state = torch.zeros(
          (spec.num_value_heads, spec.key_head_dim, spec.value_head_dim),
          dtype=spec.recurrent_dtype,
          device=reference.device,
        ).unsqueeze(0)

  def _load_state_snapshot(
    self,
    cache: Qwen35Cache,
    slot: int,
    host_slot: int | None = None,
    flash_slot: int | None = None,
  ) -> None:
    """把快照拷进请求的运行缓冲（缓冲未分配时按池内形状分配）。

    ``host_slot``（L2 主机层）/ ``flash_slot``（L3 flash）给出时表示这份状态不在设备槽上：
    前者先 H2D 恢复，后者直接从 L3 读回运行缓冲（都不占额外的设备槽）。是否值得拉取由
    KV manager 按**对应层**的带宽代价决定（见 ``kvcache/prefetch.py``）。
    """
    if self.state_pool is None:
      raise RuntimeError("hybrid 前缀复用需要 StatePool，但模型未装配")
    if flash_slot is not None:
      host = getattr(self.state_pool, "host", None)
      if host is None or not host.flash_available():
        raise RuntimeError(
          f"请求带 L3 状态({flash_slot})，但状态池没有 L3（设 MINIINFER_TIER_FLASH=<dir>）"
        )
      if self.state_pool.spec.recurrent_store != "none":
        raise RuntimeError("L3 恢复只支持非量化状态存储（int8 快照请走 L2 临时槽路径）")
      self._fill_working_buffers_from_spec(cache)
      recurrent, conv = self._working_state_lists(cache)
      host.restore_from_flash(int(flash_slot), recurrent=recurrent, conv=conv)
      return
    if host_slot is not None:
      host = getattr(self.state_pool, "host", None)
      if host is None:
        raise RuntimeError(f"请求带 host 状态快照({host_slot})，但状态池没有主机层")
      if self.state_pool.spec.recurrent_store == "none":
        # 直达路径：按 spec 分配运行缓冲后把主机槽整份拷进去，**不需要临时设备槽**。
        # 这解掉了「池满时恢复 L2 会抛错」的老约束（见 state_pool.restore_into）。
        self._fill_working_buffers_from_spec(cache)
        recurrent, conv = self._working_state_lists(cache)
        host.restore_into(int(host_slot), recurrent, conv)
        return
      scratch = self.state_pool.allocate()
      if scratch is None:
        raise RuntimeError("恢复 L2 状态需要临时设备槽，但状态池已满")
      host.restore(self.state_pool, int(host_slot), int(scratch))
      slot = int(scratch)
    for rank, layer_id in enumerate(self.linear_layer_ids):
      layer_cache = cache[layer_id]
      if layer_cache.conv_state is None:
        layer_cache.conv_state = torch.zeros_like(self.state_pool.conv(slot, rank)).unsqueeze(0)
      if layer_cache.recurrent_state is None:
        # 运行缓冲按**工作精度**分配（快照可能是 int8 存储，形状相同 dtype 不同）
        ref = self.state_pool.recurrent(slot, rank)
        layer_cache.recurrent_state = torch.zeros(
          ref.shape, dtype=self.state_pool.spec.recurrent_dtype, device=ref.device
        ).unsqueeze(0)
    recurrent, conv = self._working_state_lists(cache)
    cache.state_lineage_depth = max(
      int(getattr(cache, "state_lineage_depth", 0)), self.state_pool.load(slot, recurrent, conv)
    )

  def _capture_state_snapshot(self, cache: Qwen35Cache, req) -> None:
    """页边界处落一份快照；pool 满 / 非页边界 / 状态未分配时跳过。

    每个请求保留最近 ``MINIINFER_HYBRID_SNAPSHOT_KEEP``（默认 2）份：最后一份是
    请求结束的页对齐边界，倒数第二份才是一个「同前缀再来一次」的请求能用到的边界
    （它的 match 只能覆盖到 ``page_aligned(len-1)``，比收尾边界浅一页）。更早的
    边界当场释放，否则长上下文每个页边界都留快照会瞬间吃满池子。

    采样间隔由 ``MINIINFER_HYBRID_SNAPSHOT_STRIDE_PAGES``（单位：页，默认 1）控制，
    用来在快照拷贝开销和复用粒度之间取舍。

    快照先 ``acquire`` 占住槽位：KV manager 在这个请求释放、把 KV 页插进 radix
    之后，才把 ``req.state_snapshot_out`` 里的槽位挂到对应节点上。
    """
    if self.state_pool is None or self.page_size is None or req is None:
      return
    seq_len = int(cache.seq_len)
    stride = self.page_size * max(1, int(self.snapshot_stride_pages))
    branching_len = int(getattr(req, "state_branching_len", 0))
    # 分叉深度必须留一份（哪怕不在 stride 网格上）：它就是「下次能多复用一段」的位置。
    if seq_len == 0 or (seq_len % stride != 0 and seq_len != branching_len):
      return
    recurrent, conv = self._working_state_lists(cache)
    if any(t is None for t in recurrent) or any(t is None for t in conv):
      return
    slot = self.state_pool.snapshot(
      recurrent, conv, source_depth=int(getattr(cache, "state_lineage_depth", 0))
    )
    if slot is None:
      return
    self.state_pool.acquire(slot)
    keep = list(req.state_snapshot_out or [])
    keep.append((slot, seq_len))
    sticky = branching_len if branching_len else -1
    while len(keep) > max(1, self.snapshot_keep):
      # 只留最近几份；**分叉点那份是粘性的**（它是将来吃更深命中的唯一依据）。
      victim = next((i for i, (_s, length) in enumerate(keep) if length != sticky), None)
      if victim is None:
        break
      self.state_pool.release(keep.pop(victim)[0])
    req.state_snapshot_out = keep
    cache.snapshot_slot = slot
    cache.snapshot_len = seq_len

  # -------------------------- 引擎模式 forward --------------------------
  def _forward_engine(self, input_ids, positions, forward_batch) -> BaseModelOutput:
    """整批扁平输入：attention 层用 paged KV，linear 层用逐请求状态。"""
    is_extend = forward_batch.forward_mode.is_extend()
    reqs = list(forward_batch.all_seqs)
    pool_indices = [int(req.req_pool_idx) for req in reqs]
    if any(slot < 0 for slot in pool_indices):
      raise RuntimeError("hybrid forward requires allocated host state-slot descriptors")

    seq_slices: list[tuple[int, int, Qwen35Cache]] = []
    if is_extend:
      seg_lens = [int(x) for x in (forward_batch.extend_seq_lens_cpu or [])]
      if not seg_lens:
        raise RuntimeError(
          "EXTEND forward batch 缺少 extend_seq_lens_cpu（引擎必须提供每序列长度才能切分扁平 input_ids）"
        )
      prefix_lens = [int(x) for x in (forward_batch.extend_prefix_lens_cpu or [0] * len(seg_lens))]
      start = 0
      for i, seg_len in enumerate(seg_lens):
        cache = self._state_for(pool_indices[i], int(reqs[i].req_id))
        # The ledger reports the lineage of whatever checkpoint this row continues
        # from; the cache that holds the rebuilt state must carry the same depth or
        # the next capture publishes lossy bytes as exact (C2 lineage rule).
        cache.state_lineage_depth = max(
          int(getattr(cache, "state_lineage_depth", 0) or 0),
          int(getattr(reqs[i], "state_depth", 0) or 0),
        )
        reuse_len = prefix_lens[i]
        actions = forward_batch.state_actions
        action = int(actions[i]) if actions is not None else (1 if reuse_len > 0 else 0)
        if action == 2 and cache.seq_len != reuse_len:
          raise RuntimeError(
            f"req_id={reqs[i].req_id} chunk state is at {cache.seq_len}, expected {reuse_len}"
          )
        if action != 2 and cache.seq_len != reuse_len:
          # 运行缓冲与这批输入不对应：请求被 retract 后重跑（状态缓冲还在槽位上），
          # 或池槽位被复用。只能从零状态重建——若这个请求有状态快照，下面会用快照
          # 覆盖（retract 时 release_request 会把快照挂到 radix 上）。
          cache.reset()
        if action == 1:
          snapshot_id = getattr(reqs[i], "state_snapshot_id", None)
          host_snapshot = getattr(reqs[i], "state_host_snapshot", None)
          # 迟解析：入队之后这份快照可能已被 spill 到 L2（设备槽还给池子、甚至被别的快照
          # 复用），所以以**边界节点当前的句柄**为准，而不是入队时记下的槽号。
          # drop 仍然只允许 unlocked，而本请求正持有该节点的锁 ⇒ 两个句柄不可能同时为空。
          boundary = getattr(reqs[i], "last_node", None)
          flash_snapshot = getattr(reqs[i], "state_flash_snapshot", None)
          if boundary is not None:
            if (
              boundary.snapshot_id is None
              and boundary.host_snapshot_id is None
              and boundary.flash_snapshot_id is None
            ):
              raise RuntimeError(
                f"req_id={reqs[i].req_id} 的状态边界节点既无设备槽、无主机槽、也无 L3 句柄："
                "快照在入队后被丢弃（drop 只允许未被引用的节点，不应发生）"
              )
            snapshot_id = boundary.snapshot_id
            host_snapshot = boundary.host_snapshot_id
            flash_snapshot = boundary.flash_snapshot_id
          if snapshot_id is None and (host_snapshot is not None or flash_snapshot is not None):
            snapshot_id = -1  # 占位：真正的数据在更慢的层，_load_state_snapshot 会先恢复
          if snapshot_id is None:
            raise RuntimeError(
              f"req_id={reqs[i].req_id} 复用 {reuse_len} token 前缀但没有状态快照；"
              "KV manager 必须先把命中长度回退到 state_boundary"
            )
          state_hit_len = int(getattr(reqs[i], "state_hit_len", reuse_len))
          if reuse_len != state_hit_len:
            raise RuntimeError(
              f"req_id={reqs[i].req_id} 前缀复用长度({reuse_len}) 与状态边界({state_hit_len}) "
              "不一致：prefix_indices 必须被截断到 state_boundary"
            )
          self._load_state_snapshot(
            cache,
            int(snapshot_id),
            host_slot=getattr(reqs[i], "state_host_snapshot", None),
            flash_slot=getattr(reqs[i], "state_flash_snapshot", None),
          )
        seq_slices.append((start, start + seg_len, cache))
        start += seg_len

      hidden = self.model.forward_engine(input_ids, positions, forward_batch, seq_slices)
      last_hidden = []
      for i, (_start, end, cache) in enumerate(seq_slices):
        cache.seq_len = prefix_lens[i] + seg_lens[i]
        self._capture_state_snapshot(cache, reqs[i])
        if (
          forward_batch.sample_row_indices_cpu is None or i in forward_batch.sample_row_indices_cpu
        ):
          last_hidden.append(hidden[end - 1])
      with stage("model::lm_head"):
        logits = (
          self.lm_head(torch.stack(last_hidden, dim=0))
          if last_hidden
          else hidden.new_empty((0, self.lm_head.weight.shape[0]))
        )
    else:
      for i in range(len(pool_indices)):
        cache = self._state_for(pool_indices[i], int(reqs[i].req_id))
        if forward_batch.seq_lens_cpu is not None:
          expected = int(forward_batch.seq_lens_cpu[i]) - 1
          if cache.seq_len != expected:
            raise RuntimeError(
              f"req_id={reqs[i].req_id} decode 状态不连续：cache.seq_len={cache.seq_len} "
              f"与 seq_lens-1={expected} 不符（请求被重排/收回？hybrid 模型只支持 "
              "retract 后重新 prefill，不能直接续 decode）"
            )
        seq_slices.append((i, i + 1, cache))
      pooled = getattr(self.model, "active_state_pool", None) is not None and os.environ.get(
        "MINIINFER_HYBRID_POOLED_DECODE", "1"
      ).strip().lower() not in ("0", "false", "off", "no")
      graph_out = None
      runner = self._decode_graph_runner
      if runner is not None and pooled:
        graph_out = runner.replay(forward_batch)
      if graph_out is not None:
        # 整段图 replay：模型前向与 lm_head 都在图里，这里只做主机侧记账
        logits = graph_out.logits
        for i, (_start, _end, cache) in enumerate(seq_slices):
          cache.seq_len += 1
          self._capture_state_snapshot(cache, reqs[i])
      else:
        # 池化 decode：模型内部只看 req_pool_indices 张量；快照/seq_len 之后主机侧做
        hidden = self.model.forward_engine(
          input_ids, positions, forward_batch, seq_slices, pooled=pooled
        )
        for i, (_start, _end, cache) in enumerate(seq_slices):
          cache.seq_len += 1
          self._capture_state_snapshot(cache, reqs[i])
        with stage("model::lm_head"):
          logits = self.lm_head(hidden)

    return BaseModelOutput(logits=logits, last_hidden_state=None, hidden_states=None)

  # ------------------------------- forward ------------------------------
  def _run_seq(
    self, ids_2d: torch.Tensor, pos_2d: torch.Tensor, cache: Qwen35Cache
  ) -> torch.Tensor:
    """单请求前向：``[1, L]`` token → ``[1, L, vocab]`` logits。"""
    hidden_states = self.model(input_ids=ids_2d, positions=pos_2d, cache=cache)
    with stage("model::lm_head"):
      return self.lm_head(hidden_states)

  @torch.no_grad()
  def forward(
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    if return_hidden_states:
      raise NotImplementedError(
        "Qwen35ForCausalLMWithState 暂不支持 return_hidden_states（引擎推理只需要 logits）"
      )
    mode = forward_batch.forward_mode
    if mode.is_mixed():
      raise NotImplementedError(
        "Qwen35ForCausalLMWithState 需要分别执行 decode 和 prefill wave；"
        "单 wave MIXED adapter 尚未实现"
      )

    if self.record_timing:
      start_evt = torch.cuda.Event(enable_timing=True)
      end_evt = torch.cuda.Event(enable_timing=True)
      start_evt.record()

    if self.state_pool is not None and forward_batch.attn_backend is not None:
      output = self._forward_engine(input_ids, positions, forward_batch)
    else:
      output = self._forward_self_managed(input_ids, positions, forward_batch)

    if self.record_timing:
      end_evt.record()
      torch.cuda.synchronize()
      bucket = self.prefill_times_ms if mode.is_extend() else self.decode_times_ms
      bucket.append(start_evt.elapsed_time(end_evt))
    return output

  def _forward_self_managed(
    self, input_ids: torch.Tensor, positions: torch.Tensor, forward_batch
  ) -> BaseModelOutput:
    """自管模式：KV 与 recurrent 状态都在模型内，逐序列 forward。

    不支持前缀命中（KV 不在共享的 paged pool 里，无法从匹配页恢复）。
    """
    is_extend = forward_batch.forward_mode.is_extend()
    pool_indices = [int(x) for x in forward_batch.req_pool_indices.tolist()]
    req_ids = [int(r.req_id) for r in forward_batch.all_seqs]

    if is_extend:
      seg_lens = [int(x) for x in (forward_batch.extend_seq_lens_cpu or [])]
      if not seg_lens:
        raise RuntimeError(
          "EXTEND forward batch 缺少 extend_seq_lens_cpu（引擎必须提供每序列长度才能切分扁平 input_ids）"
        )
      prefix_lens = list(forward_batch.extend_prefix_lens_cpu or [0] * len(seg_lens))
      if any(int(p) != 0 for p in prefix_lens):
        raise NotImplementedError(
          "Qwen35ForCausalLMWithState 不支持 prefix cache 命中的 prefill（状态无法从 paged KV "
          "恢复）；请使用 enable_prefix_cache=False"
        )
      last_logits = []
      start = 0
      for i, seg_len in enumerate(seg_lens):
        ids_2d = input_ids[start : start + seg_len].view(1, seg_len)
        pos_2d = positions[start : start + seg_len].view(1, seg_len)
        start += seg_len
        cache = self._state_for(pool_indices[i], req_ids[i])
        last_logits.append(self._run_seq(ids_2d, pos_2d, cache)[:, -1])
    else:
      last_logits = []
      for i in range(len(pool_indices)):
        ids_2d = input_ids[i].view(1, 1)
        pos_2d = positions[i].view(1, 1)
        cache = self._state_for(pool_indices[i], req_ids[i])
        last_logits.append(self._run_seq(ids_2d, pos_2d, cache)[:, 0])

    logits = torch.cat(last_logits, dim=0)
    return BaseModelOutput(logits=logits, last_hidden_state=None, hidden_states=None)


__all__ = [
  "Qwen35Attention",
  "Qwen35Cache",
  "Qwen35DecoderLayer",
  "Qwen35ForCausalLM",
  "Qwen35ForCausalLMWithState",
  "Qwen35GatedDeltaNet",
  "Qwen35LayerCache",
  "Qwen35MLP",
  "Qwen35Model",
  "Qwen35RMSNorm",
  "Qwen35RMSNormGated",
  "Qwen35RotaryEmbedding",
  "load_qwen35_text_state_dict",
]
