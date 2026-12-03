import os

import torch

from miniinfer.utils.logger import get_logger

logger = get_logger(__name__)

#: `auto` (default) always uses cuBLAS: the CuTe collective measured equal to
#: cuBLAS at M~512 and 0-17% slower above it (`benchmark/bench_cuda_ops.py`), so
#: it stays an explicit A/B switch. `cuda` forces our kernel everywhere it is
#: applicable, `torch` never uses it, `int8` stores weights as int8 + per-channel
#: scales (W8A16), and `quant` stores weights as int8 + per-channel scales and
#: runs the int8 tensor-core kernels: W8A8 (per-token int8 activations) for the
#: dense projections and the W8A16 in-kernel-dequant tiles for the attention
#: projections and LM head.
GEMM_BACKEND = os.environ.get("MINIINFER_GEMM_BACKEND", "auto").lower()
#: The int8 kernel is a decode-shaped GEMV (it wins at M=1 and loses badly to the
#: tensor-core paths above ~64 rows), so prefill keeps using the fp16 weights.
GEMM_INT8_MAX_ROWS = int(os.environ.get("MINIINFER_GEMM_INT8_MAX_ROWS", "64"))

_CUDA_GEMM_AVAILABLE: bool | None = None
#: weight pointer -> (qweight, scales, weight): the extra reference keeps the fp16
#: tensor alive so a later allocation cannot reuse its address.
_INT8_WEIGHTS: dict[
  tuple[int, tuple[int, ...], torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}

#: The `quant` weight registry: weight pointer -> (qweight int8, per-channel
#: scales, source weight). Quantization is lazy (on the weight's first use) and
#: cached here; only the int8 tensor is kept, the fp16 source is the model's own
#: parameter, referenced solely so a freed-and-reallocated address cannot alias a
#: stale entry. `kind` is not part of the key because it selects the kernel, not
#: the quantization.
_QUANT_WEIGHTS: dict[
  tuple[int, tuple[int, ...], torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _cuda_gemm():
  """The CuTe GEMM wrapper, or None when the kernel library is unavailable."""
  global _CUDA_GEMM_AVAILABLE
  if _CUDA_GEMM_AVAILABLE is None:
    try:
      from kernels import ops

      _CUDA_GEMM_AVAILABLE = ops.is_available()
    except (ImportError, OSError, RuntimeError):  # pragma: no cover - optional build artifact
      _CUDA_GEMM_AVAILABLE = False
  if not _CUDA_GEMM_AVAILABLE:
    return None
  from kernels import ops

  return ops.gemm


def softmax(x: torch.Tensor, axis: int) -> torch.Tensor:
  """Compute the softmax of a tensor along a specified axis.
  softmax(x_i) = exp(x_i) / sum(exp(x_i))

  Args:
      x (torch.Tensor): Input tensor.
      axis (int): Axis along which to compute the softmax.

  Returns:
      torch.Tensor: Softmax of the input tensor along the specified axis.
  """
  # TODO(LZY): 这里自己实现的softmax不够精度，先用torch的版本
  return torch.softmax(x, dim=axis)


def _quant_linear(
  x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, kind: str | None
) -> torch.Tensor | None:
  """The `quant` backend, or None when the shapes fall outside the kernels.

  `kind` comes from the model layer: `"qkv"` (attention q/k/v) and `"head"`
  (LM head) take the W8A16 in-kernel-dequant tiles with fp16/bf16 activations,
  because those weights are never re-used at prefill-sized batches and the fp16
  tensor-core path is the fast one there. Everything else (`"dense"` or None:
  o_proj, gate_up, down) takes W8A8: the activation is quantized per token and
  the int8 tensor cores do the reduction. Both paths keep the weight as int8
  plus per-channel scales only.

  Returns None when the tensor is not on CUDA, is not fp16/bf16, is not a
  contiguous `[N, K]` weight with a `K` multiple of 16, or has an unquantizable
  shape; the caller then falls back to cuBLAS.
  """
  from kernels import ops

  rows = x.numel() // x.shape[-1] if x.ndim > 1 else x.shape[0]
  if not (
    x.is_cuda
    and x.dtype in (torch.float16, torch.bfloat16)
    and weight.is_contiguous()
    and weight.shape[-1] % 16 == 0
  ):
    return None

  key = (weight.data_ptr(), tuple(weight.shape), weight.dtype)
  entry = _QUANT_WEIGHTS.get(key)
  if entry is None:
    qweight, scales = ops.quantize_weight_int8(weight)
    entry = (qweight, scales, weight)
    _QUANT_WEIGHTS[key] = entry
  qweight, scales, _ = entry

  flat = x.reshape(rows, x.shape[-1])
  if not flat.is_contiguous():
    flat = flat.contiguous()
  if kind in ("qkv", "head"):
    out = ops.gemm_dequant(flat, qweight, scales)
  else:
    qx, x_scale = ops.quantize_activation_int8(flat)
    out = ops.gemm_w8a8(qx, qweight, x_scale, scales)
  out = out.reshape(*x.shape[:-1], weight.shape[0])
  if bias is not None:
    out = out + bias
  return out


def quantize_weight_in_place_(module: torch.nn.Module) -> int:
  """把 ``module.weight``（fp16/bf16 的 ``[N, K]``）换成 int8 + per-channel scale。

  量化后 ``module.weight`` 是 int8 参数、``module.weight_scale`` 是 fp16/bf16 的
  ``[N]`` scale；``linear()`` 见到 int8 权重时按 ``kind`` 走 W8A16 / W8A8 内核。
  返回省下的字节数（0 表示形状不满足内核要求，权重保持原样）。

  这是让 4B 文本塔装进 8 GB 的唯一办法：先按 fp16 加载再量化会同时留下两份权重，
  loader 必须在读入每个张量后就地替换，峰值显存只有单个张量。
  """
  weight = getattr(module, "weight", None)
  if weight is None or weight.dtype not in (torch.float16, torch.bfloat16):
    return 0
  if not weight.is_cuda or weight.shape[-1] % 16 != 0 or weight.shape[0] % 8 != 0:
    return 0
  from kernels import ops

  qweight, scales = ops.quantize_weight_int8(weight)
  before = weight.numel() * weight.element_size()
  after = qweight.numel() * qweight.element_size() + scales.numel() * scales.element_size()
  module.weight = torch.nn.Parameter(qweight, requires_grad=False)
  module.weight_scale = scales
  return max(0, before - after)


def clear_quant_weight_cache() -> None:
  """Drop the lazily quantized weight caches (``int8``/``quant`` backends).

  Every entry holds the fp16/bf16 source weight (so a freed address cannot alias a
  stale entry), which keeps a *stopped* engine's weights resident for the whole
  process.  ``LLMEngine.stop()`` calls this so a second engine in the same process
  (benchmarks that build ON/OFF engines) sees the memory.  Clearing is always safe:
  the next forward re-quantizes lazily.
  """
  _INT8_WEIGHTS.clear()
  _QUANT_WEIGHTS.clear()


def linear(
  x: torch.Tensor,
  weight: torch.Tensor,
  bias: torch.Tensor | None = None,
  kind: str | None = None,
  weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
  """Apply a linear transformation to the incoming data: y = xW^T + b

  Args:
      x (torch.Tensor): Input tensor of shape (N, *, in_features).
      weight (torch.Tensor): Weight tensor of shape (out_features, in_features).
      bias (torch.Tensor, optional): Bias tensor of shape (out_features,). Default is None.
      kind (str, optional): Which quant policy to use when
        ``MINIINFER_GEMM_BACKEND=quant``. ``"qkv"`` (attention q/k/v) and
        ``"head"`` (LM head) take the W8A16 in-kernel-dequant path with fp16/bf16
        activations; ``"dense"`` or None (o_proj, gate_up, down) take W8A8 with
        per-token int8 activations. The other backends ignore it.
      weight_scale (torch.Tensor, optional): Per-output-channel scales for an
        **int8** ``weight`` (see ``quantize_linear_weights_``). With an int8
        weight this is required; it also records that the model was loaded
        pre-quantized, which is the only way a 4 B text tower fits in 8 GB.

  Returns:
      torch.Tensor: Output tensor of shape (N, *, out_features).
  """
  if weight.dtype == torch.int8:
    # 加载时量化过的权重（loader 已经把 fp16 权重换成 int8 + per-channel scale）：
    # 走 W8A16 dequant（解码形状 / qkv / head）或 W8A8（prefill 的 dense 投影）。
    from kernels import ops

    if weight_scale is None:
      raise ValueError("int8 weight 需要 per-channel scales（见 quantize_linear_weights_）")
    rows = x.numel() // x.shape[-1] if x.ndim > 1 else x.shape[0]
    flat = x.reshape(rows, x.shape[-1])
    if not flat.is_contiguous():
      flat = flat.contiguous()
    if kind in ("qkv", "head") or rows <= GEMM_INT8_MAX_ROWS:
      out = ops.gemm_dequant(flat, weight, weight_scale)
    else:
      qx, x_scale = ops.quantize_activation_int8(flat)
      out = ops.gemm_w8a8(qx, weight, x_scale, weight_scale)
    out = out.reshape(*x.shape[:-1], weight.shape[0])
    if bias is not None:
      out = out + bias
    return out

  if GEMM_BACKEND == "int8":
    from kernels import ops

    rows = x.numel() // x.shape[-1] if x.ndim > 1 else x.shape[0]
    if (
      x.is_cuda
      and x.dtype in (torch.float16, torch.bfloat16)
      and weight.is_contiguous()
      and x.shape[-1] % 16 == 0
      and weight.shape[0] % 8 == 0
      and rows <= GEMM_INT8_MAX_ROWS
    ):
      key = (weight.data_ptr(), tuple(weight.shape), weight.dtype)
      entry = _INT8_WEIGHTS.get(key)
      if entry is None:
        qweight, scales = ops.quantize_weight_int8(weight)
        entry = (qweight, scales, weight)
        _INT8_WEIGHTS[key] = entry
      flat = x.reshape(rows, x.shape[-1])
      if not flat.is_contiguous():
        flat = flat.contiguous()
      out = ops.gemm_int8(flat, entry[0], entry[1]).reshape(*x.shape[:-1], weight.shape[0])
      if bias is not None:
        out = out + bias
      return out

  if GEMM_BACKEND == "quant":
    out = _quant_linear(x, weight, bias, kind)
    if out is not None:
      return out

  # `auto` 只用 cuBLAS（见文件头：自研 GEMM 无实测收益）；`cuda` 显式启用自研内核。
  cuda_gemm = None if GEMM_BACKEND in ("torch", "quant", "auto") else _cuda_gemm()
  if cuda_gemm is not None:
    rows = x.numel() // x.shape[-1] if x.ndim > 1 else x.shape[0]
    dtype_ok = x.dtype in (torch.float16, torch.bfloat16)
    shape_ok = weight.is_contiguous() and x.shape[-1] % 8 == 0 and weight.shape[0] % 8 == 0
    selected = dtype_ok and shape_ok and x.is_cuda
    if selected:
      flat = x.reshape(rows, x.shape[-1])
      if not flat.is_contiguous():
        flat = flat.contiguous()
      out = cuda_gemm(flat, weight)
      out = out.reshape(*x.shape[:-1], weight.shape[0])
      if bias is not None:
        out = out + bias
      return out

  y = torch.matmul(x, weight.t())
  if bias is not None:
    y += bias
  return y
