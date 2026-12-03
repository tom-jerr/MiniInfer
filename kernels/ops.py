"""Thin PyTorch-facing wrappers around the framework-neutral TVM-FFI module."""

import os

import torch

from ._ffi import is_available, load_kernels


def store_kv_cache(
  key_cache: torch.Tensor,
  value_cache: torch.Tensor,
  indices: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
) -> None:
  """Scatter K/V rows into valid physical cache slots on the current CUDA stream."""
  load_kernels().store_kv_cache(key_cache, value_cache, indices, key, value)


def rope(
  q: torch.Tensor,
  k: torch.Tensor,
  cos_sin_cache: torch.Tensor,
  positions: torch.Tensor,
  rotary_dim: int | None = None,
  is_neox_style: bool = True,
) -> None:
  """Rotate `q`/`k` in place with the fused CuTe RoPE kernel.

  `cos_sin_cache` is `[max_position, head_dim]` with the first half cos and the
  second half sin, matching `RotaryEmbedding`; `positions` is int32/int64.  The
  kernel picks its template instantiation from (dtype, head_dim, style, index
  type); the common `rotary_dim == head_dim` case takes the vectorized path.
  """
  head_dim = q.shape[-1]
  load_kernels().rope(
    q,
    k,
    cos_sin_cache,
    positions,
    int(head_dim if rotary_dim is None else rotary_dim),
    bool(is_neox_style),
  )


#: Row count below which the bandwidth-oriented GEMV beats the tensor-core
#: path.  Overridable per call (tests exercise both) or by env for A/B runs.
GEMV_MAX_ROWS = int(os.environ.get("MINIINFER_GEMM_GEMV_MAX_ROWS", "32"))


def gemm(x: torch.Tensor, weight: torch.Tensor, gemv_max_rows: int | None = None) -> torch.Tensor:
  """Linear layer GEMM against an nn.Linear weight: `x @ weight.T` -> `[M, N]`.

  `x` is `[M, K]` and `weight` is `[N, K]`, both contiguous fp16/bf16; `K` and
  `N` must be multiples of 8.  Rows up to `gemv_max_rows` take the streaming
  GEMV, the rest the CUTLASS 3.x tensor-core collective with residue tiles.
  """
  if x.ndim != 2 or weight.ndim != 2:
    raise ValueError("gemm expects 2-D tensors")
  if x.shape[1] != weight.shape[1]:
    raise ValueError(f"gemm reduction mismatch: {tuple(x.shape)} @ {tuple(weight.shape)}.T")
  if x.shape[1] % 8 or weight.shape[0] % 8:
    raise ValueError("gemm requires K and N to be multiples of 8")
  output = torch.empty(x.shape[0], weight.shape[0], device=x.device, dtype=x.dtype)
  rows = GEMV_MAX_ROWS if gemv_max_rows is None else int(gemv_max_rows)
  load_kernels().gemm(x, weight, output, rows)
  return output


def quantize_weight_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-output-channel symmetric int8 quantization of an nn.Linear weight.

  Returns `(qweight, scales)`: `qweight` is int8 `[N, K]` and `scales` is `[N]` in
  the weight's own dtype with `weight[n] ~= qweight[n] * scales[n]`.  Row-wise
  amax keeps the dynamic range of each output channel; `gemm_int8` requires the
  scales to carry the activation dtype.
  """
  if weight.ndim != 2:
    raise ValueError("quantize_weight_int8 expects an [N, K] weight")
  if weight.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("quantize_weight_int8 requires an fp16 or bf16 weight")
  amax = weight.detach().abs().amax(dim=1).clamp_min(1e-8)
  scales = (amax / 127.0).to(weight.dtype)
  qweight = torch.round(weight.detach().float() / scales.float()[:, None]).clamp(-127, 127)
  return qweight.to(torch.int8), scales


def gemm_int8(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
  """W8A16 linear layer: `x @ (qweight * scales).T` with int8 weight storage.

  `x` is `[M, K]` fp16/bf16 contiguous, `qweight` is int8 `[N, K]` (K a multiple
  of 16) and `scales` is `[N]` in the activation dtype.  Weight bytes are halved
  relative to the fp16 GEMM, which is the point for decode-bound shapes.
  """
  if x.ndim != 2 or qweight.ndim != 2 or scales.ndim != 1:
    raise ValueError("gemm_int8 expects x[M,K], qweight[N,K] and scales[N]")
  if qweight.dtype != torch.int8:
    raise ValueError("gemm_int8 requires an int8 qweight")
  if x.shape[1] != qweight.shape[1] or scales.shape[0] != qweight.shape[0]:
    raise ValueError("gemm_int8: shape mismatch between x, qweight and scales")
  if x.shape[1] % 16 or qweight.shape[0] % 8:
    raise ValueError("gemm_int8 requires K to be a multiple of 16 and N of 8")
  output = torch.empty(x.shape[0], qweight.shape[0], device=x.device, dtype=x.dtype)
  load_kernels().gemm_int8(x, qweight, scales, output)
  return output


def quantize_activation_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-token symmetric int8 quantization of an activation matrix.

  `x` is `[M, K]` fp16/bf16; returns `(qx, x_scale)` with `qx` int8 `[M, K]` and
  `x_scale` `[M]` in the activation dtype, such that `x ~= qx * x_scale[:, None]`.
  Row-wise amax is the "per token" half of W8A8: every row keeps its own dynamic
  range, so one outlier token cannot crush the rest of the batch.
  """
  if x.ndim != 2:
    raise ValueError("quantize_activation_int8 expects an [M, K] activation")
  if x.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("quantize_activation_int8 requires an fp16 or bf16 activation")
  amax = x.detach().abs().amax(dim=1).clamp_min(1e-8)
  x_scale = (amax / 127.0).to(x.dtype)
  qx = torch.round(x.detach().float() / x_scale.float()[:, None]).clamp(-127, 127)
  return qx.to(torch.int8), x_scale


#: Row count below which the ``__dp4a`` GEMV beats the int8 tensor-core path.
#: Measured on the target shapes the tiles win from M=1 up (1.4-3.4x), so the
#: GEMV bucket is off by default; it stays selectable for odd/small problems.
W8A8_GEMV_MAX_ROWS = int(os.environ.get("MINIINFER_GEMM_W8A8_GEMV_MAX_ROWS", "0"))

#: Row count below which the existing W8A16 GEMV wins over the dequant tiles
#: (measured crossover on lm_head shapes is between M=2 and M=8).
DEQUANT_GEMV_MAX_ROWS = int(os.environ.get("MINIINFER_GEMM_DEQUANT_GEMV_MAX_ROWS", "4"))


def gemm_w8a8(
  x_int8: torch.Tensor,
  qweight: torch.Tensor,
  x_scale: torch.Tensor,
  w_scale: torch.Tensor,
  gemv_max_rows: int | None = None,
) -> torch.Tensor:
  """W8A8 linear layer: `(x_int8 * x_scale[:, None]) @ (qweight * w_scale).T`.

  `x_int8` is `[M, K]` int8 with per-token `x_scale[M]`, `qweight` is `[N, K]`
  int8 with per-channel `w_scale[N]` (see `quantize_activation_int8` and
  `quantize_weight_int8`); both scales carry the output dtype (fp16/bf16), `K`
  is a multiple of 16.  The int8 tensor core accumulates in int32, so the only
  rounding is the fp16/bf16 cast of `acc * x_scale[m] * w_scale[n]`.  Rows up to
  `gemv_max_rows` take the `__dp4a` GEMV, the rest the int8 tensor-core tiles.
  """
  if x_int8.ndim != 2 or qweight.ndim != 2 or x_scale.ndim != 1 or w_scale.ndim != 1:
    raise ValueError("gemm_w8a8 expects x[M,K], qweight[N,K], x_scale[M] and w_scale[N]")
  if x_int8.dtype != torch.int8 or qweight.dtype != torch.int8:
    raise ValueError("gemm_w8a8 requires int8 activations and weights")
  if x_scale.dtype != w_scale.dtype or x_scale.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError(
      f"gemm_w8a8 requires fp16/bf16 scales of one dtype "
      f"(x_scale={x_scale.dtype}, w_scale={w_scale.dtype})"
    )
  m, k = x_int8.shape
  n = qweight.shape[0]
  if qweight.shape[1] != k or x_scale.shape[0] != m or w_scale.shape[0] != n:
    raise ValueError("gemm_w8a8: shape mismatch between x, qweight and the scales")
  if k % 16:
    raise ValueError("gemm_w8a8 requires K to be a multiple of 16")
  output = torch.empty(m, n, device=x_int8.device, dtype=x_scale.dtype)
  rows = W8A8_GEMV_MAX_ROWS if gemv_max_rows is None else int(gemv_max_rows)
  load_kernels().gemm_w8a8(x_int8, qweight, x_scale, w_scale, output, rows)
  return output


def gemm_dequant(
  x: torch.Tensor,
  qweight: torch.Tensor,
  scales: torch.Tensor,
  gemv_max_rows: int | None = None,
) -> torch.Tensor:
  """W8A16 tiled: `x @ (qweight * scales).T` with the weight dequantized inside.

  `x` is `[M, K]` fp16/bf16, `qweight` int8 `[N, K]` (K a multiple of 16) and
  `scales` is `[N]` in the activation dtype.  The tiled kernel stages the weight
  as int8, folds `scales` into the int8 -> fp16/bf16 conversion and runs the
  fp16/bf16 tensor cores, which is what makes int8 weights usable at prefill M
  (the bandwidth GEMV in `gemm_int8` is ~0.07x there).  Below `gemv_max_rows`
  rows the W8A16 GEMV already wins and is used instead.
  """
  if x.ndim != 2 or qweight.ndim != 2 or scales.ndim != 1:
    raise ValueError("gemm_dequant expects x[M,K], qweight[N,K] and scales[N]")
  if qweight.dtype != torch.int8:
    raise ValueError("gemm_dequant requires an int8 qweight")
  if x.shape[1] != qweight.shape[1] or scales.shape[0] != qweight.shape[0]:
    raise ValueError("gemm_dequant: shape mismatch between x, qweight and scales")
  if scales.dtype != x.dtype:
    raise ValueError(
      f"gemm_dequant requires the scales to carry the activation dtype "
      f"(x={x.dtype}, scales={scales.dtype})"
    )
  if x.shape[1] % 16:
    raise ValueError("gemm_dequant requires K to be a multiple of 16")
  rows = DEQUANT_GEMV_MAX_ROWS if gemv_max_rows is None else int(gemv_max_rows)
  # The W8A16 GEMV wants N to be a multiple of 8; the tiles handle any N, so a
  # ragged N falls through to them instead of failing the shape check.
  if x.shape[0] <= rows and qweight.shape[0] % 8 == 0:
    return gemm_int8(x, qweight, scales)
  output = torch.empty(x.shape[0], qweight.shape[0], device=x.device, dtype=x.dtype)
  load_kernels().gemm_dequant(x, qweight, scales, output)
  return output


def quantize_kv_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """Per-(token, kv-head) symmetric int8 quantization of K/V rows.

  `tensor` is `[..., head_dim]` fp16/bf16 (typically `[tokens, kv_heads,
  head_dim]`); returns `(qint8, scales)` with `scales` fp32 of shape
  `tensor.shape[:-1]` such that `tensor ~= qint8 * scales[..., None]`.  The
  scale is `amax / 127` (0 for an all-zero row) and
  `q = clamp(round(x * (127 / amax)), -127, 127)` — the exact rule the CUDA
  `store_kv_cache_int8` applies.
  """
  if tensor.ndim < 1:
    raise ValueError("quantize_kv_int8 expects a tensor with a trailing head_dim")
  if tensor.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("quantize_kv_int8 requires an fp16 or bf16 tensor")
  values = tensor.detach().float()
  amax = values.abs().amax(dim=-1)
  nonzero = amax > 0
  # Divide in fp64 and round once: that reproduces the kernel's IEEE fp32
  # division, where `amax / 127` would instead become a multiply by an fp32
  # reciprocal of 127 (one ULP off).
  amax64 = amax.double()
  zero64 = torch.zeros_like(amax64)
  scales = torch.where(nonzero, amax64 / 127.0, zero64).to(torch.float32)
  inverse = torch.where(nonzero, 127.0 / amax64, zero64).float()
  quantized = torch.round(values * inverse.unsqueeze(-1)).clamp(-127, 127)
  return quantized.to(torch.int8), scales


def store_kv_cache_int8(
  k_cache: torch.Tensor,
  k_scales: torch.Tensor,
  v_cache: torch.Tensor,
  v_scales: torch.Tensor,
  indices: torch.Tensor,
  key: torch.Tensor,
  value: torch.Tensor,
) -> None:
  """Quantize K/V rows to int8 and scatter them into the paged cache.

  `key`/`value` are `[tokens, kv_heads, head_dim]` fp16/bf16, `indices` are the
  target slots `[tokens]`, `k_cache`/`v_cache` are int8 `[slots, kv_heads,
  head_dim]` and `k_scales`/`v_scales` are fp32 `[slots, kv_heads]`.  Each
  `(slot, kv_head)` row gets its own absmax scale (see `quantize_kv_int8`).
  """
  if key.shape != value.shape:
    raise ValueError("store_kv_cache_int8 requires key and value to share a shape")
  if key.ndim != 3:
    raise ValueError("store_kv_cache_int8 expects key/value as [tokens, kv_heads, head_dim]")
  if key.dtype not in (torch.float16, torch.bfloat16) or value.dtype != key.dtype:
    raise ValueError("store_kv_cache_int8 requires fp16/bf16 key and value of the same dtype")
  if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
    raise ValueError("store_kv_cache_int8 requires int8 caches")
  if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
    raise ValueError("store_kv_cache_int8 requires fp32 scales")
  load_kernels().store_kv_cache_int8(k_cache, k_scales, v_cache, v_scales, indices, key, value)


def attention_kv_int8(
  q: torch.Tensor,
  k_cache: torch.Tensor,
  v_cache: torch.Tensor,
  k_scales: torch.Tensor,
  v_scales: torch.Tensor,
  page_table: torch.Tensor,
  seq_lens: torch.Tensor,
  page_size: int = 16,
  softmax_scale: float | None = None,
  splits: int | None = None,
  workspace: torch.Tensor | None = None,
) -> torch.Tensor:
  """Decode attention (one query token per request) over an int8 paged KV cache.

  `q` is `[requests, q_heads, head_dim]` fp16/bf16, the caches are int8
  `[slots, kv_heads, head_dim]` with fp32 `[slots, kv_heads]` scales,
  `page_table` is int32 `[requests, max_pages]` holding the physical page of
  each logical page (page 0 is reserved, never referenced) and `seq_lens` is
  int32 `[requests]`.  Only `ceil(seq_len / page_size)` pages and the first
  `seq_len % page_size` rows of the last one are read.  Returns
  `[requests, q_heads, head_dim]`; `softmax_scale` defaults to
  `1 / sqrt(head_dim)`.  GQA is supported (`q_heads % kv_heads == 0`), with the
  query heads of one KV head sharing a single tile load.

  `splits` splits each request's sequence across that many warps and merges the
  online-softmax states in a second kernel; `None` picks it from the batch size
  (small batches cannot fill the device with one warp per KV head). Splitting
  needs an fp32 `workspace` of `requests * kv_heads * splits *
  (q_heads // kv_heads) * (32 * head_dim // 32 + 2)` elements, allocated per call
  when not supplied.

  `q` must be contiguous within each row but may carry a row stride (the fused
  qkv split hands us such a view); the returned `out` is always compact.
  """
  if q.ndim != 3:
    raise ValueError("attention_kv_int8 expects q as [requests, q_heads, head_dim]")
  if q.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("attention_kv_int8 requires an fp16 or bf16 query")
  if page_table.dtype != torch.int32 or seq_lens.dtype != torch.int32:
    raise ValueError("attention_kv_int8 requires int32 page_table and seq_lens")
  if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
    raise ValueError("attention_kv_int8 requires int8 caches")
  if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
    raise ValueError("attention_kv_int8 requires fp32 scales")
  workspace = _attention_workspace(q, k_cache, page_table, splits, workspace)
  # out 必须紧凑：q 允许是行间带 stride 的视图（融合 qkv 切分），内核按紧凑布局写回。
  out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
  load_kernels().attention_kv_int8(
    q,
    k_cache,
    v_cache,
    k_scales,
    v_scales,
    page_table,
    seq_lens,
    out,
    workspace,
    int(page_size),
    float(softmax_scale) if softmax_scale is not None else 0.0,
    0 if splits is None else int(splits),
  )
  return out


def _attention_workspace(
  q: torch.Tensor,
  k_cache: torch.Tensor,
  page_table: torch.Tensor,
  splits: int | None,
  workspace: torch.Tensor | None,
) -> torch.Tensor:
  """Partial-state buffer for sequence splitting (empty when `splits == 1`).

  Must mirror `attention_kv::AutoSplits` in `kv_int8.cu`: auto splitting grows
  with the page-table width and with the item count.
  """
  if splits == 1:
    return workspace if workspace is not None else torch.empty(0, device=q.device)
  if workspace is not None:
    return workspace
  group = q.shape[1] // k_cache.shape[1]
  items = q.shape[0] * k_cache.shape[1]
  if splits is None:
    splits = min(64, max((page_table.shape[1] + 7) // 8, -(-96 // items), 1))
  state_stride = group * (q.shape[2] + 2)
  return torch.empty(items * splits * state_stride, device=q.device, dtype=torch.float32)


def attention_kv_f16(
  q: torch.Tensor,
  k_cache: torch.Tensor,
  v_cache: torch.Tensor,
  page_table: torch.Tensor,
  seq_lens: torch.Tensor,
  page_size: int = 16,
  softmax_scale: float | None = None,
  splits: int | None = None,
  workspace: torch.Tensor | None = None,
) -> torch.Tensor:
  """Same paged decode attention over a 16-bit cache (the int8 bandwidth control).

  Identical tiling, masking and sequence splitting to `attention_kv_int8`, but
  the cache holds fp16/bf16 rows and no scales, which isolates the width of the
  K/V stream.
  """
  if q.ndim != 3:
    raise ValueError("attention_kv_f16 expects q as [requests, q_heads, head_dim]")
  if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
    raise ValueError("attention_kv_f16 requires the cache to share the query dtype")
  workspace = _attention_workspace(q, k_cache, page_table, splits, workspace)
  # out 必须紧凑：q 允许是行间带 stride 的视图（融合 qkv 切分），内核按紧凑布局写回。
  out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
  load_kernels().attention_kv_f16(
    q,
    k_cache,
    v_cache,
    page_table,
    seq_lens,
    out,
    workspace,
    int(page_size),
    float(softmax_scale) if softmax_scale is not None else 0.0,
    0 if splits is None else int(splits),
  )
  return out


def attention_kv_int8_extend(
  q: torch.Tensor,
  k_cache: torch.Tensor,
  v_cache: torch.Tensor,
  k_scales: torch.Tensor,
  v_scales: torch.Tensor,
  qo_indptr: torch.Tensor,
  page_table: torch.Tensor,
  seq_lens: torch.Tensor,
  page_size: int = 16,
  softmax_scale: float | None = None,
) -> torch.Tensor:
  """Causal extend attention (several query rows per request) over an int8 paged KV cache.

  `q` is `[total_q, q_heads, head_dim]` fp16/bf16 and holds the requests back to
  back: request `i` owns the query rows `[qo_indptr[i], qo_indptr[i + 1])`, and
  row `j` of that range sits at absolute KV position `prefix_i + j` with
  `prefix_i = seq_lens[i] - (qo_indptr[i + 1] - qo_indptr[i])`.  Row `j` attends
  to the KV positions `[0, prefix_i + j]` (strictly causal) through the pages of
  `page_table[i]` (`int32 [requests, max_pages]`, physical page per logical page;
  page 0 is a sentinel and is never addressed), so only
  `ceil(seq_lens[i] / page_size)` pages and the first `seq_lens[i] % page_size`
  rows of the last one are read.  `seq_lens` is `int32 [requests]` holding the
  full KV length `prefix + q_len` of each request.

  The caches are int8 `[slots, kv_heads, head_dim]` with fp32 `[slots, kv_heads]`
  scales holding `k_dequant = k_int8 * scale[slot, kv_head]`; the score is
  `(q @ k_dequant^T) * softmax_scale` (default `1 / sqrt(head_dim)`) and the fp32
  softmax output is written back as `[total_q, q_heads, head_dim]`.  GQA is
  supported (`q_heads % kv_heads == 0`).

  Query rows of one request are tiled: the `(row, head)` pairs of a tile share a
  single pass over the request's K/V pages, so the traffic stays at one prefix
  per pair tile instead of one prefix per query row.

  `q` must be contiguous within each row but may carry a row stride (the fused
  qkv split hands us such a view); the returned `out` is always compact.
  """
  if q.ndim != 3:
    raise ValueError("attention_kv_int8_extend expects q as [total_q, q_heads, head_dim]")
  if q.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("attention_kv_int8_extend requires an fp16 or bf16 query")
  if (
    qo_indptr.dtype != torch.int32
    or page_table.dtype != torch.int32
    or seq_lens.dtype != torch.int32
  ):
    raise ValueError("attention_kv_int8_extend requires int32 qo_indptr/page_table/seq_lens")
  if k_cache.dtype != torch.int8 or v_cache.dtype != torch.int8:
    raise ValueError("attention_kv_int8_extend requires int8 caches")
  if k_scales.dtype != torch.float32 or v_scales.dtype != torch.float32:
    raise ValueError("attention_kv_int8_extend requires fp32 scales")
  # out 必须紧凑：q 允许是行间带 stride 的视图（融合 qkv 切分），内核按紧凑布局写回。
  out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
  load_kernels().attention_kv_int8_extend(
    q,
    k_cache,
    v_cache,
    k_scales,
    v_scales,
    qo_indptr,
    page_table,
    seq_lens,
    out,
    int(page_size),
    float(softmax_scale) if softmax_scale is not None else 0.0,
  )
  return out


def vector_add(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
  """Add two CUDA tensors using the TVM-FFI example kernel."""
  output = torch.empty_like(lhs)
  load_kernels().vector_add(output, lhs, rhs)
  return output


__all__ = [
  "attention_kv_f16",
  "attention_kv_int8",
  "attention_kv_int8_extend",
  "gemm",
  "gemm_dequant",
  "gemm_int8",
  "gemm_w8a8",
  "is_available",
  "quantize_activation_int8",
  "quantize_kv_int8",
  "quantize_weight_int8",
  "rope",
  "store_kv_cache",
  "store_kv_cache_int8",
  "vector_add",
]
