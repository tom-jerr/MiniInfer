import pytest
import torch

from kernels import is_available, ops, store_kv_cache, vector_add

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or not is_available(),
  reason="compiled MiniInfer CUDA kernels are unavailable",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(1, 8, 128), (17, 3, 65)])
def test_store_kv_cache(dtype, index_dtype, shape):
  tokens, heads, head_dim = shape
  capacity = 64
  indices = torch.randperm(capacity, device="cuda")[:tokens].to(index_dtype)
  key = torch.randn(shape, device="cuda", dtype=dtype)
  value = torch.randn_like(key)
  key_cache = torch.zeros((capacity, heads, head_dim), device="cuda", dtype=dtype)
  value_cache = torch.zeros_like(key_cache)

  store_kv_cache(key_cache, value_cache, indices, key, value)

  torch.testing.assert_close(key_cache[indices.long()], key)
  torch.testing.assert_close(value_cache[indices.long()], value)


def test_store_kv_cache_uses_current_stream():
  stream = torch.cuda.Stream()
  key = torch.empty((8, 8, 128), device="cuda", dtype=torch.bfloat16)
  value = torch.empty_like(key)
  key_cache = torch.zeros((32, 8, 128), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.zeros_like(key_cache)
  indices = torch.arange(8, device="cuda", dtype=torch.int32) + 3

  with torch.cuda.stream(stream):
    key.fill_(4)
    value.fill_(7)
    store_kv_cache(key_cache, value_cache, indices, key, value)
  torch.cuda.current_stream().wait_stream(stream)

  torch.testing.assert_close(key_cache[indices.long()], torch.full_like(key, 4))
  torch.testing.assert_close(value_cache[indices.long()], torch.full_like(value, 7))


def test_store_kv_cache_qkv_split_views():
  tokens = 8
  qkv = torch.randn((tokens, (16 + 8 + 8) * 128), device="cuda", dtype=torch.bfloat16)
  _, key_flat, value_flat = qkv.split([16 * 128, 8 * 128, 8 * 128], dim=-1)
  key = key_flat.view(tokens, 8, 128)
  value = value_flat.view(tokens, 8, 128)
  assert not key.is_contiguous()
  assert not value.is_contiguous()
  key_cache = torch.zeros((32, 8, 128), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.zeros_like(key_cache)
  indices = torch.arange(tokens, device="cuda", dtype=torch.int32) + 3

  store_kv_cache(key_cache, value_cache, indices, key, value)

  torch.testing.assert_close(key_cache[indices.long()], key)
  torch.testing.assert_close(value_cache[indices.long()], value)


def test_store_kv_cache_cuda_graph_replay():
  key = torch.randn((4, 8, 128), device="cuda", dtype=torch.bfloat16)
  value = torch.randn_like(key)
  key_cache = torch.zeros((16, 8, 128), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.zeros_like(key_cache)
  indices = torch.tensor([2, 4, 6, 8], device="cuda", dtype=torch.int32)
  graph = torch.cuda.CUDAGraph()

  store_kv_cache(key_cache, value_cache, indices, key, value)
  torch.cuda.synchronize()
  with torch.cuda.graph(graph):
    store_kv_cache(key_cache, value_cache, indices, key, value)

  key.fill_(9)
  value.fill_(11)
  graph.replay()
  torch.cuda.synchronize()
  torch.testing.assert_close(key_cache[indices.long()], torch.full_like(key, 9))
  torch.testing.assert_close(value_cache[indices.long()], torch.full_like(value, 11))


def test_vector_add():
  lhs = torch.randn(4096, device="cuda", dtype=torch.float16)
  rhs = torch.randn_like(lhs)
  torch.testing.assert_close(vector_add(lhs, rhs), lhs + rhs)


# ============================== RoPE (CuTe) ==============================


def _rope_reference(q, k, cos_sin_cache, positions, rotary_dim, neox):
  """Reference rotation over the `[cos | sin]` cache layout, in float32."""
  half_cache = cos_sin_cache.shape[-1] // 2
  cos_sin = cos_sin_cache.index_select(0, positions)
  cos = cos_sin[..., : rotary_dim // 2].float().unsqueeze(1)
  sin = cos_sin[..., half_cache : half_cache + rotary_dim // 2].float().unsqueeze(1)
  rotated = []
  for buffer in (q, k):
    value = buffer.float()
    head, tail = value[..., :rotary_dim], value[..., rotary_dim:]
    if neox:
      lo, hi = head[..., : rotary_dim // 2], head[..., rotary_dim // 2 :]
      head = torch.cat((lo * cos - hi * sin, hi * cos + lo * sin), dim=-1)
    else:
      even, odd = head[..., 0::2], head[..., 1::2]
      head = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)
    rotated.append(torch.cat((head, tail), dim=-1).to(buffer.dtype))
  return rotated


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("neox", [True, False])
@pytest.mark.parametrize("partial", [False, True])
def test_rope_matches_the_reference(dtype, head_dim, neox, partial):
  """Every dispatch instantiation must agree with the torch definition."""
  from kernels import rope

  tokens, q_heads, kv_heads = 7, 8, 4
  rotary_dim = head_dim // 2 if partial else head_dim
  torch.manual_seed(0)
  q = torch.randn(tokens, q_heads, head_dim, device="cuda", dtype=dtype)
  k = torch.randn(tokens, kv_heads, head_dim, device="cuda", dtype=dtype)
  cache = torch.randn(321, head_dim, device="cuda", dtype=dtype) * 0.5
  positions = torch.randint(0, 321, (tokens,), device="cuda", dtype=torch.int64)

  want_q, want_k = _rope_reference(q.clone(), k.clone(), cache, positions, rotary_dim, neox)
  rope(q, k, cache, positions, rotary_dim, neox)

  tolerance = 4e-2 if dtype == torch.bfloat16 else 2e-2
  torch.testing.assert_close(q.float(), want_q.float(), atol=tolerance, rtol=tolerance)
  torch.testing.assert_close(k.float(), want_k.float(), atol=tolerance, rtol=tolerance)


def test_rope_accepts_int32_positions_and_the_current_stream():
  from kernels import rope

  tokens, head_dim = 4, 128
  positions = torch.arange(tokens, device="cuda", dtype=torch.int32)
  q = torch.randn(tokens, 2, head_dim, device="cuda", dtype=torch.float16)
  k = torch.randn(tokens, 2, head_dim, device="cuda", dtype=torch.float16)
  cache = torch.randn(64, head_dim, device="cuda", dtype=torch.float16)
  want_q, want_k = _rope_reference(q.clone(), k.clone(), cache, positions.long(), head_dim, True)

  stream = torch.cuda.Stream()
  with torch.cuda.stream(stream):
    rope(q, k, cache, positions, head_dim, True)
  torch.cuda.current_stream().wait_stream(stream)

  torch.testing.assert_close(q, want_q)
  torch.testing.assert_close(k, want_k)


# ====================== store_kv_cache CuTe row dispatch ======================


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("row_elems", [256, 512, 1024, 2048, 4096])
def test_store_kv_cache_uses_the_cute_row_instantiations(dtype, row_elems):
  """Row widths in the CuTe table take the specialized kernel and stay exact."""
  if row_elems % 128 != 0:
    pytest.skip("row width is not a (heads x head_dim) shape")
  heads, head_dim = 8, row_elems // 8
  tokens, capacity = 6, 32
  torch.manual_seed(0)
  key = torch.randn(tokens, heads, head_dim, device="cuda", dtype=dtype)
  value = torch.randn_like(key)
  key_cache = torch.zeros(capacity, heads, head_dim, device="cuda", dtype=dtype)
  value_cache = torch.zeros_like(key_cache)
  indices = torch.randperm(capacity, device="cuda")[:tokens].to(torch.int32)

  store_kv_cache(key_cache, value_cache, indices, key, value)

  torch.testing.assert_close(key_cache[indices.long()], key)
  torch.testing.assert_close(value_cache[indices.long()], value)


# GEMM: rows up to ``gemv_max_rows`` take the streaming GEMV, the rest the
# CUTLASS collective; both must agree with cuBLAS for residue and bucket shapes.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [
  (1, 1024, 1024),   # batch 1: single row accumulator
  (3, 1032, 1024),   # residue N, odd rows
  (16, 1024, 1024),  # full decode batch
  (33, 4096, 1024),  # just past the GEMV buckets
  (65, 1024, 1032),  # residue K, first tensor-core tile
  (129, 2048, 1024), # residue M tile
])
def test_gemm_matches_cublas(dtype, shape):
  m, n, k = shape
  torch.manual_seed(0)
  x = torch.randn(m, k, device="cuda", dtype=dtype)
  weight = torch.randn(n, k, device="cuda", dtype=dtype) * 0.02
  reference = x @ weight.t()

  for gemv_max_rows in (64, 0):  # GEMV path, then tensor-core path
    out = ops.gemm(x, weight, gemv_max_rows=gemv_max_rows)
    torch.testing.assert_close(out, reference, rtol=2e-2 if dtype == torch.bfloat16 else 2e-3,
                               atol=2e-2 if dtype == torch.bfloat16 else 2e-3)


def test_gemm_rejects_unaligned_reduction():
  x = torch.randn(8, 6, device="cuda", dtype=torch.float16)
  weight = torch.randn(16, 6, device="cuda", dtype=torch.float16)
  with pytest.raises(ValueError):
    ops.gemm(x, weight)


def test_linear_dispatch_auto_is_cublas_and_cuda_opts_in(monkeypatch):
  """`auto` never uses the CuTe path (no measured win over cuBLAS); `cuda` opts in."""
  from miniinfer.layers import linear as linear_module

  calls = []

  def spy(x, weight, gemv_max_rows=None):
    calls.append(tuple(x.shape))
    return x @ weight.t()

  monkeypatch.setattr(linear_module, "_cuda_gemm", lambda: spy)
  monkeypatch.setattr(linear_module, "GEMM_BACKEND", "auto")
  weight = torch.randn(64, 32, device="cuda", dtype=torch.float16)

  small = torch.randn(8, 32, device="cuda", dtype=torch.float16)
  big = torch.randn(64, 32, device="cuda", dtype=torch.float16)
  linear_module.linear(small, weight)
  linear_module.linear(big, weight)

  assert calls == [], calls

  monkeypatch.setattr(linear_module, "GEMM_BACKEND", "cuda")
  linear_module.linear(small, weight)
  assert calls[-1] == (8, 32)
  linear_module.linear(big, weight)
  assert calls[-1] == (64, 32)


def test_linear_flattens_higher_rank_input(monkeypatch):
  from miniinfer.layers import linear as linear_module

  calls = []

  def spy(x, weight, gemv_max_rows=None):
    calls.append(tuple(x.shape))
    return x @ weight.t()

  monkeypatch.setattr(linear_module, "_cuda_gemm", lambda: spy)
  monkeypatch.setattr(linear_module, "GEMM_BACKEND", "cuda")
  weight = torch.randn(16, 32, device="cuda", dtype=torch.float16)
  x = torch.randn(4, 6, 32, device="cuda", dtype=torch.float16)

  out = linear_module.linear(x, weight)

  assert calls == [(24, 32)], calls
  assert out.shape == (4, 6, 16)
  torch.testing.assert_close(out, x @ weight.t())



# W8A16: int8 weights + per-channel scales against a dequantize-then-matmul
# reference, so the only error left is fp16 rounding plus accumulation order.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [
  (1, 1024, 1024),
  (16, 4096, 1024),
  (17, 1032, 1040),   # residue N, K a multiple of 16
  (65, 1024, 1024),   # more rows than one row block
  (129, 2048, 1024),
])
def test_gemm_int8_matches_dequantized_reference(dtype, shape):
  m, n, k = shape
  torch.manual_seed(0)
  x = torch.randn(m, k, device="cuda", dtype=dtype) * 0.5
  weight = torch.randn(n, k, device="cuda", dtype=dtype) * 0.05
  qweight, scales = ops.quantize_weight_int8(weight)
  dequantized = (qweight.float() * scales.float()[:, None]).to(dtype)

  out = ops.gemm_int8(x, qweight, scales)
  # Reference accumulates the dequantized weights in fp32 (cuBLAS fp16 path).
  reference = x.float() @ dequantized.float().t()

  # Compare against the *dequantized* weights, not the original ones.
  torch.testing.assert_close(out.float(), reference, rtol=3e-2, atol=3e-2)
  del dequantized


def test_gemm_int8_quantization_error_is_small():
  """Per-channel int8 must stay within one quantization step of fp16 weights."""
  torch.manual_seed(0)
  weight = torch.randn(512, 256, device="cuda", dtype=torch.float16) * 0.02
  qweight, scales = ops.quantize_weight_int8(weight)
  dequantized = (qweight.float() * scales.float()[:, None]).to(torch.float16)
  # Half a step from the rounding itself, plus the shift introduced by storing
  # the scale in fp16 (its own rounding scales the whole channel).
  error = (qweight.float() * scales.float()[:, None] - weight.float()).abs()
  bound = scales.float()[:, None] * 1.0 + 1e-6
  assert (error <= bound).all(), (error / bound).max().item()


# ============== int8 KV cache: quantization + paged decode attention ==============
#
# The int8 cache keeps the engine's paged layout (`[slots, kv_heads, head_dim]`
# with `slot = page * page_size + offset` and page 0 reserved) but stores one
# fp32 absmax scale per `(slot, kv_head)` row.  These tests pin the quantization
# rule, the page-table indexing and both maskings (the page bound
# `ceil(seq_len / page_size)` and the last-page row bound), against a
# dequantize-then-attend fp32 reference.


def _int8_kv_case(dtype, requests, kv_heads, group, head_dim, page_size, seq_lens):
  """Random dense K/V, a scrambled page table and the gathered cache rows."""
  torch.manual_seed(0)
  q_heads = kv_heads * group
  max_pages = max(1, max(-(-length // page_size) for length in seq_lens))
  slots = (max_pages * requests + 4) * page_size
  # Pages are handed out in a scrambled order: a kernel that uses the logical
  # token index as a slot instead of dereferencing the table cannot match.
  pool = torch.randperm(slots // page_size - 1, device="cuda", dtype=torch.int32) + 1
  table = torch.zeros((requests, max_pages), device="cuda", dtype=torch.int32)
  cursor = 0
  for b, length in enumerate(seq_lens):
    need = -(-length // page_size)
    table[b, :need] = pool[cursor:cursor + need]
    cursor += need
  lens = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)

  tokens = max(seq_lens)
  dense_k = torch.randn(requests, tokens, kv_heads, head_dim, device="cuda")
  dense_v = torch.randn_like(dense_k)
  q = torch.randn(requests, q_heads, head_dim, device="cuda", dtype=dtype)

  pairs = [(b, t) for b, length in enumerate(seq_lens) for t in range(length)]
  indices = torch.tensor(
    [int(table[b, t // page_size]) * page_size + t % page_size for b, t in pairs],
    device="cuda", dtype=torch.int32)
  key = torch.stack([dense_k[b, t] for b, t in pairs]).to(dtype)
  value = torch.stack([dense_v[b, t] for b, t in pairs]).to(dtype)
  return q, dense_k, dense_v, key, value, table, lens, indices, slots


def _paged_attention_reference(q, dense_k, dense_v, seq_lens, kv_heads, group, scale=None):
  """fp32 attention over the given (already dequantized) dense K/V."""
  requests, q_heads, head_dim = q.shape
  scale = float(head_dim) ** -0.5 if scale is None else scale
  out = torch.zeros(requests, q_heads, head_dim, device="cuda", dtype=torch.float32)
  for b, length in enumerate(seq_lens):
    if length == 0:
      continue
    k = dense_k[b, :length].float().transpose(0, 1)
    v = dense_v[b, :length].float().transpose(0, 1)
    for h in range(q_heads):
      scores = (q[b, h].float() @ k[h // group].t()) * scale
      out[b, h] = torch.softmax(scores, dim=-1) @ v[h // group]
  return out


def _dequantize_cache(dense_k, dense_v, seq_lens, dtype):
  """Quantize the dense rows exactly like the kernel and dequantize them back."""
  requests, _, kv_heads, head_dim = dense_k.shape
  kd = torch.zeros_like(dense_k)
  vd = torch.zeros_like(dense_v)
  for b, length in enumerate(seq_lens):
    if length == 0:
      continue
    qk, sk = ops.quantize_kv_int8(dense_k[b, :length].to(dtype))
    qv, sv = ops.quantize_kv_int8(dense_v[b, :length].to(dtype))
    kd[b, :length] = qk.float() * sk.float().unsqueeze(-1)
    vd[b, :length] = qv.float() * sv.float().unsqueeze(-1)
  return kd, vd


def _int8_caches(slots, kv_heads, head_dim, indices, key, value):
  """Poisoned int8 cache filled only at the valid slots.

  Every untouched slot holds int8 127 with an fp32 NaN scale, so a kernel that
  reads past the sequence (or ignores the page table and lands on the reserved
  page 0) either produces NaN or visibly wrong logits.
  """
  k_cache = torch.full((slots, kv_heads, head_dim), 127, device="cuda", dtype=torch.int8)
  v_cache = torch.full((slots, kv_heads, head_dim), 127, device="cuda", dtype=torch.int8)
  k_scales = torch.full((slots, kv_heads), float("nan"), device="cuda", dtype=torch.float32)
  v_scales = torch.full((slots, kv_heads), float("nan"), device="cuda", dtype=torch.float32)
  ops.store_kv_cache_int8(k_cache, k_scales, v_cache, v_scales, indices, key, value)
  return k_cache, k_scales, v_cache, v_scales


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [
  (1, 8, 128),
  (17, 3, 128),
  (5, 2, 64),
  (7, 2, 65),   # head_dim outside the 16-byte vector width: scalar fallback
])
def test_store_kv_cache_int8_matches_the_reference(dtype, index_dtype, shape):
  """Each (slot, head) row gets its own absmax scale and a clamped int8 payload."""
  tokens, heads, head_dim = shape
  capacity = 64
  torch.manual_seed(1)
  indices = (torch.randperm(capacity - 16, device="cuda")[:tokens] + 16).to(index_dtype)
  key = torch.randn(shape, device="cuda", dtype=dtype)
  value = torch.randn_like(key)
  # A zero row must quantize to scale 0 / byte 0 instead of dividing by zero.
  key[0, 0] = 0
  value[0, 0] = 0
  k_cache = torch.full((capacity, heads, head_dim), -128, device="cuda", dtype=torch.int8)
  v_cache = torch.full((capacity, heads, head_dim), -128, device="cuda", dtype=torch.int8)
  k_scales = torch.full((capacity, heads), -1.0, device="cuda", dtype=torch.float32)
  v_scales = torch.full((capacity, heads), -1.0, device="cuda", dtype=torch.float32)

  ops.store_kv_cache_int8(k_cache, k_scales, v_cache, v_scales, indices, key, value)

  want_k, want_k_scales = ops.quantize_kv_int8(key)
  want_v, want_v_scales = ops.quantize_kv_int8(value)
  slots = indices.long()
  assert torch.equal(k_scales[slots], want_k_scales)
  assert torch.equal(v_scales[slots], want_v_scales)
  # round-to-nearest can differ from torch.round by one unit on exact ties only
  assert (k_cache[slots].int() - want_k.int()).abs().max() <= 1
  assert (v_cache[slots].int() - want_v.int()).abs().max() <= 1
  assert (k_cache[slots][0, 0] == 0).all() and (k_scales[slots][0, 0] == 0).all()
  # untouched slots keep whatever the caller left there
  keep = torch.ones(capacity, dtype=torch.bool, device="cuda")
  keep[slots] = False
  assert (k_cache[keep] == -128).all() and (k_scales[keep] == -1.0).all()

  # one quantization step is the whole loss bound
  dequantized = k_cache[slots].float() * k_scales[slots].float().unsqueeze(-1)
  step = k_scales[slots].float().unsqueeze(-1)
  assert ((dequantized - key.float()).abs() <= step + 1e-6).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_store_kv_cache_int8_accepts_row_strided_sources(dtype):
  """融合 qkv 的切分视图（行间带 stride）写入：结果必须与紧凑输入逐位一致。"""
  tokens, kv_heads, head_dim, capacity = 6, 2, 64, 64
  key = torch.randn(tokens, kv_heads, head_dim, device="cuda", dtype=dtype)
  value = torch.randn_like(key)
  packed_k = torch.zeros(tokens, 3 * kv_heads, head_dim, device="cuda", dtype=dtype)
  packed_v = torch.zeros_like(packed_k)
  packed_k[:, kv_heads : 2 * kv_heads] = key
  packed_v[:, kv_heads : 2 * kv_heads] = value
  strided_k = packed_k[:, kv_heads : 2 * kv_heads]
  strided_v = packed_v[:, kv_heads : 2 * kv_heads]
  assert strided_k.stride(0) == 3 * kv_heads * head_dim

  indices = torch.arange(16, 16 + tokens, device="cuda", dtype=torch.int32)
  want = _int8_caches(capacity, kv_heads, head_dim, indices, key, value)
  got = _int8_caches(capacity, kv_heads, head_dim, indices, strided_k, strided_v)
  slots = indices.long()
  for expected, actual in zip(want, got):
    # 未写的槽位按构造就是毒值（NaN scale），只比写入的行。
    torch.testing.assert_close(actual[slots], expected[slots], rtol=0, atol=0)


def test_store_kv_cache_int8_rejects_the_wrong_dtypes():
  capacity, heads, head_dim = 32, 2, 128
  indices = torch.arange(4, device="cuda", dtype=torch.int32)
  key = torch.randn(4, heads, head_dim, device="cuda", dtype=torch.float16)
  value = torch.randn_like(key)
  k_scales = torch.zeros(capacity, heads, device="cuda", dtype=torch.float32)
  v_scales = torch.zeros(capacity, heads, device="cuda", dtype=torch.float32)
  fp16_cache = torch.zeros(capacity, heads, head_dim, device="cuda", dtype=torch.float16)
  int8_cache = torch.zeros(capacity, heads, head_dim, device="cuda", dtype=torch.int8)

  with pytest.raises(ValueError):
    ops.store_kv_cache_int8(fp16_cache, k_scales, int8_cache, v_scales, indices, key, value)
  with pytest.raises(ValueError):
    ops.store_kv_cache_int8(int8_cache, k_scales.to(torch.float16), int8_cache, v_scales,
                            indices, key, value)
  with pytest.raises(ValueError):
    ops.store_kv_cache_int8(int8_cache, k_scales, int8_cache, v_scales, indices, key,
                            value.float())


# (requests, kv_heads, group, head_dim, page_size, seq_lens)
ATTENTION_INT8_CASES = [
  (3, 8, 2, 128, 16, [200, 33, 15]),  # several pages / half page / sub page
  (2, 8, 2, 128, 16, [64, 17]),       # exact page multiple, odd tail
  (2, 4, 4, 128, 16, [40, 9]),        # GQA group of four
  (2, 8, 1, 128, 16, [33, 1]),        # MHA
  (2, 8, 2, 64, 16, [70, 8]),
  (1, 2, 2, 256, 16, [50]),
  (2, 2, 1, 128, 8, [20, 5]),         # page smaller than the KV tile
  (2, 2, 2, 128, 32, [70, 33]),       # page larger than the KV tile
  (2, 2, 2, 128, 16, [1, 0]),         # single token and an empty request
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("config", ATTENTION_INT8_CASES)
def test_attention_kv_int8_matches_the_dequantized_reference(dtype, config):
  """Decode attention over the int8 cache equals fp32 attention over its dequantized view."""
  requests, kv_heads, group, head_dim, page_size, seq_lens = config
  q, dense_k, dense_v, key, value, table, lens, indices, slots = _int8_kv_case(
    dtype, requests, kv_heads, group, head_dim, page_size, seq_lens)
  k_cache, k_scales, v_cache, v_scales = _int8_caches(slots, kv_heads, head_dim, indices, key,
                                                      value)

  out = ops.attention_kv_int8(q, k_cache, v_cache, k_scales, v_scales, table, lens,
                              page_size=page_size)
  kd, vd = _dequantize_cache(dense_k, dense_v, seq_lens, dtype)
  want = _paged_attention_reference(q, kd, vd, seq_lens, kv_heads, group)

  assert out.shape == q.shape and out.dtype == q.dtype
  assert torch.isfinite(out).all(), "read a poisoned slot (page 0 or past seq_len)"
  tolerance = 2e-2 if dtype == torch.bfloat16 else 5e-3
  torch.testing.assert_close(out.float(), want, rtol=tolerance, atol=tolerance)


def test_attention_kv_int8_masks_the_last_page_rows():
  """Garbage past `seq_len` inside the last page must not reach the output."""
  dtype = torch.float16
  requests, kv_heads, group, head_dim, page_size, seq_lens = 2, 2, 1, 128, 16, [20, 4]
  q, dense_k, dense_v, key, value, table, lens, indices, slots = _int8_kv_case(
    dtype, requests, kv_heads, group, head_dim, page_size, seq_lens)
  clean = _int8_caches(slots, kv_heads, head_dim, indices, key, value)
  baseline = ops.attention_kv_int8(q, clean[0], clean[2], clean[1], clean[3], table, lens,
                                   page_size=page_size)

  # Trash every slot from slot 16 on, then re-store only the valid rows: the
  # unused rows of the last page now hold different bytes and NaN scales.
  dirty = _int8_caches(slots, kv_heads, head_dim, indices, key, value)
  dirty[0][page_size:] = -1
  dirty[2][page_size:] = -1
  dirty[1][page_size:] = 3.0
  dirty[3][page_size:] = 3.0
  dirty[0][indices.long()] = clean[0][indices.long()]
  dirty[2][indices.long()] = clean[2][indices.long()]
  dirty[1][indices.long()] = clean[1][indices.long()]
  dirty[3][indices.long()] = clean[3][indices.long()]

  out = ops.attention_kv_int8(q, dirty[0], dirty[2], dirty[1], dirty[3], table, lens,
                              page_size=page_size)
  assert torch.isfinite(out).all()
  torch.testing.assert_close(out, baseline, rtol=0, atol=0)


def test_attention_kv_int8_quantization_loss_stays_small():
  """End-to-end int8 loss (vs attention over the original fp16 KV) is ~1e-2.

  Measured on this shape: max 1.5e-2 / p99 9e-3 relative to the per-row output
  magnitude (fp16 KV, head_dim 128), consistent with one quantization step per
  element feeding a convex combination.
  """
  dtype = torch.float16
  requests, kv_heads, group, head_dim, page_size, seq_lens = 2, 8, 2, 128, 16, [512, 129]
  q, dense_k, dense_v, key, value, table, lens, indices, slots = _int8_kv_case(
    dtype, requests, kv_heads, group, head_dim, page_size, seq_lens)
  k_cache, k_scales, v_cache, v_scales = _int8_caches(slots, kv_heads, head_dim, indices, key,
                                                      value)
  out = ops.attention_kv_int8(q, k_cache, v_cache, k_scales, v_scales, table, lens,
                              page_size=page_size)
  want = _paged_attention_reference(q, dense_k.to(dtype), dense_v.to(dtype), seq_lens, kv_heads,
                                    group)
  error = (out.float() - want).abs()
  row_scale = want.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
  assert (error / row_scale).max() < 3e-2, (error / row_scale).max().item()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("config", [
  (3, 8, 2, 128, 16, [200, 33, 15]),
  (2, 4, 4, 128, 16, [40, 9]),
  (2, 2, 2, 128, 8, [20, 5]),
])
def test_attention_kv_f16_matches_the_reference(dtype, config):
  """The 16-bit cache control kernel (used for the bandwidth A/B) is exact too."""
  requests, kv_heads, group, head_dim, page_size, seq_lens = config
  q, dense_k, dense_v, key, value, table, lens, indices, slots = _int8_kv_case(
    dtype, requests, kv_heads, group, head_dim, page_size, seq_lens)
  k_cache = torch.full((slots, kv_heads, head_dim), float("nan"), device="cuda", dtype=dtype)
  v_cache = torch.full_like(k_cache, float("nan"))
  k_cache[indices.long()] = key
  v_cache[indices.long()] = value

  out = ops.attention_kv_f16(q, k_cache, v_cache, table, lens, page_size=page_size)
  want = _paged_attention_reference(q, dense_k, dense_v, seq_lens, kv_heads, group)
  assert torch.isfinite(out).all()
  tolerance = 2e-2 if dtype == torch.bfloat16 else 5e-3
  torch.testing.assert_close(out.float(), want, rtol=tolerance, atol=tolerance)


def _row_strided_q(q: torch.Tensor) -> torch.Tensor:
  """把 q 放进一个融合 qkv 形状的缓冲再切回来：行内连续、行间 stride = 3 × 行宽。

  模型的融合 qkv 投影做 `split` 之后给出的就是这种视图（kernels 必须按 stride 取行）。
  """
  rows, q_heads, head_dim = q.shape
  packed = torch.zeros(rows, 3 * q_heads, head_dim, device=q.device, dtype=q.dtype)
  packed[:, q_heads : 2 * q_heads] = q
  return packed[:, q_heads : 2 * q_heads]


def test_attention_kv_int8_accepts_row_strided_queries():
  """decode：q 行间带 stride 时输出必须与紧凑 q 逐位一致（写回仍是紧凑布局）。"""
  dtype = torch.float16
  requests, kv_heads, group, head_dim, page_size, seq_lens = 2, 2, 2, 128, 16, [20, 37]
  q, dense_k, dense_v, key, value, table, lens, indices, slots = _int8_kv_case(
    dtype, requests, kv_heads, group, head_dim, page_size, seq_lens)
  caches = _int8_caches(slots, kv_heads, head_dim, indices, key, value)

  compact = ops.attention_kv_int8(q, caches[0], caches[2], caches[1], caches[3], table, lens,
                                  page_size=page_size)
  strided = _row_strided_q(q)
  assert strided.stride(0) == 3 * q.shape[1] * head_dim and strided.is_contiguous() is False
  out = ops.attention_kv_int8(strided, caches[0], caches[2], caches[1], caches[3], table, lens,
                              page_size=page_size)
  assert out.is_contiguous()
  torch.testing.assert_close(out, compact, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("config", [
  (2, 8, 2, 128, 16, [512, 129]),
  (1, 8, 2, 128, 16, [1000]),
  (2, 4, 4, 128, 16, [70, 33]),
  (1, 2, 1, 64, 16, [150]),    # splits exceed the tile count
])
def test_attention_kv_int8_sequence_splits_match_the_unsplit_kernel(dtype, config):
  """Splitting the sequence and merging the states must not change the result."""
  requests, kv_heads, group, head_dim, page_size, seq_lens = config
  q, dense_k, dense_v, key, value, table, lens, indices, slots = _int8_kv_case(
    dtype, requests, kv_heads, group, head_dim, page_size, seq_lens)
  k_cache, k_scales, v_cache, v_scales = _int8_caches(slots, kv_heads, head_dim, indices, key,
                                                      value)
  reference = ops.attention_kv_int8(q, k_cache, v_cache, k_scales, v_scales, table, lens,
                                    page_size=page_size, splits=1)
  for splits in (2, 3, 4, 8, 16):
    out = ops.attention_kv_int8(q, k_cache, v_cache, k_scales, v_scales, table, lens,
                                page_size=page_size, splits=splits)
    torch.testing.assert_close(out.float(), reference.float(), rtol=2e-3, atol=2e-3)
  # an undersized caller-supplied workspace is rejected rather than overrun
  with pytest.raises(ValueError):
    ops.attention_kv_int8(q, k_cache, v_cache, k_scales, v_scales, table, lens,
                          page_size=page_size, splits=8,
                          workspace=torch.empty(4, device="cuda", dtype=torch.float32))


def test_attention_kv_int8_rejects_bad_arguments():
  requests, kv_heads, q_heads, head_dim, page_size = 2, 2, 4, 128, 16
  q = torch.randn(requests, q_heads, head_dim, device="cuda", dtype=torch.float16)
  table = torch.ones(requests, 2, device="cuda", dtype=torch.int32)
  lens = torch.full((requests,), 16, device="cuda", dtype=torch.int32)
  slots = 64
  int8_cache = torch.zeros(slots, kv_heads, head_dim, device="cuda", dtype=torch.int8)
  scales = torch.ones(slots, kv_heads, device="cuda", dtype=torch.float32)

  with pytest.raises(ValueError):  # int64 page table
    ops.attention_kv_int8(q, int8_cache, int8_cache, scales, scales, table.long(), lens,
                          page_size=page_size)
  with pytest.raises(ValueError):  # int64 seq_lens
    ops.attention_kv_int8(q, int8_cache, int8_cache, scales, scales, table, lens.long(),
                          page_size=page_size)
  with pytest.raises(ValueError):  # fp16 cache
    ops.attention_kv_int8(q, int8_cache.to(torch.float16), int8_cache, scales, scales, table,
                          lens, page_size=page_size)
  with pytest.raises(ValueError):  # q_heads not a multiple of kv_heads
    ops.attention_kv_int8(q[:, :3], int8_cache, int8_cache, scales, scales, table, lens,
                          page_size=page_size)
  with pytest.raises(ValueError):  # unsupported head_dim
    ops.attention_kv_int8(torch.randn(requests, q_heads, 96, device="cuda", dtype=torch.float16),
                          int8_cache, int8_cache, scales, scales, table, lens,
                          page_size=page_size)
  with pytest.raises(ValueError):  # non-int32 scales
    ops.attention_kv_int8(q, int8_cache, int8_cache, scales.half(), scales, table, lens,
                          page_size=page_size)


# ============== int8 KV cache: paged causal *extend* attention ==============
#
# `attention_kv_int8_extend` runs the same int8 cache for several query rows per
# request: `q` packs the requests back to back (`qo_indptr`), the query rows of a
# request are the *last* `q_len` positions of its sequence, and row `j` sits at
# absolute position `prefix + j` so it may only see the KV rows `[0, prefix + j]`.
# The reference is the dequantized cache under exactly that causal GQA mask, and
# the caches come from `_int8_caches`, which poisons every unwritten slot (int8
# 127 with a NaN scale) — reading past the diagonal, past `seq_len` or through
# the reserved page 0 is therefore visible instead of silently plausible.


def _int8_extend_case(dtype, requests, kv_heads, group, head_dim, page_size, prefix_lens,
                      q_lens):
  """Dense K/V with a prefix per request, the packed query rows and the page table."""
  torch.manual_seed(0)
  q_heads = kv_heads * group
  seq_lens = [prefix + q_len for prefix, q_len in zip(prefix_lens, q_lens)]
  max_pages = max(1, max(-(-length // page_size) for length in seq_lens))
  slots = (max_pages * requests + 4) * page_size
  pool = torch.randperm(slots // page_size - 1, device="cuda", dtype=torch.int32) + 1
  table = torch.zeros((requests, max_pages), device="cuda", dtype=torch.int32)
  cursor = 0
  for b, length in enumerate(seq_lens):
    need = -(-length // page_size)
    table[b, :need] = pool[cursor:cursor + need]
    cursor += need
  lens = torch.tensor(seq_lens, device="cuda", dtype=torch.int32)

  tokens = max(seq_lens)
  dense_k = torch.randn(requests, tokens, kv_heads, head_dim, device="cuda")
  dense_v = torch.randn_like(dense_k)
  q = torch.randn(sum(q_lens), q_heads, head_dim, device="cuda", dtype=dtype)

  pairs = [(b, t) for b, length in enumerate(seq_lens) for t in range(length)]
  indices = torch.tensor(
    [int(table[b, t // page_size]) * page_size + t % page_size for b, t in pairs],
    device="cuda", dtype=torch.int32)
  key = torch.stack([dense_k[b, t] for b, t in pairs]).to(dtype)
  value = torch.stack([dense_v[b, t] for b, t in pairs]).to(dtype)
  ends = torch.tensor(q_lens, device="cuda", dtype=torch.int32).cumsum(0).to(torch.int32)
  indptr = torch.cat([torch.zeros(1, device="cuda", dtype=torch.int32), ends])
  return q, dense_k, dense_v, key, value, table, lens, indices, slots, indptr


def _extend_attention_reference(q, dense_k, dense_v, prefix_lens, q_lens, kv_heads, group,
                                scale=None):
  """fp32 causal GQA attention: request b's row j sees the KV rows [0, prefix_b + j]."""
  total_q, q_heads, head_dim = q.shape
  scale = float(head_dim) ** -0.5 if scale is None else scale
  out = torch.zeros(total_q, q_heads, head_dim, device="cuda", dtype=torch.float32)
  cursor = 0
  for b, (prefix, q_len) in enumerate(zip(prefix_lens, q_lens)):
    if q_len == 0:
      continue
    length = prefix + q_len
    k = dense_k[b, :length].float().transpose(0, 1)
    v = dense_v[b, :length].float().transpose(0, 1)
    positions = prefix + torch.arange(q_len, device="cuda")
    visible = torch.arange(length, device="cuda")[None, :] <= positions[:, None]
    for h in range(q_heads):
      scores = (q[cursor:cursor + q_len, h].float() @ k[h // group].t()) * scale
      scores = scores.masked_fill(~visible, float("-inf"))
      out[cursor:cursor + q_len, h] = torch.softmax(scores, dim=-1) @ v[h // group]
    cursor += q_len
  return out


def _extend_int8_case(dtype, config):
  """Kernel output, the queries and the dequantized-cache causal reference."""
  requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens = config
  q, dense_k, dense_v, key, value, table, lens, indices, slots, indptr = _int8_extend_case(
    dtype, requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens)
  k_cache, k_scales, v_cache, v_scales = _int8_caches(slots, kv_heads, head_dim, indices, key,
                                                      value)
  out = ops.attention_kv_int8_extend(q, k_cache, v_cache, k_scales, v_scales, indptr, table,
                                     lens, page_size=page_size)
  kd, vd = _dequantize_cache(dense_k, dense_v,
                             [p + n for p, n in zip(prefix_lens, q_lens)], dtype)
  want = _extend_attention_reference(q, kd, vd, prefix_lens, q_lens, kv_heads, group)
  return q, out, want


# requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens
EXTEND_INT8_CASES = [
  (3, 2, 4, 128, 16, [64, 0, 33], [12, 8, 5]),     # mixed prefixes; row windows straddle
  (2, 2, 2, 128, 16, [0, 200], [9, 3]),            # no prefix / several pages
  (2, 8, 1, 128, 16, [17, 5], [1, 20]),            # MHA, plus a single-row request
  (1, 2, 2, 128, 16, [1024], [1024]),              # long causal triangle, many tiles
  (4, 2, 2, 128, 16, [0, 0, 0, 0], [1, 1, 1, 1]),  # decode-shaped: one row per request
  (2, 2, 1, 64, 16, [35, 6], [4, 17]),             # head_dim 64
  (1, 2, 2, 256, 16, [50], [6]),                   # head_dim 256
  (2, 2, 2, 128, 8, [20, 5], [3, 9]),              # page smaller than the KV tile
  (2, 2, 2, 128, 32, [70, 33], [5, 2]),            # page larger than the KV tile
  (3, 2, 8, 128, 16, [9, 0, 40], [2, 3, 1]),       # GQA group of eight (per-head fallback)
  (2, 2, 3, 128, 16, [12, 4], [3, 7]),             # GQA group of three (per-head fallback)
  (3, 2, 2, 128, 16, [0, 30, 5], [4, 0, 2]),       # an empty request between two rows
]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("config", EXTEND_INT8_CASES)
def test_attention_kv_int8_extend_matches_the_causal_reference(dtype, config):
  """Extend attention equals fp32 causal GQA attention over the dequantized cache."""
  q, out, want = _extend_int8_case(dtype, config)

  assert out.shape == q.shape and out.dtype == q.dtype
  assert torch.isfinite(out).all(), "read a poisoned slot (page 0, a stale page or past the diagonal)"
  error = (out.float() - want).abs().max().item()
  tolerance = 1e-2 if dtype == torch.bfloat16 else 2e-3
  assert error < tolerance, error


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attention_kv_int8_extend_respects_the_softmax_scale(dtype):
  """An explicit softmax_scale must reach the score, not only the default."""
  config = (2, 2, 4, 128, 16, [24, 0], [7, 3])
  requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens = config
  q, dense_k, dense_v, key, value, table, lens, indices, slots, indptr = _int8_extend_case(
    dtype, requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens)
  k_cache, k_scales, v_cache, v_scales = _int8_caches(slots, kv_heads, head_dim, indices, key,
                                                      value)
  scale = 0.25
  out = ops.attention_kv_int8_extend(q, k_cache, v_cache, k_scales, v_scales, indptr, table,
                                     lens, page_size=page_size, softmax_scale=scale)
  kd, vd = _dequantize_cache(dense_k, dense_v,
                             [p + n for p, n in zip(prefix_lens, q_lens)], dtype)
  want = _extend_attention_reference(q, kd, vd, prefix_lens, q_lens, kv_heads, group,
                                     scale=scale)

  assert torch.isfinite(out).all()
  assert (out.float() - want).abs().max().item() < (1e-2 if dtype == torch.bfloat16 else 2e-3)
  # the scale is not ignored: a different scale changes the result
  default = ops.attention_kv_int8_extend(q, k_cache, v_cache, k_scales, v_scales, indptr, table,
                                         lens, page_size=page_size)
  assert (default.float() - want).abs().max().item() > 5e-3


def test_attention_kv_int8_extend_accepts_row_strided_queries():
  """extend：q 行间带 stride 时输出必须与紧凑 q 逐位一致（写回仍是紧凑布局）。"""
  dtype = torch.float16
  config = (2, 2, 2, 128, 16, [32, 0], [5, 3])
  requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens = config
  q, dense_k, dense_v, key, value, table, lens, indices, slots, indptr = _int8_extend_case(
    dtype, requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens)
  caches = _int8_caches(slots, kv_heads, head_dim, indices, key, value)

  compact = ops.attention_kv_int8_extend(q, caches[0], caches[2], caches[1], caches[3], indptr,
                                         table, lens, page_size=page_size)
  strided = _row_strided_q(q)
  assert strided.stride(0) == 3 * q.shape[1] * head_dim
  out = ops.attention_kv_int8_extend(strided, caches[0], caches[2], caches[1], caches[3], indptr,
                                     table, lens, page_size=page_size)
  assert out.is_contiguous()
  torch.testing.assert_close(out, compact, rtol=0, atol=0)


def test_attention_kv_int8_extend_only_reads_its_own_pages():
  """Garbage past the diagonal, past seq_len and in unwritten pages must not leak.

  Everything from the second page on is trashed and only the valid rows are
  restored, so any read of a slot this request never stored (a page the table does
  not point at, the tail of the last page, page 0) changes the output.
  """
  dtype = torch.float16
  config = (2, 2, 2, 128, 16, [20, 4], [6, 3])
  requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens = config
  q, dense_k, dense_v, key, value, table, lens, indices, slots, indptr = _int8_extend_case(
    dtype, requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens)
  clean = _int8_caches(slots, kv_heads, head_dim, indices, key, value)
  baseline = ops.attention_kv_int8_extend(q, clean[0], clean[2], clean[1], clean[3], indptr,
                                          table, lens, page_size=page_size)

  dirty = _int8_caches(slots, kv_heads, head_dim, indices, key, value)
  dirty[0][page_size:] = -1
  dirty[2][page_size:] = -1
  dirty[1][page_size:] = 3.0
  dirty[3][page_size:] = 3.0
  dirty[0][indices.long()] = clean[0][indices.long()]
  dirty[2][indices.long()] = clean[2][indices.long()]
  dirty[1][indices.long()] = clean[1][indices.long()]
  dirty[3][indices.long()] = clean[3][indices.long()]

  out = ops.attention_kv_int8_extend(q, dirty[0], dirty[2], dirty[1], dirty[3], indptr, table,
                                     lens, page_size=page_size)
  assert torch.isfinite(out).all()
  torch.testing.assert_close(out, baseline, rtol=0, atol=0)


def test_attention_kv_int8_extend_accepts_an_empty_batch():
  """No query rows means no work: the empty output must still round-trip."""
  q = torch.empty(0, 4, 128, device="cuda", dtype=torch.float16)
  int8_cache = torch.zeros(32, 2, 128, device="cuda", dtype=torch.int8)
  scales = torch.ones(32, 2, device="cuda", dtype=torch.float32)
  table = torch.ones(0, 1, device="cuda", dtype=torch.int32)
  lens = torch.empty(0, device="cuda", dtype=torch.int32)
  indptr = torch.zeros(1, device="cuda", dtype=torch.int32)

  out = ops.attention_kv_int8_extend(q, int8_cache, int8_cache, scales, scales, indptr, table,
                                     lens)

  assert out.shape == q.shape and out.dtype == q.dtype


def test_attention_kv_int8_extend_rejects_bad_arguments():
  requests, kv_heads, q_heads, head_dim, page_size = 2, 2, 4, 128, 16
  q = torch.randn(5, q_heads, head_dim, device="cuda", dtype=torch.float16)
  table = torch.ones(requests, 2, device="cuda", dtype=torch.int32)
  lens = torch.full((requests,), 16, device="cuda", dtype=torch.int32)
  indptr = torch.tensor([0, 3, 5], device="cuda", dtype=torch.int32)
  slots = 64
  int8_cache = torch.zeros(slots, kv_heads, head_dim, device="cuda", dtype=torch.int8)
  scales = torch.ones(slots, kv_heads, device="cuda", dtype=torch.float32)
  call = ops.attention_kv_int8_extend

  with pytest.raises(ValueError):  # int64 qo_indptr
    call(q, int8_cache, int8_cache, scales, scales, indptr.long(), table, lens,
         page_size=page_size)
  with pytest.raises(ValueError):  # qo_indptr must carry the trailing sentinel
    call(q, int8_cache, int8_cache, scales, scales, indptr[:2], table, lens, page_size=page_size)
  with pytest.raises(ValueError):  # fp16 cache
    call(q, int8_cache.to(torch.float16), int8_cache, scales, scales, indptr, table, lens,
         page_size=page_size)
  with pytest.raises(ValueError):  # q_heads not a multiple of kv_heads
    call(q[:, :3], int8_cache, int8_cache, scales, scales, indptr, table, lens,
         page_size=page_size)
  with pytest.raises(ValueError):  # unsupported head_dim
    call(torch.randn(5, q_heads, 96, device="cuda", dtype=torch.float16), int8_cache, int8_cache,
         scales, scales, indptr, table, lens, page_size=page_size)
  with pytest.raises(ValueError):  # non-int32 scales
    call(q, int8_cache, int8_cache, scales.half(), scales, indptr, table, lens,
         page_size=page_size)
  with pytest.raises(ValueError):  # seq_lens needs one entry per request
    call(q, int8_cache, int8_cache, scales, scales, indptr, table, lens[:1], page_size=page_size)
  with pytest.raises(ValueError):  # int64 page table
    call(q, int8_cache, int8_cache, scales, scales, indptr, table.long(), lens,
         page_size=page_size)


def test_attention_kv_int8_extend_reports_absolute_time():
  """Absolute latency of the representative prefill shape (prefix 1024 + 1024 rows).

  The timed shape is `T = prefix = 1024`, `B = 1`, `q_heads = 8`, `kv_heads = 2`,
  `head_dim = 128` on fp16 (one causal triangle of 1024 rows over 2048 KV rows).
  The bound is only a regression guard against a return to per-row prefix scans.
  """
  dtype = torch.float16
  requests, kv_heads, group, head_dim, page_size = 1, 2, 4, 128, 16
  prefix_lens, q_lens = [1024], [1024]
  q, dense_k, dense_v, key, value, table, lens, indices, slots, indptr = _int8_extend_case(
    dtype, requests, kv_heads, group, head_dim, page_size, prefix_lens, q_lens)
  k_cache, k_scales, v_cache, v_scales = _int8_caches(slots, kv_heads, head_dim, indices, key,
                                                      value)

  def run():
    return ops.attention_kv_int8_extend(q, k_cache, v_cache, k_scales, v_scales, indptr, table,
                                        lens, page_size=page_size)

  out = run()
  kd, vd = _dequantize_cache(dense_k, dense_v, [2048], dtype)
  want = _extend_attention_reference(q, kd, vd, prefix_lens, q_lens, kv_heads, group)
  error = (out.float() - want).abs().max().item()
  assert error < 2e-3, error

  for _ in range(3):
    run()
  torch.cuda.synchronize()
  start = torch.cuda.Event(enable_timing=True)
  end = torch.cuda.Event(enable_timing=True)
  start.record()
  for _ in range(20):
    run()
  end.record()
  torch.cuda.synchronize()
  millis = start.elapsed_time(end) / 20.0
  print(f"\nattention_kv_int8_extend prefix=1024 q_len=1024 q_heads=8 kv_heads=2 "
        f"head_dim=128: {millis:.3f} ms (max abs error {error:.2e})")
  assert millis < 100.0, millis


# ===================== W8A8 GEMM and in-kernel weight dequant =====================
#
# W8A8 quantizes the activation per token and the weight per output channel, so
# the int8 tensor core accumulates the *exact* int32 dot product and the only
# error left is the fp16/bf16 rounding of `acc * x_scale[m] * w_scale[n]`.  Both
# paths (the `__dp4a` GEMV and the int8 mma tiles) must therefore match a
# "dequantize to fp32, then matmul" reference and each other bit for bit.
#
# The dequant path (fp16/bf16 activations, int8 weights) rounds the weight to the
# activation dtype inside the kernel, so its reference dequantizes the same way
# and the error budget is fp16/bf16 accumulation, not int8 quantization.


def _w8a8_pair(dtype, m, n, k):
  """Quantized activations and weights plus the fp32 dequantized reference."""
  x = torch.randn(m, k, device="cuda", dtype=dtype) * 0.5
  weight = torch.randn(n, k, device="cuda", dtype=dtype) * 0.05
  qx, x_scale = ops.quantize_activation_int8(x)
  qw, w_scale = ops.quantize_weight_int8(weight)
  reference = (qx.float() * x_scale.float()[:, None]) @ (qw.float() * w_scale.float()[:, None]).t()
  return qx, qw, x_scale, w_scale, reference


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_quantize_activation_int8_is_per_token(dtype):
  """Row-wise scale, half-a-step error, and no cross-row coupling."""
  torch.manual_seed(0)
  x = torch.randn(37, 128, device="cuda", dtype=dtype) * 0.5
  x[5] *= 100  # one outlier row must only change its own scale
  qx, x_scale = ops.quantize_activation_int8(x)

  assert qx.dtype == torch.int8 and qx.shape == x.shape
  assert x_scale.shape == (37,) and x_scale.dtype == dtype

  dequantized = qx.float() * x_scale.float()[:, None]
  assert (dequantized - x.float()).abs().max() <= x_scale.float().max()
  # Every row uses its own dynamic range: the dequantized row amax tracks the
  # original row amax to within the scale rounding.
  torch.testing.assert_close(dequantized.abs().amax(dim=1), x.float().abs().amax(dim=1),
                             rtol=2e-2, atol=1e-4)
  assert x_scale[5] > x_scale[:5].max()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape,gemv_max_rows", [
  ((1, 1024, 1024), 32),    # decode: single row, __dp4a GEMV
  ((3, 1032, 1040), 32),    # decode: odd rows, K residue 16, N not a multiple of 8
  ((64, 4096, 1024), 0),    # prefill: int8 tensor-core path
  ((129, 1030, 1040), 0),   # M residue, N residue, K residue
  ((300, 512, 96), 0),      # K residue inside the tile (96 = 64 + 32)
  ((257, 200, 1040), 0),    # M/N residues on the tile boundaries
  ((129, 200, 16), 0),      # a single k tile (K = 16)
])
def test_gemm_w8a8_matches_dequantized_reference(dtype, shape, gemv_max_rows):
  m, n, k = shape
  torch.manual_seed(0)
  qx, qw, x_scale, w_scale, reference = _w8a8_pair(dtype, m, n, k)

  out = ops.gemm_w8a8(qx, qw, x_scale, w_scale, gemv_max_rows=gemv_max_rows)

  assert out.shape == (m, n) and out.dtype == dtype
  tolerance = 5e-3 if dtype == torch.float16 else 3e-2
  torch.testing.assert_close(out.float(), reference, rtol=tolerance, atol=tolerance)
  del reference


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(64, 1032, 1040), (129, 1030, 96), (257, 200, 1040)])
def test_gemm_w8a8_paths_agree_exactly(dtype, shape):
  """The GEMV and the mma tiles both reduce in int32, so they are bit-identical."""
  m, n, k = shape
  torch.manual_seed(1)
  qx, qw, x_scale, w_scale, _ = _w8a8_pair(dtype, m, n, k)

  gemv = ops.gemm_w8a8(qx, qw, x_scale, w_scale, gemv_max_rows=k)
  tiles = ops.gemm_w8a8(qx, qw, x_scale, w_scale, gemv_max_rows=0)

  assert torch.equal(gemv, tiles)


def test_gemm_w8a8_rejects_unaligned_reduction():
  x = torch.randn(4, 24, device="cuda", dtype=torch.float16)
  weight = torch.randn(32, 24, device="cuda", dtype=torch.float16)
  qx, x_scale = ops.quantize_activation_int8(x)
  qw, w_scale = ops.quantize_weight_int8(weight)
  with pytest.raises(ValueError):  # K = 24 is not a multiple of 16
    ops.gemm_w8a8(qx, qw, x_scale, w_scale)
  with pytest.raises(ValueError):  # scale length must match M
    ops.gemm_w8a8(qx, qw, x_scale[:2], w_scale)
  with pytest.raises(ValueError):  # fp32 scales are not the activation dtype
    ops.gemm_w8a8(qx, qw, x_scale.float(), w_scale.float())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [
  (1, 1024, 1024),    # decode-sized (the wrapper routes to the W8A16 GEMV)
  (32, 4096, 1024),   # at the row threshold
  (129, 1032, 1040),  # M residue, N residue, K residue on the tiled kernel
  (300, 512, 96),     # K residue inside the tile
  (65, 200, 16),      # a single k tile (K = 16), N not a multiple of 8
  (128, 8192, 1024),  # qkv-ish prefill shape
  (256, 16384, 1024), # lm_head-ish prefill shape (weights are int8 on purpose)
])
def test_gemm_dequant_matches_dequantized_reference(dtype, shape):
  m, n, k = shape
  torch.manual_seed(0)
  x = torch.randn(m, k, device="cuda", dtype=dtype) * 0.5
  qweight, scales = ops.quantize_weight_int8(
    torch.randn(n, k, device="cuda", dtype=dtype) * 0.05)
  # The kernel rounds the weight to the activation dtype during the conversion,
  # so the reference dequantizes the same way.
  dequantized = (qweight.float() * scales.float()[:, None]).to(dtype)
  reference = x.float() @ dequantized.float().t()

  out = ops.gemm_dequant(x, qweight, scales, gemv_max_rows=0)
  assert out.shape == (m, n) and out.dtype == dtype
  tolerance = 5e-3 if dtype == torch.float16 else 3e-2
  torch.testing.assert_close(out.float(), reference, rtol=tolerance, atol=tolerance)
  del dequantized, reference


def test_gemm_dequant_uses_the_gemv_below_the_row_threshold():
  """Decode-sized M reuses the existing W8A16 GEMV instead of the tiles."""
  torch.manual_seed(0)
  x = torch.randn(2, 1024, device="cuda", dtype=torch.float16) * 0.5  # default cutoff is 4 rows
  qweight, scales = ops.quantize_weight_int8(
    torch.randn(4096, 1024, device="cuda", dtype=torch.float16) * 0.05)

  assert torch.equal(ops.gemm_dequant(x, qweight, scales),
                     ops.gemm_int8(x, qweight, scales))


def test_gemm_dequant_ragged_n_stays_on_the_tiles():
  """The W8A16 GEMV wants N a multiple of 8; a ragged N must fall through."""
  torch.manual_seed(0)
  x = torch.randn(2, 1024, device="cuda", dtype=torch.float16) * 0.5  # below the row cutoff
  qweight, scales = ops.quantize_weight_int8(
    torch.randn(1031, 1024, device="cuda", dtype=torch.float16) * 0.05)
  dequantized = (qweight.float() * scales.float()[:, None]).to(torch.float16)

  out = ops.gemm_dequant(x, qweight, scales)  # N = 1031 is not a multiple of 8

  torch.testing.assert_close(out.float(), x.float() @ dequantized.float().t(),
                             rtol=5e-3, atol=5e-3)
  assert torch.equal(out, ops.gemm_dequant(x, qweight, scales, gemv_max_rows=0))


def test_gemm_dequant_rejects_unaligned_reduction():
  x = torch.randn(64, 40, device="cuda", dtype=torch.float16)
  qweight, scales = ops.quantize_weight_int8(torch.randn(32, 40, device="cuda",
                                                         dtype=torch.float16))
  with pytest.raises(ValueError):  # K = 40 is not a multiple of 16
    ops.gemm_dequant(x, qweight, scales, gemv_max_rows=0)
  with pytest.raises(ValueError):  # fp32 scales do not carry the activation dtype
    ops.gemm_dequant(x, qweight, scales.float(), gemv_max_rows=0)
