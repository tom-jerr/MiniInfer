"""The `MINIINFER_GEMM_BACKEND=quant` path in `miniinfer/layers/linear.py`.

`quant` stores every weight as int8 + per-channel scales lazily (the fp16/bf16
source is never duplicated) and picks the kernel from the caller's ``kind``:

* ``"dense"``/None -> W8A8: the activation is quantized per token and
  ``gemm_w8a8`` reduces on the int8 tensor cores.
* ``"qkv"``/``"head"`` -> ``gemm_dequant``: fp16/bf16 activations, the weight
  dequantized inside the kernel.

The references here dequantize with the same ops, so the only error left is the
rounding of the quantized activation (W8A8) or of the dequantized weight.
"""

import pytest
import torch

from kernels import ops

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available(), reason="the quant kernels need a GPU"
)


@pytest.fixture
def quant_backend(monkeypatch):
  """`linear` forced onto the quant backend with an empty registry per test."""
  from miniinfer.layers import linear as linear_module

  monkeypatch.setattr(linear_module, "GEMM_BACKEND", "quant")
  monkeypatch.setattr(linear_module, "_QUANT_WEIGHTS", {})
  return linear_module


def _weight(n, k, dtype, seed=0):
  torch.manual_seed(seed)
  return torch.randn(n, k, device="cuda", dtype=dtype) * 0.05


def _dense_reference(x, weight):
  """The fp32 value the W8A8 path should produce: int8 x int8 with both scales."""
  qx, x_scale = ops.quantize_activation_int8(x)
  qw, w_scale = ops.quantize_weight_int8(weight)
  return (qx.float() * x_scale.float()[:, None]) @ (qw.float() * w_scale.float()[:, None]).t()


def _dequant_reference(x, weight):
  """The fp32 value the W8A16 dequant path should produce."""
  qw, w_scale = ops.quantize_weight_int8(weight)
  dequantized = (qw.float() * w_scale.float()[:, None]).to(x.dtype)
  return x.float() @ dequantized.float().t()


def _tolerance(dtype):
  return (1e-2, 1e-2) if dtype == torch.float16 else (3e-2, 3e-2)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", [None, "dense", "qkv", "head"])
@pytest.mark.parametrize("shape", [
  (1, 1024, 1024),    # decode-sized single row
  (16, 4096, 1024),   # qkv-ish batch
  (37, 1030, 1040),   # M residue, ragged N, K residue
  (129, 2048, 1024),  # more than one M tile
  (300, 512, 96),     # K residue inside the tile
])
def test_quant_matches_dequantized_reference(quant_backend, dtype, kind, shape):
  m, n, k = shape
  torch.manual_seed(0)
  x = torch.randn(m, k, device="cuda", dtype=dtype) * 0.5
  weight = _weight(n, k, dtype)

  out = quant_backend.linear(x, weight, kind=kind)

  reference = _dequant_reference(x, weight) if kind in ("qkv", "head") else _dense_reference(x, weight)
  assert out.shape == (m, n) and out.dtype == dtype
  rtol, atol = _tolerance(dtype)
  torch.testing.assert_close(out.float(), reference, rtol=rtol, atol=atol)


def test_quant_keeps_only_int8_weights_and_caches(quant_backend):
  """Lazy quantization, one int8 tensor per weight, reused on the next call."""
  dtype = torch.float16
  x = torch.randn(8, 1024, device="cuda", dtype=dtype)
  weight = _weight(1024, 1024, dtype)

  assert quant_backend._QUANT_WEIGHTS == {}
  quant_backend.linear(x, weight, kind="dense")
  assert len(quant_backend._QUANT_WEIGHTS) == 1

  key = (weight.data_ptr(), tuple(weight.shape), weight.dtype)
  qweight, scales, source = quant_backend._QUANT_WEIGHTS[key]
  assert qweight.dtype == torch.int8 and qweight.shape == weight.shape
  assert scales.dtype == dtype and scales.shape == (weight.shape[0],)
  assert source is weight  # the fp16 source is the model's own tensor, not a copy

  quant_backend.linear(x, weight, kind="qkv")  # second shape, same weight
  assert len(quant_backend._QUANT_WEIGHTS) == 1
  assert quant_backend._QUANT_WEIGHTS[key][0] is qweight  # cache hit, not re-quantized


def test_quant_distinguishes_weights_by_identity(quant_backend):
  """Two same-shaped weights must not share a registry entry."""
  dtype = torch.float16
  x = torch.randn(4, 1024, device="cuda", dtype=dtype)
  first, second = _weight(1024, 1024, dtype, seed=1), _weight(1024, 1024, dtype, seed=2)

  out_first = quant_backend.linear(x, first)
  out_second = quant_backend.linear(x, second)

  assert len(quant_backend._QUANT_WEIGHTS) == 2
  torch.testing.assert_close(out_first.float(), _dense_reference(x, first),
                             rtol=1e-2, atol=1e-2)
  torch.testing.assert_close(out_second.float(), _dense_reference(x, second),
                             rtol=1e-2, atol=1e-2)
  assert not torch.allclose(out_first, out_second)


def test_quant_applies_bias(quant_backend):
  dtype = torch.float16
  x = torch.randn(11, 512, device="cuda", dtype=dtype)
  weight = _weight(256, 512, dtype)
  bias = torch.randn(256, device="cuda", dtype=dtype)

  out = quant_backend.linear(x, weight, bias, kind="dense")

  reference = _dense_reference(x, weight) + bias.float()
  torch.testing.assert_close(out.float(), reference, rtol=1e-2, atol=1e-2)


def test_quant_flattens_higher_rank_input(quant_backend):
  dtype = torch.float16
  x = torch.randn(4, 6, 512, device="cuda", dtype=dtype)
  weight = _weight(256, 512, dtype)

  out = quant_backend.linear(x, weight, kind="dense")

  assert out.shape == (4, 6, 256)
  torch.testing.assert_close(out.reshape(24, 256).float(),
                             _dense_reference(x.reshape(24, 512), weight),
                             rtol=1e-2, atol=1e-2)


def test_quant_falls_back_for_an_unaligned_reduction(quant_backend):
  """K not a multiple of 16: the quant kernels cannot run, so cuBLAS does."""
  dtype = torch.float16
  x = torch.randn(8, 24, device="cuda", dtype=dtype)
  weight = _weight(32, 24, dtype)

  out = quant_backend.linear(x, weight, kind="dense")

  assert quant_backend._QUANT_WEIGHTS == {}
  torch.testing.assert_close(out, x @ weight.t())


def test_quant_falls_back_on_cpu(quant_backend):
  dtype = torch.float16
  x = torch.randn(8, 64, dtype=dtype)
  weight = torch.randn(32, 64, dtype=dtype) * 0.05

  out = quant_backend.linear(x, weight)

  assert quant_backend._QUANT_WEIGHTS == {}
  torch.testing.assert_close(out, x @ weight.t())


def test_quant_does_not_change_the_auto_dispatch(monkeypatch):
  """`auto` keeps cuBLAS for fp16 weights (no CuTe call); the CuTe path is opt-in."""
  from miniinfer.layers import linear as linear_module

  calls = []

  def spy(x, weight, gemv_max_rows=None):
    calls.append(tuple(x.shape))
    return x @ weight.t()

  monkeypatch.setattr(linear_module, "_cuda_gemm", lambda: spy)
  monkeypatch.setattr(linear_module, "GEMM_BACKEND", "auto")
  weight = _weight(64, 32, torch.float16, seed=0)
  small = torch.randn(8, 32, device="cuda", dtype=torch.float16)
  big = torch.randn(64, 32, device="cuda", dtype=torch.float16)

  small_out = linear_module.linear(small, weight, kind="qkv")
  linear_module.linear(big, weight, kind="qkv")

  assert calls == [], calls
  torch.testing.assert_close(small_out, small @ weight.t())
