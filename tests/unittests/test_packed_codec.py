"""Contract tests for the packed recurrent-state codec used by the engine.

The experiment that justified the codec lives in `experiments/quantization/qz/codecs.py`;
these tests pin that the engine implementation is byte-identical to it, so a
"validated in the sandbox" claim cannot silently drift away from what ships.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

from miniinfer.kvcache import packed_codec

SANDBOX = Path(__file__).resolve().parents[2] / "experiments" / "quantization" / "qz" / "codecs.py"


def _sandbox():
  spec = importlib.util.spec_from_file_location("qz_codecs_under_test", SANDBOX)
  if spec is None or spec.loader is None:
    pytest.skip("sandbox codec not present")
  module = importlib.util.module_from_spec(spec)
  sys.modules["qz_codecs_under_test"] = module
  spec.loader.exec_module(module)
  return module


@pytest.mark.parametrize("bits", [2, 3, 4, 6, 8])
def test_pack_round_trip(bits: int) -> None:
  g = torch.Generator().manual_seed(0)
  codes = torch.randint(0, 1 << bits, (997,), generator=g, dtype=torch.int64)
  packed = packed_codec.pack_codes(codes, bits)
  assert packed.numel() == packed_codec.bytes_for_codes(codes.numel(), bits)
  assert torch.equal(packed_codec.unpack_codes(packed, bits, codes.numel()), codes)


@pytest.mark.parametrize("bits", [3, 4, 6])
def test_engine_matches_the_sandbox_implementation(bits: int) -> None:
  """The engine codec reproduces the sandbox's quantizer on identical input.

  The two layouts legitimately differ in bit alignment: the sandbox packs the whole
  [R, C] matrix as one stream, the engine resets the stream per row so a single row
  can be replaced. So the contract is: same byte count, same scale, and
  bit-identical *decoded* values (which is what the model consumes).
  """
  sandbox = _sandbox()
  g = torch.Generator().manual_seed(7)
  state = torch.randn(16, 128, 128, generator=g) * 2.0
  rows = state.reshape(16 * 128, 128)

  q = sandbox.quantize_grouped(rows, bits, group=128, symmetric=True,
                               scale_dtype=torch.float32)
  sandbox_deq = sandbox.dequantize_grouped(q, dtype=torch.float32)

  packed, scale, cols = packed_codec.encode_rows(rows, bits, group=128, symmetric=True,
                                                  scale_dtype=torch.float32)
  engine_deq = packed_codec.decode_rows(packed, scale, bits, cols, 128, dtype=torch.float32)

  flat = sandbox.pack_codes(q.codes, bits)
  assert packed.numel() == flat.numel()
  assert torch.allclose(scale, q.scale, atol=0, rtol=0)
  assert torch.equal(engine_deq, sandbox_deq)


def test_state_bytes_are_packed_not_container() -> None:
  """6 bit must be reported as 6 bit: a uint8 container would be 8."""
  rep = packed_codec.state_bytes(18, 16, 128, 128, bits=6, group=128)
  # 6 bit over 128 elements = 96 bytes per (head, key-channel) row.
  assert rep["code_bytes"] == 18 * 16 * 128 * 96
  assert rep["payload_bytes"] < packed_codec.state_bytes(18, 16, 128, 128, bits=8)["payload_bytes"]
  # 4 bit is two thirds of the 6-bit payload (not 6/8 = three quarters).
  rep4 = packed_codec.state_bytes(18, 16, 128, 128, bits=4, group=128)
  assert 4 * rep["code_bytes"] == 6 * rep4["code_bytes"]


def test_rejects_unknown_bit_width() -> None:
  with pytest.raises(ValueError):
    packed_codec.pack_codes(torch.zeros(4, dtype=torch.int64), 5)


def test_hadamard_is_orthogonal_and_invertible() -> None:
  r = packed_codec.hadamard(128)
  eye = r @ r.t()
  assert torch.allclose(eye, torch.eye(128), atol=1e-5)
  x = torch.randn(4, 128)
  assert torch.allclose((x @ r) @ r.t(), x, atol=1e-4)


def test_transform_round_trip_keeps_the_row_contract() -> None:
  """Rotation + packing + inverse rotation must be exact up to the codec error."""
  g = torch.Generator().manual_seed(11)
  rows = torch.randn(64, 128, generator=g) * 0.5
  r = packed_codec.hadamard(128)
  rot = rows @ r
  packed, scale, cols = packed_codec.encode_rows(rot, 6, group=128)
  back = packed_codec.decode_rows(packed, scale, 6, cols, 128) @ r.t()
  # Rotating spreads the range, so the same 6-bit grid is coarser in the rotated
  # basis; the guard is "same order as the quantization step", not "tiny".
  assert (back - rows).abs().max() < 0.1
