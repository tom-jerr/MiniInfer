from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

# Import the leaf module directly.  MiniInfer's package entrypoint eagerly
# imports flash-attn, which is intentionally absent from lightweight unit-test
# environments even though these BCG primitives only require PyTorch CUDA.
_MODULE_PATH = (
  Path(__file__).resolve().parents[2] / "miniinfer" / "engine" / "breakable_cuda_graph.py"
)
_SPEC = importlib.util.spec_from_file_location("miniinfer_test_bcg", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_BCG = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _BCG
_SPEC.loader.exec_module(_BCG)


pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available(),
  reason="Breakable CUDA Graph requires CUDA",
)


def _capture_stream() -> torch.cuda.Stream:
  stream = torch.cuda.Stream()
  stream.wait_stream(torch.cuda.current_stream())
  return stream


def test_capture_without_break() -> None:
  x = torch.zeros(4, device="cuda")
  y = torch.zeros_like(x)
  graph = _BCG.BreakableCUDAGraph()
  stream = _capture_stream()

  with _BCG.BreakableCUDAGraphCapture(graph, stream=stream):
    y.copy_(x + 1)
  torch.cuda.current_stream().wait_stream(stream)

  x.fill_(5)
  graph.replay()
  torch.cuda.synchronize()

  torch.testing.assert_close(y, torch.full_like(y, 6))
  assert len(graph.segments) == 1
  assert not graph.breakable_fns


def test_breakable_fn_is_saved_and_replayed_eager() -> None:
  x = torch.zeros(4, device="cuda")
  y = torch.zeros_like(x)

  @_BCG.eager_on_graph()
  def scale(value: torch.Tensor) -> torch.Tensor:
    return value * 2

  graph = _BCG.BreakableCUDAGraph()
  stream = _capture_stream()
  with _BCG.BreakableCUDAGraphCapture(graph, stream=stream):
    before_break = x + 1
    bridge = scale(before_break)
    y.copy_(bridge + 3)
  torch.cuda.current_stream().wait_stream(stream)

  x.fill_(10)
  graph.replay()
  torch.cuda.synchronize()

  torch.testing.assert_close(y, torch.full_like(y, 25))
  assert len(graph.segments) == 2
  assert len(graph.breakable_fns) == 1
  assert graph.breakable_fns[0].breakable_fn.__name__ == "scale"
  assert graph.breakable_fns[0].output is bridge


def test_multiple_breaks_preserve_order() -> None:
  x = torch.zeros(4, device="cuda")
  y = torch.zeros_like(x)

  @_BCG.eager_on_graph()
  def add_one(value: torch.Tensor) -> torch.Tensor:
    return value + 1

  @_BCG.eager_on_graph()
  def double(value: torch.Tensor) -> torch.Tensor:
    return value * 2

  graph = _BCG.BreakableCUDAGraph()
  stream = _capture_stream()
  with _BCG.BreakableCUDAGraphCapture(graph, stream=stream):
    value = add_one(x + 1)
    value = double(value + 1)
    y.copy_(value)
  torch.cuda.current_stream().wait_stream(stream)

  x.fill_(5)
  graph.replay()
  torch.cuda.synchronize()

  torch.testing.assert_close(y, torch.full_like(y, 16))
  assert len(graph.segments) == 3
  assert len(graph.breakable_fns) == 2


def test_unjoined_side_stream_is_joined_at_break() -> None:
  x = torch.zeros(4, device="cuda")
  y = torch.zeros_like(x)
  side_stream = torch.cuda.Stream()

  @_BCG.eager_on_graph()
  def identity(value: torch.Tensor) -> torch.Tensor:
    return value

  graph = _BCG.BreakableCUDAGraph()
  capture_stream = _capture_stream()
  with _BCG.BreakableCUDAGraphCapture(graph, stream=capture_stream):
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
      side_output = x + 1
    identity(x)
    # This is a stale source-level join after the graph break.  BCG already
    # joined it into segment zero and must not attach it to segment one.
    torch.cuda.current_stream().wait_stream(side_stream)
    y.copy_(side_output * 2)
  torch.cuda.current_stream().wait_stream(capture_stream)

  x.fill_(5)
  graph.replay()
  torch.cuda.synchronize()

  torch.testing.assert_close(y, torch.full_like(y, 12))


def test_eager_break_keeps_normal_side_stream_synchronization() -> None:
  x = torch.zeros(4, device="cuda")
  y = torch.zeros_like(x)
  eager_side_stream = torch.cuda.Stream()

  @_BCG.eager_on_graph()
  def eager_on_side_stream(value: torch.Tensor) -> torch.Tensor:
    eager_side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(eager_side_stream):
      output = value * 4
    torch.cuda.current_stream().wait_stream(eager_side_stream)
    return output

  graph = _BCG.BreakableCUDAGraph()
  capture_stream = _capture_stream()
  with _BCG.BreakableCUDAGraphCapture(graph, stream=capture_stream):
    bridge = eager_on_side_stream(x + 1)
    y.copy_(bridge + 2)
  torch.cuda.current_stream().wait_stream(capture_stream)

  x.fill_(3)
  graph.replay()
  torch.cuda.synchronize()

  torch.testing.assert_close(y, torch.full_like(y, 18))


def test_decorator_is_transparent_outside_capture() -> None:
  calls = []

  @_BCG.eager_on_graph()
  def eager(value: int) -> int:
    calls.append(value)
    return value + 1

  assert eager(2) == 3
  assert calls == [2]
