# Breakable CUDA Graph structure adapted from the SGLang project.
# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Breakable CUDA Graph primitives.

A breakable graph is a sequence of real :class:`torch.cuda.CUDAGraph`
segments separated by functions that must remain eager.  During capture an
``eager_on_graph`` function ends the current segment, runs once eagerly to
create stable bridge buffers, is saved for replay, and then starts a new
segment.  Replay preserves the same ordering::

  graph_0 -> eager_fn_0 -> graph_1 -> ... -> graph_n

The implementation also tracks CUDA side-stream fork/join operations.  CUDA
requires every stream participating in a capture to be joined before
``capture_end``.  Any outstanding side streams are therefore joined when a
segment ends; a stale join after a graph break is ignored because that work is
already part of the preceding graph segment.

The design follows SGLang's Breakable CUDA Graph implementation, adapted to
MiniInfer's CUDA-only runtime and with explicit strong references for bridge
tensors.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass
from functools import wraps
from types import TracebackType
from typing import Any

import torch
from typing_extensions import Self

try:
  from cuda.bindings import runtime as _cuda_runtime
except ImportError:  # pragma: no cover - exercised only without cuda-python
  _cuda_runtime = None


_current_capture: ContextVar[BreakableCUDAGraphCapture | None] = ContextVar(
  "miniinfer_bcg_capture", default=None
)
_current_capture_stream: ContextVar[torch.cuda.Stream | None] = ContextVar(
  "miniinfer_bcg_stream", default=None
)
_forked_streams: ContextVar[set[torch.cuda.Stream] | None] = ContextVar(
  "miniinfer_bcg_forked_streams", default=None
)


def _same_stream(lhs: torch.cuda.Stream, rhs: torch.cuda.Stream) -> bool:
  """Compare streams without relying on Python wrapper identity."""
  return lhs.cuda_stream == rhs.cuda_stream and lhs.device_index == rhs.device_index


def _is_stream_capturing(stream: torch.cuda.Stream) -> bool:
  """Return whether ``stream`` currently participates in CUDA capture."""
  if _cuda_runtime is not None:
    result = _cuda_runtime.cudaStreamGetCaptureInfo(stream.cuda_stream)
    if result[0] != _cuda_runtime.cudaError_t.cudaSuccess:
      raise RuntimeError(f"cudaStreamGetCaptureInfo failed with CUDA error {int(result[0])}")
    status = result[1]
    return status == _cuda_runtime.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive

  # Portable fallback for environments that do not install cuda-python.
  with torch.cuda.stream(stream):
    return torch.cuda.is_current_stream_capturing()


_original_wait_stream: Callable[..., None] | None = None
_wait_stream_hook_lock = threading.Lock()
_wait_stream_hook_refcount = 0


def _hooked_wait_stream(
  self: torch.cuda.Stream,
  other: torch.cuda.Stream,
) -> None:
  """Track side-stream participation while a BCG segment is capturing."""
  assert _original_wait_stream is not None

  forked = _forked_streams.get()
  capture_stream = _current_capture_stream.get()
  if forked is None or capture_stream is None:
    _original_wait_stream(self, other)
    return

  # The eager function between two segments is deliberately outside capture.
  # Its stream synchronization must retain normal eager semantics.
  if not _is_stream_capturing(capture_stream):
    _original_wait_stream(self, other)
    return

  self_is_capture = _same_stream(self, capture_stream)
  other_is_capture = _same_stream(other, capture_stream)

  if other_is_capture and not self_is_capture:
    # side.wait_stream(capture): fork the side stream into this segment.
    _original_wait_stream(self, other)
    forked.add(self)
    return

  if self_is_capture and not other_is_capture:
    # capture.wait_stream(side): join only if the side stream still belongs to
    # the current capture.  A join written after a graph break is stale because
    # _end_current_segment already inserted the required join into the prior
    # segment.
    if _is_stream_capturing(other):
      _original_wait_stream(self, other)
      forked.discard(other)
    return

  _original_wait_stream(self, other)


def _install_wait_stream_hook() -> None:
  global _original_wait_stream, _wait_stream_hook_refcount
  with _wait_stream_hook_lock:
    if _wait_stream_hook_refcount == 0:
      _original_wait_stream = torch.cuda.Stream.wait_stream
      torch.cuda.Stream.wait_stream = _hooked_wait_stream  # type: ignore[method-assign]
    _wait_stream_hook_refcount += 1


def _uninstall_wait_stream_hook() -> None:
  global _original_wait_stream, _wait_stream_hook_refcount
  with _wait_stream_hook_lock:
    if _wait_stream_hook_refcount <= 0:
      raise RuntimeError("BCG wait_stream hook is not installed")
    _wait_stream_hook_refcount -= 1
    if _wait_stream_hook_refcount == 0:
      assert _original_wait_stream is not None
      torch.cuda.Stream.wait_stream = _original_wait_stream  # type: ignore[method-assign]
      _original_wait_stream = None


def _copy_output(dst: Any, src: Any) -> Any:
  """Copy eager replay output into capture-time bridge buffers."""
  if torch.is_tensor(dst) and torch.is_tensor(src):
    if dst.shape != src.shape:
      raise ValueError(
        "BCG eager output shape changed between capture and replay: "
        f"{tuple(dst.shape)} != {tuple(src.shape)}"
      )
    dst.copy_(src)
    return dst

  if isinstance(dst, tuple) and isinstance(src, tuple) and len(dst) == len(src):
    return tuple(_copy_output(d, s) for d, s in zip(dst, src))

  if isinstance(dst, list) and isinstance(src, list) and len(dst) == len(src):
    for index, src_item in enumerate(src):
      dst[index] = _copy_output(dst[index], src_item)
    return dst

  if isinstance(dst, dict) and isinstance(src, dict):
    if dst.keys() != src.keys():
      raise ValueError("BCG eager output dictionary keys changed during replay")
    for key, src_value in src.items():
      dst[key] = _copy_output(dst[key], src_value)
    return dst

  if hasattr(dst, "__dict__") and hasattr(src, "__dict__"):
    for key, src_value in vars(src).items():
      dst_value = getattr(dst, key, None)
      setattr(dst, key, _copy_output(dst_value, src_value))
    return dst

  # Non-tensor metadata is not consumed by a captured kernel.  Keep it fresh
  # for callers that inspect the eager result itself.
  return src


@dataclass
class EagerGraphBreak:
  """A saved ``breakable_fn`` and its capture-time bridge objects."""

  breakable_fn: Callable[..., Any]
  args: tuple[Any, ...]
  kwargs: dict[str, Any]
  output: Any

  def replay(self) -> Any:
    new_output = self.breakable_fn(*self.args, **self.kwargs)
    return _copy_output(self.output, new_output)


def eager_on_graph(
  enable: bool = True,
  capture_stub: Callable[..., Any] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
  """Keep the decorated function eager inside a breakable graph.

  Outside :class:`BreakableCUDAGraphCapture` the decorator is a transparent
  pass-through.  ``capture_stub`` may be supplied for a capture-only substitute
  when the real eager body cannot safely run during graph construction.
  """

  def decorator(inner: Callable[..., Any]) -> Callable[..., Any]:
    if not enable:
      return inner

    @wraps(inner)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
      capture = _current_capture.get()
      if capture is None:
        return inner(*args, **kwargs)

      capture._end_current_segment()
      try:
        output = (
          capture_stub(*args, **kwargs) if capture_stub is not None else inner(*args, **kwargs)
        )
        # Keep strong references to segment outputs used by the eager body and
        # to the eager output consumed by the next segment.  CUDA graphs retain
        # addresses, not Python tensor lifetimes.
        eager_break = EagerGraphBreak(
          breakable_fn=inner,
          args=args,
          kwargs=dict(kwargs),
          output=output,
        )
        capture.cuda_graph._eager_breaks.append(eager_break)
        capture.cuda_graph._break_fns.append(eager_break.replay)
      finally:
        capture._begin_new_segment()
      return output

    return wrapper

  return decorator


class BreakableCUDAGraph:
  """Captured graph segments interleaved with saved eager functions."""

  def __init__(self) -> None:
    self._segments: list[torch.cuda.CUDAGraph] = []
    self._eager_breaks: list[EagerGraphBreak] = []
    # Kept as explicit replay callables for compatibility with the terminology
    # used by SGLang and for lightweight introspection in tests/profilers.
    self._break_fns: list[Callable[[], Any]] = []

  @property
  def segments(self) -> tuple[torch.cuda.CUDAGraph, ...]:
    return tuple(self._segments)

  @property
  def breakable_fns(self) -> tuple[EagerGraphBreak, ...]:
    return tuple(self._eager_breaks)

  def replay(self) -> None:
    if len(self._segments) != len(self._break_fns) + 1:
      raise RuntimeError("Invalid BCG: expected exactly one more graph segment than eager breaks")

    stream_token = _current_capture_stream.set(torch.cuda.current_stream())
    try:
      for index, segment in enumerate(self._segments):
        segment.replay()
        if index < len(self._break_fns):
          self._break_fns[index]()
    finally:
      _current_capture_stream.reset(stream_token)


class BreakableCUDAGraphCapture:
  """Capture a body into CUDA graph segments separated by eager breaks."""

  def __init__(
    self,
    cuda_graph: BreakableCUDAGraph,
    *,
    pool: tuple[int, int] | None = None,
    stream: torch.cuda.Stream | None = None,
    capture_error_mode: str = "global",
  ) -> None:
    if not isinstance(cuda_graph, BreakableCUDAGraph):
      raise TypeError("cuda_graph must be a BreakableCUDAGraph")
    self.cuda_graph = cuda_graph
    self._pool = pool
    self._stream = stream
    self._capture_error_mode = capture_error_mode
    self._stream_context: Any = None
    self._capture_token: Token | None = None
    self._stream_token: Token | None = None
    self._forked_token: Token | None = None
    self._current_graph: torch.cuda.CUDAGraph | None = None

  def __enter__(self) -> Self:
    if self.cuda_graph._segments or self.cuda_graph._break_fns:
      raise RuntimeError("BreakableCUDAGraph instances can only be captured once")
    if _current_capture.get() is not None:
      raise RuntimeError("Nested BreakableCUDAGraphCapture is not supported")

    _install_wait_stream_hook()
    try:
      if self._stream is not None:
        self._stream_context = torch.cuda.stream(self._stream)
        self._stream_context.__enter__()
      active_stream = self._stream or torch.cuda.current_stream()
      self._capture_token = _current_capture.set(self)
      self._stream_token = _current_capture_stream.set(active_stream)
      self._forked_token = _forked_streams.set(set())
      self._begin_new_segment()
      return self
    except Exception:
      self._reset_context(None, None, None)
      _uninstall_wait_stream_hook()
      raise

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc: BaseException | None,
    traceback: TracebackType | None,
  ) -> bool:
    capture_error: Exception | None = None
    try:
      self._end_current_segment()
    except Exception as error:  # noqa: BLE001 - cleanup must run after capture failure
      capture_error = error
    finally:
      self._reset_context(exc_type, exc, traceback)
      _uninstall_wait_stream_hook()

    if capture_error is not None:
      raise capture_error
    return False

  def _reset_context(
    self,
    exc_type: type[BaseException] | None,
    exc: BaseException | None,
    traceback: TracebackType | None,
  ) -> None:
    if self._forked_token is not None:
      _forked_streams.reset(self._forked_token)
      self._forked_token = None
    if self._stream_token is not None:
      _current_capture_stream.reset(self._stream_token)
      self._stream_token = None
    if self._capture_token is not None:
      _current_capture.reset(self._capture_token)
      self._capture_token = None
    if self._stream_context is not None:
      self._stream_context.__exit__(exc_type, exc, traceback)
      self._stream_context = None

  def _begin_new_segment(self) -> None:
    if self._current_graph is not None:
      raise RuntimeError("A BCG segment is already being captured")
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin(
      pool=self._pool,
      capture_error_mode=self._capture_error_mode,
    )
    self._current_graph = graph

  def _end_current_segment(self) -> None:
    graph = self._current_graph
    if graph is None:
      raise RuntimeError("No active BCG segment to end")

    # CUDA rejects capture_end while a forked side stream is still
    # participating.  Insert joins directly through the original method so the
    # hook does not mutate the set while it is being drained.
    forked = _forked_streams.get()
    capture_stream = _current_capture_stream.get()
    if forked and capture_stream is not None:
      assert _original_wait_stream is not None
      for side_stream in tuple(forked):
        if _is_stream_capturing(side_stream):
          _original_wait_stream(capture_stream, side_stream)
      forked.clear()

    graph.capture_end()
    self.cuda_graph._segments.append(graph)
    self._current_graph = None


@eager_on_graph(enable=True)
def break_graph() -> None:
  """Insert an empty eager break into the active breakable graph."""


__all__ = [
  "BreakableCUDAGraph",
  "BreakableCUDAGraphCapture",
  "EagerGraphBreak",
  "break_graph",
  "eager_on_graph",
]
