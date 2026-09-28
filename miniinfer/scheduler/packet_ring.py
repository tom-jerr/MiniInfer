"""Caller-owned staging buffers for native scheduler execution packets.

The native core writes variable-length fields directly into CPU tensors.  A
slot may be reused only after its lease is released *and* any H2D event has
completed.  The ring is deliberately bounded: a full ring is backpressure,
never permission to overwrite a transfer still reading pinned memory.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from .native import Plan, SchedulerCore


INTEGER_FIELDS = (
  "request_ids", "req_pool_indices", "input_ids", "seq_lens",
  "prefix_lens", "extend_lens", "positions", "out_cache_loc",
  "block_table", "block_table_offsets", "future_indices",
  "future_generations", "output_future_indices",
  "output_future_generations", "top_ks", "accepted_lens_bound",
)
FLOAT_FIELDS = ("temperatures", "top_ps")


@dataclass
class _Slot:
  integers: torch.Tensor
  floats: torch.Tensor
  device_integers: torch.Tensor | None = None
  device_floats: torch.Tensor | None = None
  occupied: bool = False
  copy_done_event: object | None = None
  device_done_event: object | None = None
  device_busy: bool = False


class NativePacketRing:
  """A bounded ``overlap_depth + 1`` ring of native packet staging buffers.

  ``max_int_values`` and ``max_float_values`` are element counts, not bytes.
  Allocate pinned memory for asynchronous CUDA copies; CPU-only tests use
  ordinary host tensors.  Ownership of a slot is represented by PacketLease.
  """

  def __init__(self, overlap_depth: int, max_int_values: int,
               max_float_values: int, *, pin_memory: bool | None = None,
               reuse_device_buffers: bool = False,
               device: torch.device | str | None = None) -> None:
    if overlap_depth < 1 or max_int_values < 1 or max_float_values < 1:
      raise ValueError("depth and packet capacities must be positive")
    if pin_memory is None:
      pin_memory = torch.cuda.is_available()
    if reuse_device_buffers and (not pin_memory or device is None or
                                 torch.device(device).type != "cuda"):
      raise ValueError("persistent packet mirrors require pinned memory and a CUDA device")
    self.overlap_depth = overlap_depth
    self.reuse_device_buffers = reuse_device_buffers
    target = torch.device(device) if device is not None else None
    self._slots = [
      _Slot(torch.empty(max_int_values, dtype=torch.int64, pin_memory=pin_memory),
            torch.empty(max_float_values, dtype=torch.float32, pin_memory=pin_memory),
            torch.empty(max_int_values, dtype=torch.int64, device=target)
            if reuse_device_buffers else None,
            torch.empty(max_float_values, dtype=torch.float32, device=target)
            if reuse_device_buffers else None)
      for _ in range(overlap_depth + 1)
    ]
    self._next = 0
    self._lock = threading.Lock()

  @classmethod
  def from_limits(cls, *, overlap_depth: int, max_batch_tokens: int,
                  max_requests: int, max_context_tokens: int, page_tokens: int,
                  pin_memory: bool | None = None,
                  reuse_device_buffers: bool = False,
                  device: torch.device | str | None = None) -> NativePacketRing:
    """Size each slot for a bounded batch and its compact block table."""
    if min(max_batch_tokens, max_requests, max_context_tokens, page_tokens) < 1:
      raise ValueError("scheduler packet limits must be positive")
    max_blocks = max_requests * ceil(max_context_tokens / page_tokens)
    return cls(overlap_depth, 3 * max_batch_tokens + 12 * max_requests +
               max_blocks + 1, 2 * max_requests, pin_memory=pin_memory,
               reuse_device_buffers=reuse_device_buffers, device=device)

  @property
  def slot_count(self) -> int:
    return len(self._slots)

  @property
  def integer_capacity(self) -> int:
    return self._slots[0].integers.numel()

  @property
  def float_capacity(self) -> int:
    return self._slots[0].floats.numel()

  def pack(self, core: SchedulerCore, plan: Plan | int) -> PacketLease:
    """Write a plan into the next safe slot or raise BufferError on backpressure.

    ``BufferError`` leaves both the plan and every occupied slot unchanged.
    Consumers can retire or synchronize their oldest lease before retrying.
    """
    with self._lock:
      index = None
      for offset in range(len(self._slots)):
        candidate = (self._next + offset) % len(self._slots)
        slot = self._slots[candidate]
        if slot.occupied:
          continue
        if slot.copy_done_event is not None:
          if not slot.copy_done_event.query():
            continue
          slot.copy_done_event = None
        if slot.device_busy:
          continue
        if slot.device_done_event is not None:
          if not slot.device_done_event.query():
            continue
          slot.device_done_event = None
        slot.occupied = True
        index = candidate
        self._next = (candidate + 1) % len(self._slots)
        break
    if index is None:
      raise BufferError("all native packet slots are leased or have pending H2D copies")

    slot = self._slots[index]
    plan_id = plan.id if hasattr(plan, "id") else int(plan)
    try:
      metadata = dict(core._module.sched_packet_into(
        core.handle, plan_id, slot.integers, slot.floats))
    except BaseException:
      with self._lock:
        slot.occupied = False
      raise
    return PacketLease(self, index, metadata)


class PacketLease:
  """A CPU packet view with explicit H2D completion and reuse semantics."""

  def __init__(self, ring: NativePacketRing, index: int, metadata: dict) -> None:
    self._ring = ring
    self._index = index
    self._released = False
    self._uploaded = False
    self.metadata = metadata

  def _live_slot(self) -> _Slot:
    if self._released:
      raise RuntimeError("packet lease has been released")
    return self._ring._slots[self._index]

  def field(self, name: str) -> torch.Tensor:
    slot = self._live_slot()
    if name in INTEGER_FIELDS:
      offsets = self.metadata["int_offsets"]
      index = INTEGER_FIELDS.index(name)
      return slot.integers[int(offsets[index]):int(offsets[index + 1])]
    if name == "temperatures":
      return slot.floats[:int(self.metadata["temperature_count"])]
    if name == "top_ps":
      return slot.floats[int(self.metadata["temperature_count"]):
                         int(self.metadata["float_count"])]
    raise KeyError(name)

  def packet_view(self) -> dict:
    """Compatibility view for CPU validation without boxing arrays via FFI."""
    self._live_slot()
    return {**self.metadata,
            **{name: self.field(name) for name in INTEGER_FIELDS + FLOAT_FIELDS}}

  def upload(self, *, stream: torch.cuda.Stream) -> DevicePacket:
    """Copy the used ranges to CUDA and record the final H2D event on stream."""
    slot = self._live_slot()
    if self._uploaded:
      raise RuntimeError("packet was already uploaded")
    if not slot.integers.is_pinned() or not slot.floats.is_pinned():
      raise RuntimeError("asynchronous H2D requires pinned packet buffers")
    integer_count = int(self.metadata["int_offsets"][-1])
    float_count = int(self.metadata["float_count"])
    with torch.cuda.stream(stream):
      if slot.device_integers is None:
        integers = slot.integers[:integer_count].to(stream.device, non_blocking=True)
        floats = slot.floats[:float_count].to(stream.device, non_blocking=True)
      else:
        if slot.device_integers.device != stream.device:
          raise ValueError("persistent packet mirror and H2D stream use different devices")
        integers = slot.device_integers[:integer_count]
        floats = slot.device_floats[:float_count]
        integers.copy_(slot.integers[:integer_count], non_blocking=True)
        floats.copy_(slot.floats[:float_count], non_blocking=True)
      event = torch.cuda.Event()
      event.record(stream)
    with self._ring._lock:
      slot.copy_done_event = event
      if slot.device_integers is not None:
        slot.device_busy = True
    self._uploaded = True
    return DevicePacket(integers, floats, self.metadata, event,
                        self._ring if slot.device_integers is not None else None,
                        self._index if slot.device_integers is not None else None)

  def release(self) -> None:
    if self._released:
      return
    with self._ring._lock:
      self._ring._slots[self._index].occupied = False
    self._released = True

  def __enter__(self) -> PacketLease:
    return self

  def __exit__(self, *exc_info) -> None:
    self.release()


@dataclass
class DevicePacket:
  integers: torch.Tensor
  floats: torch.Tensor
  metadata: dict
  copy_done_event: torch.cuda.Event
  _ring: NativePacketRing | None = None
  _slot_index: int | None = None
  _consumer_marked: bool = False

  def wait_on(self, stream: torch.cuda.Stream) -> None:
    """Make a consumer stream wait without synchronizing the CPU."""
    stream.wait_event(self.copy_done_event)

  def mark_consumed(self, stream: torch.cuda.Stream) -> None:
    """Release a persistent GPU mirror after its last consumer is enqueued.

    For a real forward this must be called after forward *and sampling* have
    been enqueued on ``stream``.  The ring refuses reuse until that event fires.
    """
    if self._ring is None:
      return
    if self._consumer_marked:
      raise RuntimeError("native device packet consumer was already marked")
    done = torch.cuda.Event()
    done.record(stream)
    with self._ring._lock:
      slot = self._ring._slots[self._slot_index]
      slot.device_done_event = done
      slot.device_busy = False
    self._consumer_marked = True

  def field(self, name: str) -> torch.Tensor:
    if name in INTEGER_FIELDS:
      offsets = self.metadata["int_offsets"]
      index = INTEGER_FIELDS.index(name)
      return self.integers[int(offsets[index]):int(offsets[index + 1])]
    if name == "temperatures":
      return self.floats[:int(self.metadata["temperature_count"])]
    if name == "top_ps":
      return self.floats[int(self.metadata["temperature_count"]):
                         int(self.metadata["float_count"])]
    raise KeyError(name)
