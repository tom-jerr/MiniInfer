"""Python binding for the C++ ``SchedulerCore`` (request FSM + KV ledger owner).

The C++ core is the single writer of request state, page ownership and the
block-aligned radix index; this module only marshals values across the TVM-FFI
boundary and keeps the numeric handle alive. Plan handles are re-validated by the
core on every transition, so wrapping them in :class:`Plan` is a convenience, not
a trust boundary.

Build the native module first::

    python csrc/scheduler/build.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from pathlib import Path

from typing_extensions import Self

FULL_GROUP = 0


class StatusCode(IntEnum):
  """Mirror of ``miniinfer::sched::StatusCode``."""

  OK = 0
  INVALID_ARGUMENT = 1
  NOT_FOUND = 2
  REJECTED = 3
  CONFLICT = 4
  UNAVAILABLE = 5
  INTERNAL = 6


class RequestPhase(IntEnum):
  """Mirror of ``miniinfer::sched::RequestPhase``."""

  WAITING = 0
  WAIT_KV = 1
  PREFILL = 2
  DECODE = 3
  RESULT_PENDING = 4
  RETIRING = 5
  FINISHED = 6


class PlanState(IntEnum):
  """Mirror of ``miniinfer::sched::PlanState``."""

  DRAFT = 0
  RESERVED = 1
  TRANSFERRING = 2
  EXECUTABLE = 3
  SUBMITTED = 4
  COMPLETED = 5
  ABORTING = 6
  RETIRING = 7
  RETIRED = 8


class ForwardMode(IntEnum):
  """Mirror of ``miniinfer::sched::ForwardMode``."""

  IDLE = 0
  EXTEND = 1
  DECODE = 2
  MIXED = 3


class PdrRole(IntEnum):
  """Mirror of ``miniinfer::sched::PdrRole``."""

  COLOCATED = 0
  PREFILL = 1
  DECODE = 2


class SchedulerError(RuntimeError):
  """A non-OK status returned by the native core."""

  def __init__(self, code: StatusCode, message: str) -> None:
    # The native Status::ToString() already prefixes the status code name.
    super().__init__(message if message else code.name)
    self.code = code
    self.message = message


class SchedulerUnavailable(RuntimeError):
  """The native scheduler library could not be loaded."""


class NativeSchedulerResources:
  """Physical buffers owned by the native scheduler's page and future leases.

  Pass raw KV storage and a request-to-token tensor. Do not also allocate these
  pages or request rows through ``KVCacheManager`` while this bridge is active.
  The scheduler owns page/slot identity; this class checks its plans against the
  actual tensor bounds before a plan can be returned to the execution side.
  """

  def __init__(self, kv_storage, req_to_token, future_token_ids,
               *, direct_page_table: bool = False) -> None:
    self.kv_storage = kv_storage
    self.req_to_token = req_to_token
    self.future_token_ids = future_token_ids
    # Direct attention consumers never read req_to_token.  For a plain decode,
    # the native VerifyPlanInternal plus init-time physical geometry check
    # covers page/write bounds; future leases still take full preflight.
    self.direct_page_table = direct_page_table
    self._future_generations: dict[int, int] = {}
    self._sample_events: dict[tuple[int, int], object] = {}

  def validate_config(self, config: dict) -> None:
    import torch

    page_tokens = int(config.get("page_tokens", 256))
    total_pages = int(config.get("total_pages", 1024))
    max_requests = int(config.get("max_requests", 256))
    max_future_slots = int(config.get("max_future_slots", 64))
    if self.kv_storage.page_size != page_tokens:
      raise ValueError("native page_tokens differs from physical KV page_size")
    expected_tokens = total_pages * page_tokens
    buffers = list(self.kv_storage.k_buffer) + list(self.kv_storage.v_buffer)
    if not buffers or len(self.kv_storage.k_buffer) != len(self.kv_storage.v_buffer):
      raise ValueError("physical K/V layer layout is incomplete")
    if len(self.kv_storage.k_buffer) != int(config.get("num_layers", 1)):
      raise ValueError("native model layer count differs from physical KV storage")
    device = buffers[0].device
    dtype = buffers[0].dtype
    if any(buf.ndim != 3 or buf.shape[0] != expected_tokens or
           buf.device != device or buf.dtype != dtype for buf in buffers):
      raise ValueError("native total_pages does not match all physical KV tensors")
    if any(buf.shape[1] != int(config.get("num_kv_heads", 1)) for buf in buffers):
      raise ValueError("native KV head count differs from physical KV storage")
    if any(buf.shape[2] != int(config.get("head_dim", 1)) for buf in buffers):
      raise ValueError("native head_dim differs from physical KV storage")
    if buffers[0].element_size() != int(config.get("dtype_bytes", 2)):
      raise ValueError("native KV dtype differs from physical KV storage")
    if self.req_to_token.ndim != 2 or self.req_to_token.shape[0] < max_requests or \
        self.req_to_token.device != device:
      raise ValueError("native request slots do not fit the physical request table")
    if self.future_token_ids.ndim != 1 or self.future_token_ids.numel() < max_future_slots + 1 or \
        self.future_token_ids.device != device or self.future_token_ids.dtype != torch.int64:
      raise ValueError("native future slots do not fit the physical future tensor")

  def register_future(self, index: int, generation: int) -> None:
    if index < 1 or index >= self.future_token_ids.numel() or generation < 1:
      raise ValueError("future lease is outside the physical GPU buffer")
    for key in [key for key in self._sample_events if key[0] == index]:
      del self._sample_events[key]
    self._future_generations[index] = generation

  def validate_packet(self, packet: dict, config: dict) -> None:
    import torch

    if isinstance(packet["block_table"], torch.Tensor):
      self._validate_tensor_packet(packet, config)
      return
    if int(packet["abi_version"]) != 2:
      raise ValueError("native packet ABI does not use compact block tables")
    page_tokens = int(config.get("page_tokens", 256))
    total_pages = int(config.get("total_pages", 1024))
    reserved_pages = int(config.get("reserved_pages", 1))
    rows = int(packet["batch_size"])
    offsets = packet["block_table_offsets"]
    blocks = packet["block_table"]
    if len(offsets) != rows + 1 or offsets[0] != 0 or offsets[-1] != len(blocks):
      raise ValueError("native block table offsets are invalid")
    if any(p < reserved_pages or p >= total_pages for p in blocks):
      raise ValueError("native plan references a page outside physical KV storage")
    if len(packet["future_indices"]) != rows or len(packet["future_generations"]) != rows:
      raise ValueError("native future input rows are invalid")
    if len({int(slot) for slot in packet["req_pool_indices"]}) != rows:
      raise ValueError("native plan reuses a physical request row")
    write_index = 0
    writes: set[int] = set()
    for row in range(rows):
      seq = int(packet["seq_lens"][row])
      prefix = int(packet["prefix_lens"][row])
      extend = int(packet["extend_lens"][row])
      request_slot = int(packet["req_pool_indices"][row])
      if seq != prefix + extend or seq > self.req_to_token.shape[1] or \
          request_slot < 0 or request_slot >= self.req_to_token.shape[0]:
        raise ValueError("native plan exceeds physical request table bounds")
      if offsets[row + 1] - offsets[row] != (seq + page_tokens - 1) // page_tokens:
        raise ValueError("native block row does not cover its context")
      for position in range(prefix, seq):
        page = int(blocks[offsets[row] + position // page_tokens])
        slot = page * page_tokens + position % page_tokens
        if slot >= self.kv_storage.k_buffer[0].shape[0] or \
            int(packet["out_cache_loc"][write_index]) != slot or slot in writes:
          raise ValueError("native plan writes an invalid or duplicate physical KV slot")
        writes.add(slot)
        write_index += 1
      index = int(packet["future_indices"][row])
      generation = int(packet["future_generations"][row])
      if index == 0 and generation != 0:
        raise ValueError("future generation exists without an input slot")
      if index and (index >= self.future_token_ids.numel() or
                    self._future_generations.get(index) != generation):
        raise ValueError("native consumer references a stale physical future slot")
      output_index = int(packet["output_future_indices"][row])
      output_generation = int(packet["output_future_generations"][row])
      if output_index == 0 and output_generation != 0:
        raise ValueError("future generation exists without an output slot")
      if output_index and (output_index >= self.future_token_ids.numel() or
                           self._future_generations.get(output_index) != output_generation):
        raise ValueError("native producer output future lease is stale")
    if write_index != len(packet["out_cache_loc"]):
      raise ValueError("native plan write count differs from its geometry")

  def _validate_tensor_packet(self, packet: dict, config: dict) -> None:
    """Vectorized host preflight for the native tensor packet path."""
    import torch

    if int(packet["abi_version"]) != 2:
      raise ValueError("native packet ABI does not use compact block tables")
    page_tokens = int(config.get("page_tokens", 256))
    total_pages = int(config.get("total_pages", 1024))
    reserved_pages = int(config.get("reserved_pages", 1))
    rows = int(packet["batch_size"])
    offsets = packet["block_table_offsets"]
    blocks = packet["block_table"]
    seq = packet["seq_lens"]
    prefix = packet["prefix_lens"]
    extend = packet["extend_lens"]
    request_rows = packet["req_pool_indices"]
    writes = packet["out_cache_loc"]
    if any(tensor.device.type != "cpu" or tensor.dtype != torch.int64
           for tensor in (offsets, blocks, seq, prefix, extend, request_rows, writes)):
      raise ValueError("native packed packet must contain CPU int64 fields")
    if offsets.numel() != rows + 1 or offsets[0].item() != 0 or \
        offsets[-1].item() != blocks.numel() or \
        seq.numel() != rows or prefix.numel() != rows or extend.numel() != rows or \
        request_rows.numel() != rows:
      raise ValueError("native block table offsets or rows are invalid")
    if blocks.numel() and bool(((blocks < reserved_pages) |
                                (blocks >= total_pages)).any()):
      raise ValueError("native plan references a page outside physical KV storage")
    if rows:
      if bool(((request_rows < 0) | (request_rows >= self.req_to_token.shape[0])).any()) or \
          torch.unique(request_rows).numel() != rows:
        raise ValueError("native plan reuses an invalid physical request row")
      if bool(((seq != prefix + extend) | (seq > self.req_to_token.shape[1]) |
               (prefix < 0) | (extend < 0)).any()):
        raise ValueError("native plan exceeds physical request table bounds")
      required_blocks = torch.div(seq + page_tokens - 1, page_tokens,
                                  rounding_mode="floor")
      if not torch.equal(offsets[1:] - offsets[:-1], required_blocks):
        raise ValueError("native block row does not cover its context")

    total_writes = int(extend.sum())
    if writes.numel() != total_writes:
      raise ValueError("native plan write count differs from its geometry")
    if total_writes:
      write_starts = torch.cat((torch.zeros(1, dtype=torch.int64),
                                torch.cumsum(extend, dim=0)[:-1]))
      row_ids = torch.repeat_interleave(torch.arange(rows), extend)
      positions = torch.arange(total_writes) - write_starts[row_ids] + prefix[row_ids]
      page_indices = offsets[row_ids] + torch.div(positions, page_tokens,
                                                   rounding_mode="floor")
      expected = blocks[page_indices] * page_tokens + positions.remainder(page_tokens)
      if not torch.equal(writes, expected) or \
          bool((writes >= self.kv_storage.k_buffer[0].shape[0]).any()) or \
          torch.unique(writes).numel() != total_writes:
        raise ValueError("native plan writes an invalid or duplicate physical KV slot")

    for name in ("future_indices", "future_generations", "output_future_indices",
                 "output_future_generations"):
      if packet[name].numel() != rows:
        raise ValueError("native future rows are invalid")
    for index, generation, output_index, output_generation in zip(
        packet["future_indices"].tolist(), packet["future_generations"].tolist(),
        packet["output_future_indices"].tolist(),
        packet["output_future_generations"].tolist()):
      for slot, version in ((index, generation), (output_index, output_generation)):
        if slot == 0 and version != 0:
          raise ValueError("future generation exists without a slot")
        if slot and (slot < 0 or slot >= self.future_token_ids.numel() or
                     self._future_generations.get(slot) != version):
          raise ValueError("native plan references a stale physical future slot")

  def materialize_page_table(self, packet: dict, config: dict):
    """Expand compact block ids into the real request table on the current stream.

    Returns a CUDA event for a different execution stream to wait on, or ``None``
    for CPU storage. The full token table stays on the device; it never crosses
    the FFI boundary.
    """
    import torch

    self.validate_packet(packet, config)
    rows = int(packet["batch_size"])
    if rows == 0:
      return None
    device = self.req_to_token.device
    page_tokens = int(config.get("page_tokens", 256))
    lengths = torch.as_tensor(packet["seq_lens"], dtype=torch.long, device=device)
    width = int(max(packet["seq_lens"]))
    positions = torch.arange(width, dtype=torch.long, device=device).unsqueeze(0)
    offsets = torch.as_tensor(packet["block_table_offsets"][:-1],
                              dtype=torch.long, device=device).unsqueeze(1)
    pages = torch.as_tensor(packet["block_table"], dtype=torch.long, device=device)
    block_indices = (offsets + positions // page_tokens).clamp_(max=pages.numel() - 1)
    slots = pages[block_indices] * page_tokens + positions % page_tokens
    slots.masked_fill_(positions >= lengths.unsqueeze(1), 0)
    req_slots = torch.as_tensor(packet["req_pool_indices"], dtype=torch.long, device=device)
    self.req_to_token[:, :width].index_copy_(0, req_slots, slots.to(self.req_to_token.dtype))
    if not self.req_to_token.is_cuda:
      return None
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event

  def materialize_packed_page_table(self, lease, device_packet, config: dict,
                                    *, validated: bool = False):
    """Build the device request table from a validated compact native packet.

    ``lease`` supplies CPU values for preflight checks; ``device_packet`` holds
    the matching H2D copy. The consumer stream waits for that copy event before
    reading its block table. The caller may release the CPU lease afterwards;
    its ring still defers reuse until H2D finishes.
    """
    import torch

    packet = lease.packet_view()
    if not validated:
      self.validate_packet(packet, config)
    rows = int(lease.metadata["batch_size"])
    if rows == 0:
      return None
    if not self.req_to_token.is_cuda:
      raise ValueError("packed H2D page table requires CUDA request storage")
    device = self.req_to_token.device
    if device_packet.integers.device != device:
      raise ValueError("packet and request table are on different CUDA devices")
    stream = torch.cuda.current_stream(device)
    device_packet.wait_on(stream)

    page_tokens = int(config.get("page_tokens", 256))
    width = int(packet["seq_lens"].max())
    positions = torch.arange(width, dtype=torch.long, device=device).unsqueeze(0)
    lengths = device_packet.field("seq_lens")
    offsets = device_packet.field("block_table_offsets")[:-1].unsqueeze(1)
    pages = device_packet.field("block_table")
    block_indices = (offsets + positions // page_tokens).clamp_(max=pages.numel() - 1)
    slots = pages[block_indices] * page_tokens + positions % page_tokens
    slots.masked_fill_(positions >= lengths.unsqueeze(1), 0)
    request_rows = device_packet.field("req_pool_indices")
    self.req_to_token[:, :width].index_copy_(0, request_rows,
                                              slots.to(self.req_to_token.dtype))
    event = torch.cuda.Event()
    event.record(stream)
    return event

  def store_sampled_tokens(self, packet: dict, next_token_ids) -> None:
    """Queue actual sampled tokens into leased GPU slots on the current stream."""
    import torch

    rows = [i for i, index in enumerate(packet["output_future_indices"]) if index]
    if not rows:
      return
    if next_token_ids.device != self.future_token_ids.device or \
        next_token_ids.dtype != torch.int64 or next_token_ids.numel() != packet["batch_size"]:
      raise ValueError("sampler output does not match the native batch or device")
    for row in rows:
      index = int(packet["output_future_indices"][row])
      generation = int(packet["output_future_generations"][row])
      if self._future_generations.get(index) != generation:
        raise ValueError("sample destination lease changed before GPU write")
    indices = torch.tensor([packet["output_future_indices"][i] for i in rows],
                           dtype=torch.long, device=self.future_token_ids.device)
    source_rows = torch.tensor(rows, dtype=torch.long, device=self.future_token_ids.device)
    self.future_token_ids.index_copy_(0, indices, next_token_ids.index_select(0, source_rows))
    if self.future_token_ids.is_cuda:
      event = torch.cuda.Event()
      event.record(torch.cuda.current_stream(self.future_token_ids.device))
    else:
      event = True
    for row in rows:
      self._sample_events[(int(packet["output_future_indices"][row]),
                           int(packet["output_future_generations"][row]))] = event

  def resolve_input_ids(self, packet: dict, input_ids):
    """Replace future placeholders with real sampled tokens before model forward."""
    import torch

    if input_ids.device != self.future_token_ids.device or input_ids.dtype != torch.int64 or \
        input_ids.numel() != len(packet["input_ids"]):
      raise ValueError("native input tensor does not match the batch or device")
    positions = []
    indices = []
    offset = 0
    for row, (index, generation) in enumerate(zip(packet["future_indices"],
                                                   packet["future_generations"])):
      index, generation = int(index), int(generation)
      if index:
        if self._future_generations.get(index) != generation:
          raise ValueError("future lease changed before GPU input resolution")
        event = self._sample_events.get((index, generation))
        if event is None:
          raise RuntimeError("producer sample was not queued before consumer forward")
        if self.future_token_ids.is_cuda:
          torch.cuda.current_stream(self.future_token_ids.device).wait_event(event)
        positions.append(offset)
        indices.append(index)
      offset += int(packet["extend_lens"][row])
    if positions:
      device = self.future_token_ids.device
      at = torch.tensor(positions, dtype=torch.long, device=device)
      src = torch.tensor(indices, dtype=torch.long, device=device)
      input_ids.index_copy_(0, at, self.future_token_ids.index_select(0, src))
    return input_ids


def _library_path() -> Path:
  override = os.environ.get("MINIINFER_SCHEDULER_LIBRARY")
  if override:
    return Path(override).expanduser().resolve()
  return Path(__file__).resolve().parent / "lib" / "libminiinfer_scheduler.so"


@lru_cache(maxsize=1)
def load_scheduler():
  """Loads the native scheduler module, raising :class:`SchedulerUnavailable` if absent."""
  try:
    import tvm_ffi
  except ImportError as exc:  # pragma: no cover - depends on the environment
    raise SchedulerUnavailable(
      "MiniInfer scheduler core requires apache-tvm-ffi. Install the project dependencies."
    ) from exc

  library = _library_path()
  if not library.is_file():
    raise SchedulerUnavailable(
      f"MiniInfer scheduler library was not found at {library}. "
      "Build it with: python csrc/scheduler/build.py"
    )
  return tvm_ffi.load_module(library)


def is_available() -> bool:
  """Return whether the TVM-FFI runtime and compiled scheduler library are present."""
  try:
    import tvm_ffi  # noqa: F401
  except ImportError:
    return False
  return _library_path().is_file()


@dataclass(frozen=True)
class StepResult:
  """Outcome of :meth:`SchedulerCore.step` for one execution round."""

  plan: int
  mode: ForwardMode
  batch_size: int
  request_ids: tuple[int, ...]
  prefix_lens: tuple[int, ...]
  extend_lens: tuple[int, ...]
  packet: dict


class SchedulerCore:
  """Owner of the request FSM, physical page ledger and radix prefix index."""

  def __init__(self, config: dict, resources: NativeSchedulerResources | None = None) -> None:
    if resources is not None:
      resources.validate_config(config)
    self._module = load_scheduler()
    self._config = dict(config)
    self._resources = resources
    self._validation_ring = None
    self._handle = int(self._module.sched_create(config))

  # -- lifecycle ------------------------------------------------------------

  @property
  def handle(self) -> int:
    if self._handle == 0:
      raise RuntimeError("scheduler core has been destroyed")
    return self._handle

  def close(self) -> None:
    if self._handle:
      self._module.sched_destroy(self._handle)
      self._handle = 0

  def __enter__(self) -> Self:
    return self

  def __exit__(self, *exc_info) -> None:
    self.close()

  def __del__(self) -> None:  # pragma: no cover - best effort cleanup
    try:
      self.close()
    # A raising destructor is worse than a swallowed one.
    except Exception:  # noqa: BLE001, S110
      pass

  # -- status helpers -------------------------------------------------------

  def last_error(self) -> str:
    return str(self._module.sched_last_error(self.handle))

  def _check(self, code: int, check: bool) -> int:
    code = int(code)
    if check and code != 0:
      raise SchedulerError(StatusCode(code), self.last_error())
    return code

  def _call(self, name: str, *args, check: bool = True):
    return self._check(getattr(self._module, name)(self.handle, *args), check)

  # -- ingress --------------------------------------------------------------

  def enqueue(
    self,
    request_id: int,
    input_ids,
    max_new_tokens: int = 256,
    context_limit: int = 8192,
    origin: PdrRole = PdrRole.COLOCATED,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = -1,
    ignore_eos: bool = False,
  ) -> None:
    """Admits a request into the WAITING state."""
    self._call(
      "sched_enqueue",
      request_id,
      [int(t) for t in input_ids],
      max_new_tokens,
      context_limit,
      int(origin),
      float(temperature),
      float(top_p),
      top_k,
      int(ignore_eos),
    )

  def cancel(self, request_id: int, check: bool = True) -> int:
    return self._call("sched_cancel", request_id, check=check)

  def submit_draft(self, request_id: int, generation: int, drafts) -> int:
    return self._call("sched_submit_draft", request_id, generation, [int(t) for t in drafts])

  def output_tokens(self, request_id: int) -> list[int]:
    return [int(t) for t in self._module.sched_output_tokens(self.handle, request_id)]

  def request(self, request_id: int) -> dict:
    """Returns the request state, or ``{"found": 0}`` when the id is unknown."""
    return dict(self._module.sched_request(self.handle, request_id))

  def request_ids(self) -> list[int]:
    return [int(t) for t in self._module.sched_request_ids(self.handle)]

  # -- planning -------------------------------------------------------------

  def plan(
    self,
    max_batch_tokens: int = 8192,
    max_batch_seqs: int = 256,
    max_prefill_tokens: int = 8192,
    chunk_tokens: int = 0,
    max_pages: int = 0,
    allow_prefill: bool = True,
    allow_decode: bool = True,
    reserved_blocks: int = 0,
    depends_on: int = 0,
  ) -> Plan:
    """Plans one batch. Always returns a handle; ``plan.size == 0`` means nothing was admitted."""
    plan_id = int(
      self._module.sched_plan(
        self.handle,
        max_batch_tokens,
        max_batch_seqs,
        max_prefill_tokens,
        chunk_tokens,
        max_pages,
        int(allow_prefill),
        int(allow_decode),
        reserved_blocks,
        depends_on,
      )
    )
    if plan_id < 0:
      raise SchedulerError(StatusCode(-plan_id), self.last_error())
    plan = Plan(self, plan_id)
    if self._resources is not None and plan.size:
      try:
        self._validate_packed_plan(plan.id)
      except Exception:
        plan.abort()
        raise
    return plan

  def _validate_packed_plan(self, plan: int) -> None:
    """Validate physical geometry without boxing every packet element via FFI."""
    if self._resources is None:
      return
    if self._resources.direct_page_table and bool(
        self._module.sched_decode_preflight_covered(self.handle, plan)):
      return
    from .packet_ring import NativePacketRing

    footprint = dict(self._module.sched_packet_footprint(self.handle, plan))
    required_ints = max(1, int(footprint["integers"]))
    required_floats = max(1, int(footprint["floats"]))
    ring = self._validation_ring
    if ring is None or ring.integer_capacity < required_ints or \
        ring.float_capacity < required_floats:
      ring = NativePacketRing(1, required_ints, required_floats, pin_memory=False)
      self._validation_ring = ring
    with ring.pack(self, plan) as lease:
      self._resources.validate_packet(lease.packet_view(), self._config)

  def packet(self, plan: int) -> dict:
    return dict(self._module.sched_packet(self.handle, plan))

  def packet_into(self, plan: int, ring):
    """Pack variable-length fields into a caller-owned CPU ring slot.

    The returned lease must be released after use. If it has been uploaded,
    the ring still waits for its H2D event before reusing the slot.
    """
    return ring.pack(self, plan)

  def verify_plan(self, plan: int, check: bool = True) -> int:
    status = self._call("sched_verify_plan", plan, check=check)
    if status == 0 and self._resources is not None and self.plan_size(plan):
      self._validate_packed_plan(plan)
    return status

  def plan_state(self, plan: int) -> PlanState:
    return PlanState(int(self._module.sched_plan_state(self.handle, plan)))

  def plan_size(self, plan: int) -> int:
    return int(self._module.sched_plan_size(self.handle, plan))

  def plan_generation(self, plan: int) -> int:
    return int(self._module.sched_plan_generation(self.handle, plan))

  def abort_plan(self, plan: int, event: int = 0, check: bool = True) -> int:
    return self._call("sched_abort_plan", plan, event, check=check)

  # -- events ---------------------------------------------------------------

  def alloc_event(self) -> int:
    return int(self._module.sched_alloc_event(self.handle))

  def signal_event(self, event: int, check: bool = True) -> int:
    return self._call("sched_signal_event", event, check=check)

  # -- maintenance ----------------------------------------------------------

  def drain(self) -> int:
    return int(self._module.sched_drain(self.handle))

  def evict(self, needed_pages: int, check: bool = True) -> int:
    return self._call("sched_evict", needed_pages, check=check)

  def stats(self) -> dict:
    return dict(self._module.sched_stats(self.handle))

  def config(self) -> dict:
    return dict(self._module.sched_config(self.handle))

  def check_invariants(self, check: bool = True) -> int:
    return self._call("sched_check_invariants", check=check)

  def probe_prefix(self, tokens, group: int = FULL_GROUP) -> dict:
    return dict(self._module.sched_probe_prefix(self.handle, [int(t) for t in tokens], group))

  # -- overlap futures ------------------------------------------------------

  def alloc_future_input(self, request_id: int, generation: int, producer: int) -> tuple[int, int]:
    """Attaches a future slot to a request, returning ``(index, slot_generation)``.

    The generation must be echoed back to :meth:`read_future`; the core rejects a
    recycled slot instead of returning a stale token.
    """
    out = dict(self._module.sched_alloc_future(self.handle, request_id, generation, producer))
    status = int(out.get("status", 0))
    if status != 0:
      raise SchedulerError(StatusCode(status), self.last_error())
    index, slot_generation = int(out["index"]), int(out["generation"])
    if self._resources is not None:
      self._resources.register_future(index, slot_generation)
    return index, slot_generation

  def read_future(self, index: int, generation: int) -> int:
    """Reads a resolved future token; a negative return encodes the failing status code."""
    token = int(self._module.sched_read_future(self.handle, index, generation))
    if token < 0:
      raise SchedulerError(StatusCode(-token), self.last_error())
    return token

  # -- PD separation --------------------------------------------------------

  @staticmethod
  def _decode_status(out: dict, message: str) -> dict:
    """Pops the ``status`` key from a structured result, raising on a non-OK code."""
    status = int(out.pop("status", 0))
    if status != 0:
      raise SchedulerError(StatusCode(status), message)
    return out

  def take_handoff(self, request_id: int) -> dict:
    """Takes the emitted KV descriptor; the returned dict round-trips into attach_handoff."""
    out = dict(self._module.sched_take_handoff(self.handle, request_id))
    return self._decode_status(out, self.last_error())

  def attach_handoff(self, handoff: dict, same_pool: bool, check: bool = True) -> int:
    """Adopts a KV handoff; the negative return encodes the failing status code."""
    attached = int(self._module.sched_attach_handoff(self.handle, handoff, int(same_pool)))
    if attached < 0:
      if check:
        raise SchedulerError(StatusCode(-attached), self.last_error())
      return attached
    return attached

  def reserve_handoff_pages(self, request_id: int, generation: int, blocks: int) -> dict:
    """Reserves local destinations for a remote handoff, one page per full block."""
    out = dict(
      self._module.sched_reserve_handoff_pages(self.handle, request_id, generation, blocks)
    )
    return self._decode_status(out, self.last_error())

  def complete_handoff(
    self, request_id: int, generation: int, page_ids, page_generations, check: bool = True
  ) -> int:
    return self._call(
      "sched_complete_handoff",
      request_id,
      generation,
      [int(p) for p in page_ids],
      [int(g) for g in page_generations],
      check=check,
    )

  # -- convenience ----------------------------------------------------------

  def step(
    self,
    token_ids,
    accepted_lens,
    *,
    max_batch_tokens: int = 8192,
    max_batch_seqs: int = 256,
    max_prefill_tokens: int = 8192,
    chunk_tokens: int = 0,
    depends_on: int = 0,
    finished=None,
    check_invariants: bool = False,
  ) -> StepResult:
    """Runs one full round: plan -> loads -> resolve -> forward -> complete -> event.

    ``token_ids`` is the flat sampler output; ``accepted_lens`` has one entry per
    admitted row. Returns an idle result when nothing was admitted.
    """
    plan = self.plan(
      max_batch_tokens=max_batch_tokens,
      max_batch_seqs=max_batch_seqs,
      max_prefill_tokens=max_prefill_tokens,
      chunk_tokens=chunk_tokens,
      depends_on=depends_on,
    )
    with plan:
      if plan.size == 0:
        return StepResult(plan.id, ForwardMode.IDLE, 0, (), (), (), {})
      flat_tokens = [int(t) for t in token_ids]
      accepted = [int(v) for v in accepted_lens]
      done_flags = [0] * len(accepted) if finished is None else [int(v) for v in finished]
      plan.verify()
      plan.submit_loads()
      plan.resolve(0)
      event = self.alloc_event()
      plan.submit_forward(event)
      plan.complete(flat_tokens, accepted, done_flags, event)
      self.signal_event(event)
      packet = plan.packet
      result = StepResult(
        plan=plan.id,
        mode=ForwardMode(int(packet["mode"])),
        batch_size=int(packet["batch_size"]),
        request_ids=tuple(int(v) for v in packet["request_ids"]),
        prefix_lens=tuple(int(v) for v in packet["prefix_lens"]),
        extend_lens=tuple(int(v) for v in packet["extend_lens"]),
        packet=packet,
      )
    if check_invariants:
      self.check_invariants()
    return result


class Plan:
  """Move-only plan handle mirrored on the Python side.

  Dropping the handle (or raising inside a ``with`` block) aborts the plan, which
  matches the C++ destructor contract: resources go back to the core immediately
  when no device work was issued, otherwise the core retires them once events fire.
  """

  def __init__(self, core: SchedulerCore, plan_id: int) -> None:
    self._core = core
    self.id = int(plan_id)
    self._closed = False

  @property
  def core(self) -> SchedulerCore:
    return self._core

  @property
  def size(self) -> int:
    return self._core.plan_size(self.id)

  @property
  def state(self) -> PlanState:
    return self._core.plan_state(self.id)

  @property
  def generation(self) -> int:
    return self._core.plan_generation(self.id)

  @property
  def packet(self) -> dict:
    return self._core.packet(self.id)

  def pack(self, ring):
    """Return a lease containing this packet without per-element FFI boxing."""
    return self._core.packet_into(self.id, ring)

  def verify(self) -> int:
    return self._core.verify_plan(self.id)

  def _stage(self, name: str, *args) -> Plan:
    """Runs a stage transition; the negative return encodes the failing status code."""
    staged = int(getattr(self._core._module, name)(self._core.handle, self.id, *args))
    if staged < 0:
      raise SchedulerError(StatusCode(-staged), self._core.last_error())
    return self

  def submit_loads(self) -> Plan:
    return self._stage("sched_submit_loads")

  def resolve(self, stream: int = 0) -> Plan:
    return self._stage("sched_resolve", stream)

  def submit_forward(self, forward_done: int) -> Plan:
    if self._core._resources is not None:
      self.verify()
    return self._stage("sched_submit_forward", forward_done)

  def complete(self, token_ids, accepted_lens, finished, done_event: int) -> Plan:
    self._core._call(
      "sched_complete",
      self.id,
      [int(t) for t in token_ids],
      [int(v) for v in accepted_lens],
      [int(v) for v in finished],
      done_event,
    )
    return self

  def abort(self, event: int = 0, check: bool = True) -> int:
    if self._closed:
      return 0
    self._closed = True
    return self._core.abort_plan(self.id, event, check=check)

  def __enter__(self) -> Self:
    return self

  def __exit__(self, exc_type, exc, tb) -> bool:
    if exc_type is not None:
      self.abort()
    return False

  def __del__(self) -> None:  # pragma: no cover - best effort cleanup
    try:
      self.abort(check=False)
    # A raising destructor is worse than a swallowed one.
    except Exception:  # noqa: BLE001, S110
      pass


__all__ = [
  "FULL_GROUP",
  "ForwardMode",
  "NativeSchedulerResources",
  "PdrRole",
  "Plan",
  "PlanState",
  "RequestPhase",
  "SchedulerCore",
  "SchedulerError",
  "SchedulerUnavailable",
  "StatusCode",
  "StepResult",
  "is_available",
  "load_scheduler",
]
