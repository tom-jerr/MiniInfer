"""H2D / D2H 传输层：对齐 SGLang 的 `L2Transfer` + `cache_controller` 设计。

SGLang 的做法（本地镜像：`python/sglang/srt/mem_cache/l2_transfer.py:36-198`、
`managers/cache_controller.py:53-97,952-989`、`pool_host/mha.py:298,465`）：

* 传输**不跑在前向流上**：`device_to_host_stream` 与 `host_to_device_stream` 各一条；
* 每次提交在前后记 `ack_start` / `ack_finish` 两个事件，打成 `HiCacheAck{start,finish,ids}` 进
  ack 队列，由控制器在 `loading_check` / `writing_check` 里 `finish_event.synchronize()`
  （或逐层 `wait_event`）消费；
* **H2D 提交前必须等前向流的栅栏**（`host_to_device_stream.wait_stream(load_fence_stream)`）：
  overlap 调度下"被回收的页"可能还在被前向写；
* 粒度：**H2D 逐层**（`load_to_device_per_layer`，配 `LayerLoadingEvent` 逐层放行），
  **D2H 整层一次**（`backup_from_device_all_layer`）；
* `record_stream(indices)` 保证分配器不会在传输期间回收设备字节。

这里实现同一套骨架，但只用 torch 的 stream/event 原语：

* `submit_d2h(copies)` / `submit_h2d(copies, fence=...)` 返回 `TransferTicket`；
* `wait(ticket)` 阻塞等这一次；`poll()` 非阻塞回收已完成的 ticket；
* `fence()` 把**当前流**记成一个事件，交给下一次 H2D 当栅栏等待（就是上面那条规则）；
* 没有 CUDA 时退化成同步拷贝（单测在 CPU 上也能跑）。

安全性要点：record_stream 只保护 PyTorch allocation，不保护统一池内部子区间。
Rust 路径必须安装 lease_authority，源/目标与 pinned host slot 由 Rust byte-range
lease 统一保护；事件完成后 Python 仅 ACK。未安装时仍是旧参考路径的生命周期协议。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def async_transfers_enabled() -> bool:
  """异步传输开关（默认关：先保证与同步路径逐字节等价，再打开）。"""
  return os.environ.get("MINIINFER_TIER_ASYNC", "0").strip().lower() in ("1", "true", "on", "yes")


@dataclass
class TransferTicket:
  """一次提交的凭据：事件 + 字节数 + 数据（用于诊断）。"""

  kind: str
  nbytes: int = 0
  slices: int = 0
  tag: str = ""
  start_event: object | None = None
  finish_event: object | None = None
  done: bool = False
  failed: bool = False
  _drain_stream: object | None = None
  _copies: list = field(default_factory=list)
  lease_id: int | None = None
  lease_regions: list = field(default_factory=list)


class TransferEngine:
  """两条专用流 + ack 事件的 H2D/D2H 引擎（SGLang `L2Transfer` 的最小对齐实现）。"""

  def __init__(
    self,
    device: str = "cuda",
    *,
    enabled: bool | None = None,
    producer_stream=None,
    lease_authority=None,
    lazy_streams: bool = False,
  ) -> None:
    import torch

    self._torch = torch
    if enabled is None:
      enabled = async_transfers_enabled()
    self.enabled = bool(enabled) and torch.cuda.is_available()
    self.device = device
    #: 生产端（前向）流：overlap 下前向跑在专属流上，默认流的事件覆盖不到它。
    #: SGLang 的栅栏就是这个流（`cache_controller.py:963-969` 的 `load_fence_stream`）。
    self.producer_stream = producer_stream
    self.lease_authority = lease_authority
    if self.enabled and not lazy_streams:
      # 传输不占前向流：两条专用流（SGLang l2_transfer.py:56-57）。
      self.d2h_stream = torch.cuda.Stream(device=device)
      self.h2d_stream = torch.cuda.Stream(device=device)
    else:
      self.d2h_stream = None
      self.h2d_stream = None
    self.stats = {
      "d2h_submitted": 0,
      "h2d_submitted": 0,
      "d2h_bytes": 0,
      "h2d_bytes": 0,
      "waits": 0,
      "polls": 0,
      "fences": 0,
    }
    self._pending: list[TransferTicket] = []

  def _ensure_streams(self):
    if self.enabled and self.d2h_stream is None:
      self.d2h_stream = self._torch.cuda.Stream(device=self.device)
      self.h2d_stream = self._torch.cuda.Stream(device=self.device)

  # ---------------------------------------------------------------- helpers
  def fence(self):
    """把**生产端流**记成一个事件：D2H/H2D 之前必须等它。

    默认为当前流（同步执行路径下前向就在默认流上）；overlap 下前向在
    `overlap_executor.forward_stream` 上，必须显式设置 `producer_stream`，否则栅栏
    覆盖不到"刚被前向写过的页"——这正是 SGLang 传 `load_fence_stream` 的原因。
    """
    if not self.enabled:
      return None
    event = self._torch.cuda.Event()
    if self.producer_stream is None:
      event.record()
    else:
      event.record(self.producer_stream)
    self.stats["fences"] += 1
    return event

  def _record_stream(self, tensor, stream) -> None:
    """让分配器知道这块设备字节还在被传输流使用（SGLang 的 ``record_stream(indices)``）。"""
    if self.enabled and tensor.is_cuda:
      tensor.record_stream(stream)

  def run_leased(self, kind, copies, operation):
    """Protect a blocking restore/dequant operation, including its GPU writes.

    The ranges describe access, not matching copy shapes. A callback can read
    one compressed host envelope and write several device state tensors.
    Exceptions retain the lease: partial enqueue is not a completed operation.
    """
    self._check_errors()
    if self.lease_authority is None:
      return operation()
    ticket = TransferTicket(kind=kind, _copies=list(copies))
    # A blocking leased operation may write device bytes; an external CUDA
    # allocation must prove its producer, a registered domain is not readiness.
    self.lease_authority.validate_producers(ticket._copies, None)
    ticket.lease_id, ticket.lease_regions = self.lease_authority.acquire(kind, ticket._copies)
    cuda_tensor = next((t for pair in ticket._copies for t in pair if t.is_cuda), None)
    if cuda_tensor is not None:
      ticket._drain_stream = self._torch.cuda.current_stream(cuda_tensor.device)
    self._pending.append(ticket)
    try:
      result = operation()
      if ticket._drain_stream is not None:
        event = self._torch.cuda.Event()
        event.record(ticket._drain_stream)
        ticket.finish_event = event
      self._drain(ticket)
    except Exception:
      ticket.failed = True
      raise
    self._pending = [item for item in self._pending if item is not ticket]
    return result

  def submit_d2h(self, copies, *, fence=None, tag: str = "") -> TransferTicket:
    """Submit device-to-host copies after the producer fence."""
    return self._submit("d2h", copies, fence, tag)

  def submit_h2d(self, copies, *, fence=None, tag: str = "") -> TransferTicket:
    """Submit host-to-device copies after the producer fence."""
    return self._submit("h2d", copies, fence, tag)

  def _submit(self, kind, copies, fence, tag):
    self._check_errors()
    copies = list(copies)
    if self.lease_authority is not None:
      # Bind the producer claim before any lease/stream state exists: an
      # unrecorded external producer must fail here, not after bytes moved.
      self.lease_authority.validate_producers(copies, fence)
    ticket = TransferTicket(
      kind=kind,
      tag=tag,
      slices=len(copies),
      _copies=copies,
      nbytes=sum(int(src.numel()) * int(src.element_size()) for src, _ in copies),
    )
    # Stream/event construction happens before lease acquisition. Once a lease
    # exists, register its ticket before any operation can partially enqueue.
    if self.enabled:
      # Standalone copies have no resource producer ledger. Capture their
      # producer before entering the copy stream, including H2D destination
      # initialization writes. Leased execution uses native resource conflict
      # checks and explicit producer events; a global fence there would stall
      # unrelated foreground work.
      if self.lease_authority is None and fence is None:
        fence = self.fence()
      self._ensure_streams()
      stream = self.d2h_stream if kind == "d2h" else self.h2d_stream
      ticket._drain_stream = stream
      ticket.start_event = self._torch.cuda.Event()
      finish = self._torch.cuda.Event()
    else:
      cuda_tensor = next((t for pair in copies for t in pair if t.is_cuda), None)
      if cuda_tensor is not None:
        ticket._drain_stream = self._torch.cuda.current_stream(cuda_tensor.device)
    if self.lease_authority is not None:
      ticket.lease_id, ticket.lease_regions = self.lease_authority.acquire(kind, copies)
    self._pending.append(ticket)
    try:
      if self.enabled:
        with self._torch.cuda.stream(stream):
          if fence is not None:
            stream.wait_event(fence)
          ticket.start_event.record()
          for src, dst in copies:
            dst.copy_(src, non_blocking=True)
          for src, dst in copies:
            self._record_stream(src if kind == "d2h" else dst, stream)
          finish.record()
          # An unrecorded event is never a completion proof.
          ticket.finish_event = finish
      else:
        for src, dst in copies:
          dst.copy_(src)
        self._drain(ticket)
    except Exception:
      ticket.failed = True
      raise
    self.stats[kind + "_submitted"] += 1
    self.stats[kind + "_bytes"] += ticket.nbytes
    if not self.enabled:
      self._pending = [item for item in self._pending if item is not ticket]
    return ticket

  # ---------------------------------------------------------------- consume
  def _check_errors(self):
    if any(ticket.failed for ticket in self._pending):
      raise RuntimeError("transfer submission failed; drain before using its storage")

  def _ack_lease(self, ticket):
    if self.lease_authority is not None:
      self.lease_authority.complete(ticket)

  def _drain(self, ticket):
    if not ticket.done:
      if ticket.finish_event is not None:
        ticket.finish_event.synchronize()
      elif ticket._drain_stream is not None:
        ticket._drain_stream.synchronize()
      ticket.done = True
      self.stats["waits"] += 1
    # An ACK failure is retryable even when the device already completed.
    self._ack_lease(ticket)

  def wait(self, ticket: TransferTicket) -> None:
    """Wait for actual completion; failed submissions remain unusable."""
    self._drain(ticket)
    if ticket.failed:
      raise RuntimeError("transfer submission failed; drained bytes are not Ready")

  def poll(self, limit: int | None = None) -> list[TransferTicket]:
    """非阻塞回收已完成的 ticket（SGLang 的 ack 队列排水）。"""
    self._check_errors()
    self.stats["polls"] += 1
    finished: list[TransferTicket] = []
    remaining: list[TransferTicket] = []
    for ticket in self._pending:
      done = ticket.done or (ticket.finish_event is not None and bool(ticket.finish_event.query()))
      if done and (limit is None or len(finished) < limit):
        ticket.done = True
        self._ack_lease(ticket)
        finished.append(ticket)
      else:
        remaining.append(ticket)
    self._pending = remaining
    return finished

  def pending(self) -> int:
    return len(self._pending)

  def sync(self) -> None:
    """等所有在飞的传输（收尾/切换路径时用；不要放进每步热路径）。"""
    for ticket in list(self._pending):
      self._drain(ticket)
    self._pending = []


__all__ = ["TransferEngine", "TransferTicket", "async_transfers_enabled"]
