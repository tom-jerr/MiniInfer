"""C++20 control-plane bridge (`csrc/scheduler` -> `miniinfer_scheduler`).

Loads the pybind11 C++20 scheduler extension (built against PyTorch's bundled
pybind11 headers with zero libtorch linkage), packs per-step metadata into a
single pinned H2D transfer (`upload_packed`), drives `ModelRunner` under an
optional `sync_debug_mode` gate, and returns sampled tokens to `LLMEngine`.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from miniinfer.scheduler.scheduler_batch import ForwardBatch, ForwardMode, Req
from miniinfer.utils import get_logger

logger = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODULE_NAME = "miniinfer_scheduler"


def _candidate_so_paths() -> list[Path]:
  paths: list[Path] = []
  override = os.environ.get("MINIINFER_SCHEDULER_SO")
  if override:
    paths.append(Path(override))
  for sub in ("cpp", "cpp_scheduler"):
    build_dir = _REPO_ROOT / "build" / sub
    if build_dir.is_dir():
      paths.extend(sorted(build_dir.glob(f"{_MODULE_NAME}*.so")))
  paths.extend(sorted(_REPO_ROOT.glob(f"{_MODULE_NAME}*.so")))
  return paths


def load_native():
  """Import the compiled C++20 `miniinfer_scheduler` pybind11 module."""
  if _MODULE_NAME in sys.modules:
    return sys.modules[_MODULE_NAME]
  for path in _candidate_so_paths():
    if not path.is_file():
      continue
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, path)
    if spec is None or spec.loader is None:
      continue
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod
  try:
    import miniinfer_scheduler  # type: ignore[import-not-found]

    return miniinfer_scheduler
  except ImportError as exc:
    raise ImportError(
      "C++20 control plane `miniinfer_scheduler` is not built.\n"
      "Build it with:\n"
      "  cmake -S csrc/scheduler -B build/cpp_scheduler -G Ninja "
      "-DPython3_EXECUTABLE=$(which python) && cmake --build build/cpp_scheduler"
    ) from exc


# Single-DMA packed H2D uploader
_ALIGN = 256


def upload_packed(arrays: Sequence[np.ndarray], device: torch.device | str) -> list[torch.Tensor]:
  """Pack multiple 1D contiguous NumPy arrays into one pinned uint8 buffer and
  transfer them to `device` in a single non-blocking H2D copy."""
  dev_obj = torch.device(device)
  if not arrays:
    return []
  offsets: list[int] = []
  total = 0
  for arr in arrays:
    arr_c = np.ascontiguousarray(arr)
    offsets.append(total)
    nbytes = arr_c.nbytes
    total += ((nbytes + _ALIGN - 1) // _ALIGN) * _ALIGN if nbytes > 0 else 0
  if total == 0:
    return [torch.empty(a.shape, dtype=torch.from_numpy(a).dtype, device=dev_obj) for a in arrays]
  host = torch.empty(total, dtype=torch.uint8, pin_memory=(dev_obj.type == "cuda"))
  host_np = host.numpy()
  for arr, off in zip(arrays, offsets):
    arr_c = np.ascontiguousarray(arr)
    if arr_c.nbytes > 0:
      host_np[off : off + arr_c.nbytes] = arr_c.view(np.uint8).reshape(-1)
  dev = host.to(dev_obj, non_blocking=True)
  out: list[torch.Tensor] = []
  for arr, off in zip(arrays, offsets):
    tdtype = torch.from_numpy(np.empty(0, dtype=arr.dtype)).dtype
    if arr.size == 0:
      out.append(torch.empty(arr.shape, dtype=tdtype, device=dev_obj))
    else:
      nbytes = arr.nbytes
      out.append(dev[off : off + nbytes].view(tdtype).view(arr.shape))
  return out


@contextlib.contextmanager
def _data_plane_sync_guard():
  """Optional TokenSpeed/DeepInfer data-plane guard: forbids implicit CUDA syncs."""
  mode = os.environ.get("MINIINFER_DATA_PLANE_SYNC_DEBUG", "").strip().lower()
  if mode not in ("warn", "error") or not torch.cuda.is_available():
    yield
    return
  prev = torch.cuda.get_sync_debug_mode()
  torch.cuda.set_sync_debug_mode(mode)
  try:
    yield
  finally:
    torch.cuda.set_sync_debug_mode(prev)


@dataclass
class StepResult:
  """Result of one C++ control-plane step."""

  tokens: dict[int, int] = field(default_factory=dict)
  finished: set[int] = field(default_factory=set)
  prefill_prefix_lens: dict[int, int] = field(default_factory=dict)
  prefill_extend_lens: dict[int, int] = field(default_factory=dict)
  prefill_cold_ids: set[int] = field(default_factory=set)
  num_prefill_tokens: int = 0
  num_decode_tokens: int = 0
  retracted_ids: list[int] = field(default_factory=list)


@dataclass
class _PendingDecode:
  """In-flight async decode step awaiting pinned D2H event completion (ZOS depth=1)."""

  req_ids: list[str]
  pinned_tokens: torch.Tensor
  batch_size: int
  done_event: torch.cuda.Event


@contextlib.contextmanager
def _nvtx_range(enabled: bool, name: str):
  if not enabled:
    yield
    return
  torch.cuda.nvtx.range_push(name)
  try:
    yield
  finally:
    torch.cuda.nvtx.range_pop()


class CppControlPlane:
  """Drives `ModelRunner` from the C++20 `miniinfer_scheduler.Scheduler`."""

  def __init__(
    self,
    model_runner: Any,
    *,
    max_running: int,
    token_budget: int,
    num_pages: int,
    page_size: int,
    enable_prefix_cache: bool = True,
    enable_mixed: bool = False,
    overlap_depth: int = 0,
    pd_pacing_min_decodes: int = 0,
    pd_pacing_chunk_cap: int = 256,
    vocab_mask_fn: Callable[[ForwardBatch], torch.Tensor | None] | None = None,
    cache_arena: Any = None,
  ):
    self.native = load_native()
    self.model_runner = model_runner
    self.device = torch.device(model_runner.device)
    self.page_size = int(page_size)
    self.enable_prefix_cache = bool(enable_prefix_cache)
    self.overlap_depth = int(overlap_depth) if self.device.type == "cuda" else 0
    self.vocab_mask_fn = vocab_mask_fn
    self.hybrid = bool(getattr(model_runner.model, "manages_own_state", False))
    self._nvtx = os.environ.get("MINIINFER_NVTX", "").strip() == "1" and self.device.type == "cuda"

    # Reserve page 0 as sentinel; usable pages are 1..num_pages-1.
    usable_pages = max(1, int(num_pages) - 1)
    cfg = self.native.SchedulerConfig()
    cfg.prefix_granularity = self.page_size
    cfg.max_scheduled_tokens = max(self.page_size, int(token_budget))
    cfg.max_batch_size = max(1, int(max_running))
    cfg.num_lcm_blocks = usable_pages
    cfg.decode_input_tokens = 1
    cfg.overlap_depth = self.overlap_depth
    cfg.retraction_safe_steps = max(self.page_size, 64)
    cfg.pd_pacing_min_decodes = int(pd_pacing_min_decodes)
    cfg.pd_pacing_chunk_cap = int(pd_pacing_chunk_cap)
    # Current FlashInfer/ModelRunner forward handles homogeneous EXTEND or DECODE batches.
    cfg.enable_mixed_prefill_decode = bool(enable_mixed)

    self.cache_arena = cache_arena
    self._state_group_idx: int | None = None
    self._state_granularity: int = self.page_size
    if cache_arena is not None:
      cfg.num_lcm_blocks = int(cache_arena.plan.num_lcm_blocks)
      cfg.cache_groups = cache_arena.plan.to_scheduler_group_configs(self.native)
      for g in cache_arena.plan.groups:
        if g.spec.family == "state":
          self._state_group_idx = g.group_index
          self._state_granularity = g.spec.block_granularity
          break
    else:
      g_full = self.native.CacheGroupConfig()
      g_full.kind = self.native.AttnKind.Full
      g_full.block_granularity = self.page_size
      g_full.slots_per_parent = 1
      cfg.cache_groups = [g_full]

    self.scheduler = self.native.Scheduler(cfg)
    self._reqs: dict[str, Req] = {}
    self._client_of: dict[str, int] = {}
    self._key_of: dict[int, str] = {}
    self._admitted: set[str] = set()
    self._finished_ids: set[str] = set()
    self._eos_token_id: int = int(getattr(model_runner.config, "eos", -1))

    # ZOS depth=1 state: device-resident future token table indexed by 1-based req_pool_index
    # plus a 2-slot pinned D2H ring so step N+1 can enqueue D2H before step N is read on CPU.
    # _future_token_buf：GPU 上的 token 表，以 req_pool_index 寻址。
    # _pending：上一次 decode 的请求 ID、pinned D2H buffer、batch size 和 event。
    self._pending: _PendingDecode | None = None
    self._slot_idx: int = 0
    if self.device.type == "cuda":
      self._future_token_buf: torch.Tensor | None = torch.zeros(
        cfg.max_batch_size + 1, dtype=torch.int64, device=self.device
      )
      self._pinned_slots: list[torch.Tensor] = [
        torch.empty(cfg.max_batch_size, dtype=torch.int64, pin_memory=True) for _ in range(2)
      ]
    else:
      self._future_token_buf = None
      self._pinned_slots = []

  def submit(
    self,
    req: Req,
    *,
    namespace_id: int = 0,
    sched_rank: int | None = None,
  ) -> str:
    key = str(req.req_id)
    spec = self.native.RequestSpec()
    spec.request_id = key
    spec.tokens = [int(t) for t in req.origin_input_ids]
    spec.max_new_tokens = int(req.max_tokens)
    # When prefix cache is disabled, give each request a unique namespace so it never hits.
    spec.namespace_id = int(namespace_id) if self.enable_prefix_cache else (req.req_id + 1)
    if sched_rank is not None:
      spec.sched_rank = int(sched_rank)
    self.scheduler.submit(spec)
    self._reqs[key] = req
    self._client_of[key] = req.req_id
    self._key_of[req.req_id] = key
    return key

  def set_namespace_meta(
    self,
    namespace_id: int,
    *,
    tier: int = 1,
    lossy_depth: int = 0,
    keep_value: float = 0.0,
    retain_until_ns: int = 0,
  ) -> None:
    meta = self.native.NamespaceMeta()
    meta.tier = int(tier)
    meta.lossy_depth = int(lossy_depth)
    meta.keep_value = float(keep_value)
    meta.retain_until_ns = int(retain_until_ns)
    self.scheduler.set_namespace_meta(int(namespace_id), meta)

  def cancel(self, client_id: int) -> None:
    if self._pending is not None:
      self._commit_pending()
    key = self._key_of.get(client_id)
    if key is None:
      return
    ev = self.native.AbortEvent()
    ev.request_id = key
    self.scheduler.advance([ev])
    self._admitted.discard(key)
    self._finished_ids.discard(key)

  def idle(self) -> bool:
    if self._pending is not None:
      return False
    t = self.scheduler.telemetry()
    return (t.waiting_requests + t.active_requests + t.retracted_requests) == 0

  def telemetry(self):
    return self.scheduler.telemetry()

  def _zero_fresh_blocks(self, plan: Any) -> None:
    """Zeroes freshly bound slots in a multi-group CacheArena before cross-group reuse."""
    arena = self.cache_arena
    if arena is None or len(arena.plan.groups) <= 1:
      return
    fresh_by_group = getattr(plan, "fresh_blocks_to_zero", None)
    if not fresh_by_group:
      return
    for g_idx, ids in enumerate(fresh_by_group):
      if ids:
        arena.zero_blocks(g_idx, ids)

  def _run_prefills(self, prefills, result: StepResult) -> list:
    ps = self.page_size
    in_ids: list[int] = []
    pos_list: list[int] = []
    out_locs: list[int] = []
    kv_chunks: list[np.ndarray] = []
    kv_total = 0
    kv_indptr = [0]
    kv_last_page: list[int] = []
    qo_indptr = [0]
    seq_lens: list[int] = []
    ext_lens: list[int] = []
    prefix_lens: list[int] = []
    last_tok_idx: list[int] = []
    seqs: list[Req] = []
    req_pool_ids: list[int] = []

    cursor = 0
    for pf in prefills:
      req = self._reqs[pf.request_id]
      client = self._client_of[pf.request_id]
      seqs.append(req)
      req_pool_ids.append(int(pf.req_pool_index))

      bt = pf.block_tables[0]
      start = int(pf.already_scheduled_len)
      ext = int(pf.extend_len)
      seq_len = start + ext
      num_pages = (seq_len + ps - 1) // ps

      in_ids.extend(pf.input_ids)
      pos_list.extend(range(start, seq_len))
      for pos in range(start, seq_len):
        page_id = int(bt[pos // ps])
        out_locs.append(page_id * ps + (pos % ps))

      kv_chunks.append(bt[:num_pages])
      kv_total += num_pages
      kv_indptr.append(kv_total)
      kv_last_page.append((seq_len - 1) % ps + 1)
      qo_indptr.append(cursor + ext)
      seq_lens.append(seq_len)
      ext_lens.append(ext)
      prefix_lens.append(start)
      last_tok_idx.append(cursor + ext - 1)
      cursor += ext

      if pf.request_id not in self._admitted:
        result.prefill_prefix_lens[client] = start
        result.prefill_cold_ids.add(client)
        self._admitted.add(pf.request_id)
      result.prefill_extend_lens[client] = ext
      result.num_prefill_tokens += ext

    kv_indices_arr = (
      kv_chunks[0]
      if len(kv_chunks) == 1
      else (np.concatenate(kv_chunks) if kv_chunks else np.empty(0, dtype=np.int32))
    )
    (
      t_input_ids,
      t_positions,
      t_out_loc,
      t_kv_indices,
      t_seq_lens,
      t_last_idx,
      t_req_pool,
    ) = upload_packed(
      [
        np.asarray(in_ids, dtype=np.int64),
        np.asarray(pos_list, dtype=np.int64),
        np.asarray(out_locs, dtype=np.int64),
        kv_indices_arr,
        np.asarray(seq_lens, dtype=np.int32),
        np.asarray(last_tok_idx, dtype=np.int64),
        np.asarray(req_pool_ids, dtype=np.int32),
      ],
      self.device,
    )

    all_greedy = all(float(r.temperature) <= 0.0 for r in seqs)
    fb = ForwardBatch(
      forward_mode=ForwardMode.EXTEND,
      batch_size=len(prefills),
      input_ids=t_input_ids,
      positions=t_positions,
      req_pool_indices=t_req_pool,
      out_cache_loc=t_out_loc,
      attn_backend=self.model_runner.attn_backend,
      all_seqs=seqs,
      sampling_all_greedy=all_greedy,
      sampling_all_non_greedy=not all_greedy,
      last_token_indices=t_last_idx,
      seq_lens=t_seq_lens,
      seq_lens_int32=t_seq_lens,
      seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
      max_seq_len=max(seq_lens),
      extend_prefix_lens_cpu=prefix_lens,
      extend_seq_lens_cpu=ext_lens,
    )
    fb.native_kv_indptr_cpu = torch.tensor(kv_indptr, dtype=torch.int32)
    fb.native_kv_indices = t_kv_indices
    fb.native_kv_last_page_len_cpu = torch.tensor(kv_last_page, dtype=torch.int32)
    fb.native_qo_indptr_cpu = torch.tensor(qo_indptr, dtype=torch.int32)

    if self._state_group_idx is not None:
      g_idx = self._state_group_idx
      bg = self._state_granularity
      state_plans = []
      conv_src_slots: list[int] = []
      conv_tok_in_req: list[int] = []
      conv_ckpt_dst: list[int] = []
      init_src_slots: list[int] = []
      req_offsets: list[int] = []
      tok_offset = 0
      max_waves = 0
      for pf in prefills:
        sbt = pf.block_tables[g_idx]
        prefix_len = int(pf.already_scheduled_len)
        extend_len = int(pf.extend_len)
        end_len = prefix_len + extend_len
        src_slot = int(sbt[(prefix_len - 1) // bg]) if prefix_len > 0 else 0
        checkpoints: list[tuple[int, int]] = []
        if self.enable_prefix_cache:
          next_boundary = ((prefix_len // bg) + 1) * bg
          while next_boundary < end_len:
            slot_idx = (next_boundary - 1) // bg
            checkpoints.append((next_boundary - prefix_len, int(sbt[slot_idx])))
            next_boundary += bg
        final_slot_idx = (end_len - 1) // bg
        checkpoints.append((extend_len, int(sbt[final_slot_idx])))
        state_plans.append((src_slot, checkpoints, extend_len))

        init_src_slots.append(src_slot)
        req_offsets.append(tok_offset)
        conv_src_slots.extend([src_slot] * extend_len)
        conv_tok_in_req.extend(range(extend_len))
        req_ckpt = [0] * extend_len
        for seg_end, dst_slot in checkpoints:
          if dst_slot > 0 and seg_end > 0:
            req_ckpt[seg_end - 1] = dst_slot
        conv_ckpt_dst.extend(req_ckpt)
        tok_offset += extend_len
        if len(checkpoints) > max_waves:
          max_waves = len(checkpoints)

      fb.state_prefill_plans = state_plans
      num_reqs = len(state_plans)
      waves = []
      for k in range(max_waves):
        active_reqs: list[int] = []
        gather_idx: list[int] = []
        cu_list = [0]
        valid_pos: list[int] = []
        valid_dst: list[int] = []
        for r_idx, (_, ckpts, _) in enumerate(state_plans):
          if k >= len(ckpts):
            continue
          seg_start = ckpts[k - 1][0] if k > 0 else 0
          seg_end, dst_slot = ckpts[k]
          base = req_offsets[r_idx]
          if max_waves > 1:
            gather_idx.extend(range(base + seg_start, base + seg_end))
          cu_list.append(cu_list[-1] + (seg_end - seg_start))
          if dst_slot > 0:
            valid_pos.append(len(active_reqs))
            valid_dst.append(dst_slot)
          active_reqs.append(r_idx)
        cu_cpu = torch.tensor(cu_list, dtype=torch.int64)
        all_active = len(active_reqs) == num_reqs
        waves.append(
          {
            "active_idx": None
            if all_active
            else torch.tensor(active_reqs, dtype=torch.int64, device=self.device),
            "gather_idx": None
            if max_waves == 1
            else torch.tensor(gather_idx, dtype=torch.int64, device=self.device),
            "cu_seqlens_cpu": cu_cpu,
            "cu_seqlens_gpu": cu_cpu.to(device=self.device, non_blocking=True),
            "valid_dst_pos": torch.tensor(valid_pos, dtype=torch.int64, device=self.device),
            "valid_dst_slots": torch.tensor(valid_dst, dtype=torch.int64, device=self.device),
          }
        )
      fb.state_prefill_varlen = {
        "conv_src_slots": torch.tensor(conv_src_slots, dtype=torch.int64, device=self.device),
        "conv_tok_in_req": torch.tensor(conv_tok_in_req, dtype=torch.int32, device=self.device),
        "conv_ckpt_dst": torch.tensor(conv_ckpt_dst, dtype=torch.int64, device=self.device),
        "init_src_slots": torch.tensor(init_src_slots, dtype=torch.int64, device=self.device),
        "waves": waves,
      }

    with _data_plane_sync_guard():
      out = self.model_runner.forward(fb)
      mask = self.vocab_mask_fn(fb) if self.vocab_mask_fn is not None else None
      sampled = self.model_runner.sample(out.logits, fb, vocab_mask=mask)

    sampled_cpu = sampled.tolist()
    events = []
    for pf, tok in zip(prefills, sampled_cpu):
      req = self._reqs[pf.request_id]
      client = self._client_of[pf.request_id]
      is_complete = (int(pf.already_scheduled_len) + int(pf.extend_len)) >= req.total_input_len
      ev = self.native.ForwardResultEvent()
      ev.request_id = pf.request_id
      if is_complete:
        if req.max_tokens > 0:
          tok_i = int(tok)
          req.append_output_token(tok_i)
          hit_eos = (not req.ignore_eos) and (tok_i == self._eos_token_id)
          done = hit_eos or (len(req.output_ids) >= req.max_tokens)
          ev.sampled_tokens = [tok_i]
          ev.finished = done
          result.tokens[client] = tok_i
          if done:
            result.finished.add(client)
        else:
          ev.sampled_tokens = []
          ev.finished = True
          result.finished.add(client)
      else:
        ev.sampled_tokens = []
        ev.finished = False
      events.append(ev)
    return events

  def _launch_decodes(self, decodes, *, use_zos: bool) -> torch.Tensor | _PendingDecode:
    ps = self.page_size
    in_ids: list[int] = []
    pos_list: list[int] = []
    out_locs: list[int] = []
    kv_chunks: list[np.ndarray] = []
    kv_total = 0
    kv_indptr = [0]
    kv_last_page: list[int] = []
    seq_lens: list[int] = []
    seqs: list[Req] = []
    req_pool_ids: list[int] = []
    inflight_flags: list[int] = []
    any_inflight = False

    for dc in decodes:
      req = self._reqs[dc.request_id]
      seqs.append(req)
      req_pool_ids.append(int(dc.req_pool_index))

      bt = dc.block_tables[0]
      # `dc.seq_len` is effective sequence length (including any in-flight speculative token).
      seq_len = int(dc.seq_len)
      pos = seq_len - 1
      num_pages = (seq_len + ps - 1) // ps

      in_ids.append(int(dc.last_token_id))
      pos_list.append(pos)
      out_locs.append(int(bt[pos // ps]) * ps + (pos % ps))
      kv_chunks.append(bt[:num_pages])
      kv_total += num_pages
      kv_indptr.append(kv_total)
      kv_last_page.append((seq_len - 1) % ps + 1)
      seq_lens.append(seq_len)
      if use_zos:
        flag = 1 if dc.input_from_inflight else 0
        inflight_flags.append(flag)
        if flag:
          any_inflight = True

    kv_indices_arr = (
      kv_chunks[0]
      if len(kv_chunks) == 1
      else (np.concatenate(kv_chunks) if kv_chunks else np.empty(0, dtype=np.int32))
    )
    upload_list = [
      np.asarray(in_ids, dtype=np.int64),
      np.asarray(pos_list, dtype=np.int64),
      np.asarray(out_locs, dtype=np.int64),
      kv_indices_arr,
      np.asarray(seq_lens, dtype=np.int32),
      np.asarray(req_pool_ids, dtype=np.int32),
    ]
    if use_zos and any_inflight:
      upload_list.append(np.asarray(inflight_flags, dtype=np.uint8))

    uploaded = upload_packed(upload_list, self.device)
    t_input_ids, t_positions, t_out_loc, t_kv_indices, t_seq_lens, t_req_pool = uploaded[:6]
    t_inflight = uploaded[6].bool() if (use_zos and any_inflight) else None

    all_greedy = all(float(r.temperature) <= 0.0 for r in seqs)
    with _data_plane_sync_guard():
      if t_inflight is not None:
        assert self._future_token_buf is not None
        # Get N sampled tokens for N+1 Schedule
        t_input_ids = torch.where(t_inflight, self._future_token_buf[t_req_pool], t_input_ids)

      fb = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=len(decodes),
        input_ids=t_input_ids,
        positions=t_positions,
        req_pool_indices=t_req_pool,
        out_cache_loc=t_out_loc,
        attn_backend=self.model_runner.attn_backend,
        all_seqs=seqs,
        sampling_all_greedy=all_greedy,
        sampling_all_non_greedy=not all_greedy,
        seq_lens=t_seq_lens,
        seq_lens_int32=t_seq_lens,
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        max_seq_len=max(seq_lens),
      )
      fb.native_kv_indptr_cpu = torch.tensor(kv_indptr, dtype=torch.int32)
      fb.native_kv_indices = t_kv_indices
      fb.native_kv_last_page_len_cpu = torch.tensor(kv_last_page, dtype=torch.int32)

      if self._state_group_idx is not None:
        g_idx = self._state_group_idx
        bg = self._state_granularity
        bs = len(decodes)
        src_arr = np.empty(bs, dtype=np.int64)
        dst_arr = np.empty(bs, dtype=np.int64)
        for i, dc in enumerate(decodes):
          sbt = dc.block_tables[g_idx]
          new_len = int(dc.seq_len)
          prev_len = new_len - 1
          src_arr[i] = int(sbt[(prev_len - 1) // bg]) if prev_len > 0 else 0
          dst_arr[i] = int(sbt[(new_len - 1) // bg])
        t_src, t_dst = upload_packed([src_arr, dst_arr], self.device)
        fb.state_src_slots = t_src
        fb.state_dst_slots = t_dst

      out = self.model_runner.forward(fb)
      mask = self.vocab_mask_fn(fb) if self.vocab_mask_fn is not None else None
      sampled = self.model_runner.sample(out.logits, fb, vocab_mask=mask)

      if not use_zos:
        return sampled

      assert self._future_token_buf is not None
      sampled_i64 = sampled if sampled.dtype == torch.int64 else sampled.to(torch.int64)
      self._future_token_buf[t_req_pool] = sampled_i64
      bs = len(decodes)
      pinned = self._pinned_slots[self._slot_idx]
      self._slot_idx ^= 1

      # double buffer async copy
      pinned[:bs].copy_(sampled_i64, non_blocking=True)
      ev = torch.cuda.Event()
      ev.record()
      return _PendingDecode(
        req_ids=[dc.request_id for dc in decodes],
        pinned_tokens=pinned,
        batch_size=bs,
        done_event=ev,
      )

  def _finalize_decode_tokens(
    self, req_ids: Sequence[str], sampled_cpu: Sequence[int], result: StepResult
  ) -> list:
    events = []
    for rid, tok in zip(req_ids, sampled_cpu):
      if rid in self._finished_ids:
        # Speculative extra decode token for a request that already finished on step N:
        # discard token on Python side, still notify C++ so it drops results_in_flight & pages.
        ev = self.native.ForwardResultEvent()
        ev.request_id = rid
        ev.sampled_tokens = []
        ev.finished = False
        events.append(ev)
        continue
      req = self._reqs[rid]
      client = self._client_of[rid]
      tok_i = int(tok)
      req.append_output_token(tok_i)
      hit_eos = (not req.ignore_eos) and (tok_i == self._eos_token_id)
      done = hit_eos or (len(req.output_ids) >= req.max_tokens)

      ev = self.native.ForwardResultEvent()
      ev.request_id = rid
      ev.sampled_tokens = [tok_i]
      ev.finished = done
      events.append(ev)

      result.tokens[client] = tok_i
      result.num_decode_tokens += 1
      if done:
        self._finished_ids.add(rid)
        result.finished.add(client)
    return events

  def _commit_pending(self, result: StepResult | None = None) -> StepResult:
    pending = self._pending
    self._pending = None
    out = result if result is not None else StepResult()
    if pending is None:
      return out
    with _nvtx_range(self._nvtx, "zos::commit_prev"):
      pending.done_event.synchronize()
      sampled_cpu = pending.pinned_tokens[: pending.batch_size].tolist()
      events = self._finalize_decode_tokens(pending.req_ids, sampled_cpu, out)
      if events:
        self.scheduler.advance(events)
    return out

  def _run_decodes(self, decodes, result: StepResult) -> list:
    with _nvtx_range(self._nvtx, "sync::decode_launch"):
      sampled = self._launch_decodes(decodes, use_zos=False)
      assert isinstance(sampled, torch.Tensor)
    with _nvtx_range(self._nvtx, "sync::d2h_tolist"):
      sampled_cpu = sampled.tolist()
    return self._finalize_decode_tokens([dc.request_id for dc in decodes], sampled_cpu, result)

  def advance(self, overlap: bool = False) -> StepResult | None:
    """Run one C++ schedule -> GPU execute -> centralized Advance() round.

    When `overlap=True` and `overlap_depth > 0` on CUDA, runs the single-thread ZOS
    pipeline: launches decode step N+1 (forwarding step N's GPU token via
    `_future_token_buf`) before synchronizing and committing step N's pinned D2H.
    """
    use_zos = bool(overlap) and self.overlap_depth > 0 and self.device.type == "cuda"

    if not use_zos:
      if self._pending is not None:
        return self._commit_pending()
      with _nvtx_range(self._nvtx, "sync::plan"):
        plan = self.scheduler.next_execution_plan(time.monotonic_ns())
      if plan.empty() and not plan.retracted_ids:
        return None
      result = StepResult(
        retracted_ids=[self._client_of[rid] for rid in plan.retracted_ids if rid in self._client_of]
      )
      for rid in plan.retracted_ids:
        self._admitted.discard(rid)
      self._zero_fresh_blocks(plan)
      events = []
      if plan.prefills:
        with _nvtx_range(self._nvtx, "sync::prefill"):
          events.extend(self._run_prefills(plan.prefills, result))
      if plan.decodes:
        events.extend(self._run_decodes(plan.decodes, result))
      if events:
        self.scheduler.advance(events)
      return result

    # --- ZOS depth=1 single-thread overlap path ---
    with _nvtx_range(self._nvtx, "zos::plan"):
      plan = self.scheduler.next_execution_plan(time.monotonic_ns())

    if plan.empty() and not plan.retracted_ids:
      if self._pending is not None:
        return self._commit_pending()
      return None

    result = StepResult(
      retracted_ids=[self._client_of[rid] for rid in plan.retracted_ids if rid in self._client_of]
    )
    for rid in plan.retracted_ids:
      self._admitted.discard(rid)
    self._zero_fresh_blocks(plan)

    if plan.prefills:
      # Drain any pending decode cleanly before synchronous prefill batch.
      if self._pending is not None:
        self._commit_pending(result)
      with _nvtx_range(self._nvtx, "zos::prefill"):
        events = self._run_prefills(plan.prefills, result)
      if events:
        self.scheduler.advance(events)
      return result

    if plan.decodes:
      prev_pending = self._pending
      with _nvtx_range(self._nvtx, "zos::pack_and_launch"):
        new_pending = self._launch_decodes(plan.decodes, use_zos=True)
        assert isinstance(new_pending, _PendingDecode)
      self._pending = prev_pending
      if prev_pending is not None:
        self._commit_pending(result)
      self._pending = new_pending
      return result

    return result

  def close(self) -> None:
    if self._pending is not None:
      self._commit_pending()
    self._reqs.clear()
    self._client_of.clear()
    self._key_of.clear()
    self._admitted.clear()
    self._finished_ids.clear()
