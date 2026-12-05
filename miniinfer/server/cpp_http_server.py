"""OpenAI-compatible HTTP/SSE server backed by the C++20 `miniinfer_server`."""

from __future__ import annotations

import collections
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

from miniinfer.engine.cpp_detokenizer import CppStreamDetokenizer
from miniinfer.utils.sampling_params import SamplingParams

_NATIVE_MOD: Any | None = None

# Approximate BF16 dense Tensor Core peak TFLOPS (FP32 accumulate) for common NVIDIA GPUs (for MFU).
_GPU_PEAK_BF16_TFLOPS: tuple[tuple[str, float], ...] = (
  # Data center GPUs (full-rate FP32 accumulate)
  ("H200", 989.0),
  ("H100", 989.0),
  ("A100", 312.0),
  ("L40S", 362.0),
  ("L40", 181.0),
  ("L4", 121.0),
  ("A10", 125.0),
  # ("T4", 65.0),  # Turing architecture does NOT support native BF16 Tensor Cores
  # Consumer GeForce GPUs (half-rate FP32 accumulate for BF16)
  ("5090", 209.5),
  ("5080", 112.6),
  ("4090", 165.2),
  ("4080 SUPER", 104.5),
  ("4080", 97.5),
  ("4070 TI SUPER", 88.2),
  ("4070 TI", 80.2),
  ("4070 SUPER", 71.0),
  ("4070 LAPTOP", 33.0),
  ("4070", 58.3),
  ("4060 TI", 44.1),
  ("4060 LAPTOP", 24.0),
  ("4060", 30.2),
  ("3090", 71.0),
  ("3080", 59.5),
  ("3070", 40.7),
  ("3060", 25.5),
)


def _detect_gpu_info() -> tuple[str, float | None]:
  try:
    import torch

    if not torch.cuda.is_available():
      return ("CPU", None)
    name = torch.cuda.get_device_name(0)
    upper = name.upper()
    for key, tflops in _GPU_PEAK_BF16_TFLOPS:
      if key in upper:
        return (name, tflops)
    return (name, None)
  except Exception:  # noqa: BLE001
    return ("Unknown", None)


def _count_model_params(engine: Any) -> int:
  try:
    mr = getattr(engine, "model_runner", None)
    model = getattr(mr, "model", None)
    if model is not None and hasattr(model, "parameters"):
      return sum(int(p.numel()) for p in model.parameters())
  except Exception:  # noqa: BLE001
    pass
  return 0


def _candidate_so_paths() -> list[Path]:
  paths: list[Path] = []
  override = os.environ.get("MINIINFER_SERVER_SO")
  if override:
    paths.append(Path(override))
  repo_root = Path(__file__).resolve().parents[2]
  for sub in ("build/cpp", "build/cpp_scheduler"):
    d = repo_root / sub
    if d.is_dir():
      paths.extend(sorted(d.glob("miniinfer_server*.so")))
  return paths


def load_native_server() -> Any:
  global _NATIVE_MOD
  if _NATIVE_MOD is not None:
    return _NATIVE_MOD
  for p in _candidate_so_paths():
    if p.is_file():
      spec = importlib.util.spec_from_file_location("miniinfer_server", str(p))
      if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NATIVE_MOD = mod
        return mod
  raise ImportError(
    "miniinfer_server C++ extension not found. Build with: bash scripts/ci_local.sh --fast"
  )


class OpenAIServer:
  """Bridges the C++20 POSIX HTTP/SSE server, `LLMEngine`, and `CppStreamDetokenizer`."""

  def __init__(
    self,
    engine: Any,
    *,
    model_name: str = "miniinfer",
    detokenizer: CppStreamDetokenizer | None = None,
  ) -> None:
    self._native = load_native_server()
    self.engine = engine
    self.model_name = model_name
    self.detok = detokenizer or CppStreamDetokenizer.from_hf_tokenizer(engine.tokenizer)
    self.server = self._native.HttpServer(model_name)
    # Maps engine_req_id -> (http_req_id, is_chat, is_stream, accumulated_chunks)
    self._active: dict[int, tuple[int, bool, bool, list[str]]] = {}
    self._http_to_engine: dict[int, int] = {}
    # Telemetry state for /v1/metrics
    self._gpu_name, self._gpu_peak_tflops = _detect_gpu_info()
    self._model_params = _count_model_params(engine)
    self._tok_window: collections.deque[tuple[float, int, int]] = collections.deque()
    self._total_decode_tokens = 0
    self._total_prefill_tokens = 0
    self._last_metrics_ts = 0.0
    self._publish_metrics(force=True)

  def _publish_metrics(self, *, force: bool = False) -> None:
    if not hasattr(self.server, "set_metrics_json"):
      return
    now = time.monotonic()
    if not force and (now - self._last_metrics_ts) < 0.25:
      return
    self._last_metrics_ts = now

    cutoff = now - 3.0
    while self._tok_window and self._tok_window[0][0] < cutoff:
      self._tok_window.popleft()

    dec_sum = sum(d for _, d, _ in self._tok_window)
    pre_sum = sum(p for _, _, p in self._tok_window)
    span = max(now - self._tok_window[0][0], 0.25) if self._tok_window else 1.0
    decode_tps = dec_sum / span if self._tok_window else 0.0
    prefill_tps = pre_sum / span if self._tok_window else 0.0
    throughput_tps = decode_tps + prefill_tps

    mfu_pct: float | None = None
    if self._model_params > 0 and self._gpu_peak_tflops:
      achieved_flops = 2.0 * self._model_params * throughput_tps
      mfu_pct = (achieved_flops / (self._gpu_peak_tflops * 1e12)) * 100.0

    vram_used = vram_total = vram_alloc = vram_reserved = 0
    try:
      import torch

      if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        vram_total = int(total_b)
        vram_used = int(total_b - free_b)
        vram_alloc = int(torch.cuda.memory_allocated())
        vram_reserved = int(torch.cuda.memory_reserved())
    except Exception:  # noqa: BLE001
      pass

    kv_arena_bytes = 0
    arena = getattr(self.engine, "cache_arena", None)
    if arena is not None:
      plan = getattr(arena, "plan", None)
      kv_arena_bytes = int(getattr(plan, "total_bytes", 0) or 0)

    snap = {
      "model": self.model_name,
      "gpu_name": self._gpu_name,
      "gpu_peak_tflops": self._gpu_peak_tflops,
      "model_params": self._model_params,
      "active_requests": len(self._active),
      "throughput_tok_s": round(throughput_tps, 2),
      "decode_tok_s": round(decode_tps, 2),
      "prefill_tok_s": round(prefill_tps, 2),
      "mfu_pct": round(mfu_pct, 3) if mfu_pct is not None else None,
      "vram_used_bytes": vram_used,
      "vram_allocated_bytes": vram_alloc,
      "vram_reserved_bytes": vram_reserved,
      "vram_total_bytes": vram_total,
      "kv_arena_bytes": kv_arena_bytes,
      "total_decode_tokens": self._total_decode_tokens,
      "total_prefill_tokens": self._total_prefill_tokens,
      "timestamp_ms": int(time.time() * 1000),
    }
    self.server.set_metrics_json(json.dumps(snap, ensure_ascii=False))

  def set_index_html(self, html: str) -> None:
    self.server.set_index_html(html)

  def start(self, host: str = "127.0.0.1", port: int = 8000, num_workers: int = 4) -> int:
    return int(self.server.start(host, int(port), int(num_workers)))

  def stop(self) -> None:
    self.server.stop()

  def _admit_http_requests(self, reqs: list[Any]) -> None:
    for r in reqs:
      try:
        payload = json.loads(r.body) if r.body else {}
      except json.JSONDecodeError:
        self.server.finish_request(r.req_id, '{"error":"invalid json"}', 400)
        continue

      is_chat = r.path == "/v1/chat/completions"
      if is_chat:
        messages = payload.get("messages", [])
        tok = getattr(self.engine, "tokenizer", None)
        if (
          tok is not None
          and hasattr(tok, "apply_chat_template")
          and getattr(tok, "chat_template", None)
        ):
          try:
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
          except Exception:  # noqa: BLE001
            prompt = "\n".join(str(m.get("content", "")) for m in messages)
        else:
          prompt = "\n".join(str(m.get("content", "")) for m in messages)
      else:
        prompt = str(payload.get("prompt", ""))

      sp = SamplingParams(
        temperature=float(payload.get("temperature", 0.0)),
        max_tokens=int(payload.get("max_tokens", 64)),
        ignore_eos=bool(payload.get("ignore_eos", False)),
      )
      stop_val = payload.get("stop")
      stop_strings = [stop_val] if isinstance(stop_val, str) else list(stop_val or [])
      ns_id = int(payload.get("namespace_id", 0))

      engine_rid = self.engine.add_request(prompt, sp, namespace_id=ns_id)
      stop_ids: list[int] = []
      if not sp.ignore_eos:
        for cand in (
          getattr(self.engine.tokenizer, "eos_token_id", None),
          getattr(
            getattr(getattr(self.engine, "config", None), "text_hf_config", None),
            "eos_token_id",
            None,
          ),
        ):
          if isinstance(cand, int) and cand >= 0 and cand not in stop_ids:
            stop_ids.append(cand)
          elif isinstance(cand, (list, tuple)):
            for cid in cand:
              if isinstance(cid, int) and cid >= 0 and cid not in stop_ids:
                stop_ids.append(cid)
      self.detok.add_request(engine_rid, stop_token_ids=stop_ids, stop_strings=stop_strings)
      self._active[engine_rid] = (int(r.req_id), is_chat, bool(r.stream), [])
      self._http_to_engine[int(r.req_id)] = engine_rid

  def serve_once(self, wait_ms: int = 20) -> int:
    """Poll HTTP requests/cancellations and advance the engine by one step if active."""
    reqs = self.server.poll_requests() if self._active else self.server.wait_requests(wait_ms)
    if reqs:
      self._admit_http_requests(reqs)

    for http_rid in self.server.poll_cancelled():
      eng_rid = self._http_to_engine.pop(int(http_rid), None)
      if eng_rid is not None:
        self.engine.cancel_request(eng_rid)
        self.detok.remove_request(eng_rid)
        self._active.pop(eng_rid, None)

    if not self._active:
      self._publish_metrics()
      return 0

    step_fn = getattr(self.engine, "step_overlap", None) or self.engine.step
    step_out = step_fn()
    outputs = getattr(step_out, "outputs", None)
    if outputs is not None:
      tokens: dict[int, int] = {
        int(o.request_id): int(o.token_id) for o in outputs if o.token_id is not None
      }
      engine_finished = {int(o.request_id) for o in outputs if o.finished}
    else:
      engine_finished = set(getattr(step_out, "finished_request_ids", ()))
      tokens = getattr(step_out, "tokens", {})
    finished_set = set(engine_finished)

    prefill_ext = getattr(step_out, "prefill_extend_lens", None)
    prefill_toks = sum(int(v) for v in prefill_ext.values()) if isinstance(prefill_ext, dict) else 0
    decode_toks = len(tokens)
    if decode_toks or prefill_toks:
      self._tok_window.append((time.monotonic(), decode_toks, prefill_toks))
      self._total_decode_tokens += decode_toks
      self._total_prefill_tokens += prefill_toks
    self._publish_metrics()

    if tokens:
      rids = list(tokens.keys())
      tids = [tokens[r] for r in rids]
      for det in self.detok.step_batch(rids, tids):
        info = self._active.get(det.req_id)
        if info is None:
          continue
        http_rid, is_chat, is_stream, acc = info
        if det.delta:
          if is_stream:
            chunk = (
              self._native.format_chat_chunk(http_rid, self.model_name, det.delta)
              if is_chat
              else self._native.format_completion_chunk(http_rid, self.model_name, det.delta)
            )
            self.server.push_chunk(http_rid, chunk)
          else:
            acc.append(det.delta)
        if det.stopped:
          finished_set.add(det.req_id)
          if det.req_id not in engine_finished:
            self.engine.cancel_request(det.req_id)

    for eng_rid in finished_set:
      info = self._active.pop(eng_rid, None)
      if info is None:
        continue
      http_rid, is_chat, is_stream, acc = info
      self._http_to_engine.pop(http_rid, None)
      tail = self.detok.finish(eng_rid)
      if tail.delta:
        if is_stream:
          chunk = (
            self._native.format_chat_chunk(http_rid, self.model_name, tail.delta)
            if is_chat
            else self._native.format_completion_chunk(http_rid, self.model_name, tail.delta)
          )
          self.server.push_chunk(http_rid, chunk)
        else:
          acc.append(tail.delta)

      if is_stream:
        end_chunk = (
          self._native.format_chat_chunk(http_rid, self.model_name, "", "stop")
          if is_chat
          else self._native.format_completion_chunk(http_rid, self.model_name, "", "stop")
        )
        self.server.push_chunk(http_rid, end_chunk)
        self.server.finish_request(http_rid)
      else:
        full_text = "".join(acc)
        if is_chat:
          resp = {
            "id": f"chatcmpl-{http_rid}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [
              {
                "index": 0,
                "message": {"role": "assistant", "content": full_text},
                "finish_reason": "stop",
              }
            ],
          }
        else:
          resp = {
            "id": f"cmpl-{http_rid}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": self.model_name,
            "choices": [{"index": 0, "text": full_text, "finish_reason": "stop"}],
          }
        self.server.finish_request(http_rid, json.dumps(resp, ensure_ascii=False))
    return len(tokens)
