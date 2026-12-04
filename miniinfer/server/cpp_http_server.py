"""OpenAI-compatible HTTP/SSE server backed by the C++20 `miniinfer_server`."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

from miniinfer.engine.cpp_detokenizer import CppStreamDetokenizer
from miniinfer.utils.sampling_params import SamplingParams

_NATIVE_MOD: Any | None = None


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
      eos_id = getattr(self.engine.tokenizer, "eos_token_id", None)
      stop_ids = [eos_id] if (eos_id is not None and not sp.ignore_eos) else []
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
