"""vLLM-Rust-style layered C++20 Frontend bridge for MiniInfer (`miniinfer_frontend`).

Layers (matching `vllm/rust/`):
  - `FrontendServer` (C++20): HTTP/SSE + ChatTemplateRenderer + AssistantEventParser
    (`<think>` reasoning + `<tool_call>` parsing) + StreamDetokenizer — all off the Python GIL.
  - `InProcessEngineBridge` / `UnixIpcEngineServer` + `UnixIpcEngineClient`: token-in/token-out
    transport boundary between the C++ frontend and headless Python `LLMEngine`.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

from miniinfer.engine.cpp_detokenizer import extract_vocab_pieces
from miniinfer.utils.sampling_params import SamplingParams

_NATIVE_MOD: Any | None = None


def _candidate_so_paths() -> list[Path]:
  paths: list[Path] = []
  override = os.environ.get("MINIINFER_FRONTEND_SO")
  if override:
    paths.append(Path(override))
  repo_root = Path(__file__).resolve().parents[2]
  for sub in ("build/cpp", "build/cpp_scheduler"):
    d = repo_root / sub
    if d.is_dir():
      paths.extend(sorted(d.glob("miniinfer_frontend*.so")))
  return paths


def load_native_frontend() -> Any:
  global _NATIVE_MOD
  if _NATIVE_MOD is not None:
    return _NATIVE_MOD
  for p in _candidate_so_paths():
    if p.is_file():
      spec = importlib.util.spec_from_file_location("miniinfer_frontend", str(p))
      if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NATIVE_MOD = mod
        return mod
  raise ImportError(
    "miniinfer_frontend C++ extension not found. Build with: bash scripts/ci_local.sh --fast"
  )


class HeadlessEngineDriver:
  """Drives an `LLMEngine` (or stub) behind either `InProcessEngineBridge` or `UnixIpcEngineServer`."""

  def __init__(self, engine: Any, transport: Any) -> None:
    self._native = load_native_frontend()
    self.engine = engine
    self.transport = transport
    self._fe_to_eng: dict[int, int] = {}
    self._eng_to_fe: dict[int, int] = {}

  def step_once(self, wait_ms: int = 10) -> int:
    reqs = self.transport.drain_requests(0 if self._eng_to_fe else wait_ms)
    for r in reqs:
      sp = SamplingParams(
        temperature=float(r.temperature),
        max_tokens=int(r.max_tokens),
        ignore_eos=bool(r.ignore_eos),
      )
      prompt_input: Any = list(r.prompt_token_ids) if r.prompt_token_ids else str(r.rendered_prompt)
      eng_rid = self.engine.add_request(prompt_input, sp, namespace_id=int(r.namespace_id))
      self._fe_to_eng[int(r.req_id)] = eng_rid
      self._eng_to_fe[eng_rid] = int(r.req_id)

    for fe_rid in self.transport.drain_aborts():
      eng_rid = self._fe_to_eng.pop(int(fe_rid), None)
      if eng_rid is not None:
        self._eng_to_fe.pop(eng_rid, None)
        self.engine.cancel_request(eng_rid)

    if not self._eng_to_fe:
      return 0

    step_out = self.engine.step()
    tokens: dict[int, int] = getattr(step_out, "tokens", {})
    finished = set(getattr(step_out, "finished_request_ids", ()))

    for eng_rid, tid in tokens.items():
      fe_rid = self._eng_to_fe.get(eng_rid)
      if fe_rid is None:
        continue
      is_done = eng_rid in finished
      self.transport.push_output(
        self._native.TokenOutput(fe_rid, int(tid), is_done, "stop" if is_done else "")
      )
      if is_done:
        self._eng_to_fe.pop(eng_rid, None)
        self._fe_to_eng.pop(fe_rid, None)

    for eng_rid in finished:
      fe_rid = self._eng_to_fe.pop(eng_rid, None)
      if fe_rid is not None:
        self._fe_to_eng.pop(fe_rid, None)
        self.transport.push_output(self._native.TokenOutput(fe_rid, -1, True, "stop"))

    return len(tokens)


class CppFrontendServer:
  """In-process convenience wrapper combining C++20 `FrontendServer` + `HeadlessEngineDriver`."""

  def __init__(
    self,
    engine: Any,
    *,
    model_name: str = "miniinfer",
    template_style: str = "chatml",
    enable_reasoning_parser: bool = True,
    enable_tool_parser: bool = True,
  ) -> None:
    self._native = load_native_frontend()
    pieces, special_ids = extract_vocab_pieces(engine.tokenizer)
    cfg = self._native.FrontendConfig()
    cfg.model_name = model_name
    cfg.template_style = template_style
    cfg.enable_reasoning_parser = enable_reasoning_parser
    cfg.enable_tool_parser = enable_tool_parser
    eos_id = getattr(engine.tokenizer, "eos_token_id", None)
    if eos_id is not None:
      cfg.default_stop_token_ids = [int(eos_id)]

    self.bridge = self._native.InProcessEngineBridge()
    self.frontend = self._native.FrontendServer(cfg, pieces, special_ids, self.bridge)
    self.driver = HeadlessEngineDriver(engine, self.bridge)

  def start(self, host: str = "127.0.0.1", port: int = 8000) -> int:
    return int(self.frontend.start(host, int(port)))

  def stop(self) -> None:
    self.bridge.close()
    self.frontend.stop()

  def step_once(self, wait_ms: int = 10) -> int:
    return self.driver.step_once(wait_ms=wait_ms)
