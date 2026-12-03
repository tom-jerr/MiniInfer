"""CPU tests for the vLLM-Rust-style layered C++20 Frontend (`miniinfer_frontend`)."""

from __future__ import annotations

import json
import os
import threading
import urllib.request
from types import SimpleNamespace

from miniinfer.engine.cpp_detokenizer import extract_vocab_pieces
from miniinfer.server.cpp_frontend import (
  CppFrontendServer,
  HeadlessEngineDriver,
  load_native_frontend,
)


class _ReasoningToolTokenizer:
  eos_token_id = 7
  all_special_ids = [7]

  def get_vocab(self) -> dict[str, int]:
    return {
      "<think>": 0,
      "thinking": 1,
      "</think>": 2,
      "Answer": 3,
      "<tool_call>": 4,
      '{"name":"search","arguments":{"q":"vllm"}}': 5,
      "</tool_call>": 6,
      "<|im_end|>": 7,
    }


class _StubEngine:
  def __init__(self, tokens: list[int]) -> None:
    self.tokenizer = _ReasoningToolTokenizer()
    self._tokens = list(tokens)
    self._next = 1
    self._pos: dict[int, int] = {}
    self.prompts: list[str] = []
    self.cancelled: list[int] = []

  def add_request(self, prompt, sp, namespace_id: int = 0) -> int:
    _ = (sp, namespace_id)
    self.prompts.append(str(prompt))
    rid = self._next
    self._next += 1
    self._pos[rid] = 0
    return rid

  def cancel_request(self, rid: int) -> None:
    self.cancelled.append(rid)
    self._pos.pop(rid, None)

  def step(self):
    tokens: dict[int, int] = {}
    finished: list[int] = []
    for rid in list(self._pos.keys()):
      idx = self._pos[rid]
      if idx < len(self._tokens):
        tokens[rid] = self._tokens[idx]
        self._pos[rid] = idx + 1
      if self._pos[rid] >= len(self._tokens):
        finished.append(rid)
        self._pos.pop(rid, None)
    return SimpleNamespace(tokens=tokens, finished_request_ids=finished)


def test_cpp_frontend_inprocess_render_reasoning_and_tool_calls():
  engine = _StubEngine([0, 1, 2, 3, 4, 5, 6, 7])
  srv = CppFrontendServer(engine, model_name="Qwen3-0.6B")
  port = srv.start("127.0.0.1", 0)
  stop_ev = threading.Event()

  t = threading.Thread(
    target=lambda: [srv.step_once(10) for _ in iter(stop_ev.is_set, True)],
    daemon=True,
  )
  t.start()
  try:
    # 1. Engine-free `/v1/chat/completions/render`.
    r_req = urllib.request.Request(
      f"http://127.0.0.1:{port}/v1/chat/completions/render",
      data=json.dumps(
        {
          "messages": [{"role": "user", "content": "hi"}],
          "chat_template_kwargs": {"enable_thinking": False},
        }
      ).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    with urllib.request.urlopen(r_req, timeout=5) as resp:
      rendered = json.loads(resp.read())["rendered_prompt"]
      assert "<|im_start|>user\nhi<|im_end|>\n" in rendered
      assert "<think>\n\n</think>" in rendered
      assert len(engine.prompts) == 0  # Engine untouched!

    # 2. Streaming SSE separates `reasoning_content`, `content`, and `tool_calls`.
    s_req = urllib.request.Request(
      f"http://127.0.0.1:{port}/v1/chat/completions",
      data=json.dumps(
        {"stream": True, "messages": [{"role": "user", "content": "find vllm"}]}
      ).encode("utf-8"),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    reasoning, content, tool_names = [], [], []
    finish_reason = None
    with urllib.request.urlopen(s_req, timeout=5) as resp:
      for raw in resp:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
          continue
        ch = json.loads(line[6:])["choices"][0]
        delta = ch["delta"]
        if "reasoning_content" in delta:
          reasoning.append(delta["reasoning_content"])
        if "content" in delta:
          content.append(delta["content"])
        if "tool_calls" in delta:
          tool_names.append(delta["tool_calls"][0]["function"]["name"])
        if ch["finish_reason"]:
          finish_reason = ch["finish_reason"]

    assert "".join(reasoning) == "thinking"
    assert "".join(content) == "Answer"
    assert tool_names == ["search"]
    assert finish_reason == "tool_calls"
    assert "<|im_start|>user\nfind vllm<|im_end|>" in engine.prompts[0]
  finally:
    stop_ev.set()
    t.join(timeout=2)
    srv.stop()


def test_cpp_frontend_unix_ipc_headless_engine_boundary(tmp_path):
  mod = load_native_frontend()
  sock_path = str(tmp_path / f"engine_{os.getpid()}.sock")

  engine = _StubEngine([0, 1, 2, 3, 7])
  ipc_srv = mod.UnixIpcEngineServer()
  ipc_srv.start(sock_path)
  driver = HeadlessEngineDriver(engine, ipc_srv)

  ipc_cli = mod.UnixIpcEngineClient()
  ipc_cli.connect(sock_path)

  pieces, special_ids = extract_vocab_pieces(engine.tokenizer)
  cfg = mod.FrontendConfig()
  cfg.model_name = "Qwen3-0.6B"
  cfg.default_stop_token_ids = [7]
  fe = mod.FrontendServer(cfg, pieces, special_ids, ipc_cli)
  port = fe.start("127.0.0.1", 0)

  stop_ev = threading.Event()
  t = threading.Thread(
    target=lambda: [driver.step_once(10) for _ in iter(stop_ev.is_set, True)],
    daemon=True,
  )
  t.start()
  try:
    req = urllib.request.Request(
      f"http://127.0.0.1:{port}/v1/chat/completions",
      data=json.dumps({"stream": False, "messages": [{"role": "user", "content": "ipc"}]}).encode(
        "utf-8"
      ),
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
      data = json.loads(resp.read())
      msg = data["choices"][0]["message"]
      assert msg["reasoning_content"] == "thinking"
      assert msg["content"] == "Answer"
      assert data["choices"][0]["finish_reason"] == "stop"
  finally:
    stop_ev.set()
    t.join(timeout=2)
    fe.stop()
    ipc_cli.close()
    ipc_srv.stop()
