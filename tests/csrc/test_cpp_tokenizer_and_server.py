"""CPU tests for C++20 `miniinfer_tokenizer` and `miniinfer_server` Python bindings."""

from __future__ import annotations

import json
import threading
import urllib.request
from types import SimpleNamespace

from miniinfer.engine.cpp_detokenizer import CppStreamDetokenizer
from miniinfer.server import OpenAIServer


class _MockTokenizer:
  eos_token_id = 5
  all_special_ids = [5]

  def get_vocab(self) -> dict[str, int]:
    return {
      "Hello": 0,
      "Ġworld": 1,  # GPT-2 byte-level BPE space ('Ġ' -> ' ')
      "Obs": 2,
      "ervation:": 3,
      "ignored": 4,
      "<|endoftext|>": 5,
    }


class _MockEngine:
  """Minimal deterministic engine stub driving OpenAIServer over real HTTP/SSE."""

  def __init__(self, token_stream: list[int]) -> None:
    self.tokenizer = _MockTokenizer()
    self._token_stream = list(token_stream)
    self._next_id = 1
    self._pos: dict[int, int] = {}
    self.cancelled: list[int] = []

  def add_request(self, prompt: str, sp, namespace_id: int = 0) -> int:
    _ = (prompt, sp, namespace_id)
    rid = self._next_id
    self._next_id += 1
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
      if idx < len(self._token_stream):
        tokens[rid] = self._token_stream[idx]
        self._pos[rid] = idx + 1
      if self._pos[rid] >= len(self._token_stream):
        finished.append(rid)
        self._pos.pop(rid, None)
    return SimpleNamespace(tokens=tokens, finished_request_ids=finished)


def test_cpp_detokenizer_gpt2_bpe_utf8_and_stop_strings():
  # 1. Raw byte UTF-8 split ('你' = E4 BD A0) + stop string holdback.
  detok = CppStreamDetokenizer(
    pieces=[b"\xe4", b"\xbd\xa0", b"STOP", b"!"],
    special_ids=[],
  )
  detok.add_request(1, stop_strings=["STOP"])
  assert detok.step(1, 0).delta == ""
  assert detok.step(1, 1).delta == "你"
  res = detok.step(1, 2)
  assert res.stopped and res.matched_stop == "STOP" and res.delta == ""

  # 2. from_hf_tokenizer handles GPT-2 'Ġ' -> ' '.
  hf_detok = CppStreamDetokenizer.from_hf_tokenizer(_MockTokenizer())
  hf_detok.add_request(2, stop_token_ids=[5])
  out = hf_detok.step_batch([2, 2], [0, 1])
  assert "".join(r.delta for r in out) == "Hello world"
  assert hf_detok.step(2, 5).stopped


def test_cpp_openai_server_sse_streaming_and_stop_cancellation():
  engine = _MockEngine(token_stream=[0, 1, 2, 3, 4])
  srv = OpenAIServer(engine, model_name="Qwen3-0.6B")
  port = srv.start("127.0.0.1", 0)
  stop_flag = threading.Event()

  def _loop() -> None:
    while not stop_flag.is_set():
      srv.serve_once(wait_ms=10)

  t = threading.Thread(target=_loop, daemon=True)
  t.start()
  try:
    # 1. Health check.
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
      assert resp.status == 200
      assert json.loads(resp.read())["status"] == "ok"

    # 2. Streaming chat completion with stop string "Observation:" cancels engine before token 4.
    body = json.dumps(
      {
        "model": "Qwen3-0.6B",
        "stream": True,
        "stop": ["Observation:"],
        "messages": [{"role": "user", "content": "hi"}],
      }
    ).encode("utf-8")
    req = urllib.request.Request(
      f"http://127.0.0.1:{port}/v1/chat/completions",
      data=body,
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    chunks: list[str] = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=5) as resp:
      assert "text/event-stream" in resp.headers.get("Content-Type", "")
      for raw_line in resp:
        line = raw_line.decode("utf-8").strip()
        if not line.startswith("data: "):
          continue
        payload = line[6:]
        if payload == "[DONE]":
          saw_done = True
          break
        data = json.loads(payload)
        delta = data["choices"][0]["delta"].get("content", "")
        if delta:
          chunks.append(delta)
    assert saw_done
    assert "".join(chunks) == "Hello world"
    assert len(engine.cancelled) == 1

    # 3. Non-streaming completion.
    engine._token_stream = [0, 1, 5]
    body2 = json.dumps({"model": "Qwen3-0.6B", "stream": False, "prompt": "hi"}).encode("utf-8")
    req2 = urllib.request.Request(
      f"http://127.0.0.1:{port}/v1/completions",
      data=body2,
      headers={"Content-Type": "application/json"},
      method="POST",
    )
    with urllib.request.urlopen(req2, timeout=5) as resp2:
      data2 = json.loads(resp2.read())
      assert data2["choices"][0]["text"] == "Hello world"
  finally:
    stop_flag.set()
    t.join(timeout=2)
    srv.stop()
