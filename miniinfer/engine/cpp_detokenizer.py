"""Python wrapper around the C++20 `miniinfer_tokenizer` streaming detokenizer."""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_NATIVE_MOD: Any | None = None


def _candidate_so_paths() -> list[Path]:
  paths: list[Path] = []
  override = os.environ.get("MINIINFER_TOKENIZER_SO")
  if override:
    paths.append(Path(override))
  repo_root = Path(__file__).resolve().parents[2]
  for sub in ("build/cpp", "build/cpp_scheduler"):
    d = repo_root / sub
    if d.is_dir():
      paths.extend(sorted(d.glob("miniinfer_tokenizer*.so")))
  return paths


def load_native_tokenizer() -> Any:
  global _NATIVE_MOD
  if _NATIVE_MOD is not None:
    return _NATIVE_MOD
  for p in _candidate_so_paths():
    if p.is_file():
      spec = importlib.util.spec_from_file_location("miniinfer_tokenizer", str(p))
      if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _NATIVE_MOD = mod
        return mod
  raise ImportError(
    "miniinfer_tokenizer C++ extension not found. Build with: bash scripts/ci_local.sh --fast"
  )


def _gpt2_unicode_to_bytes() -> dict[str, int]:
  bs = (
    list(range(ord("!"), ord("~") + 1))
    + list(range(ord("¡"), ord("¬") + 1))
    + list(range(ord("®"), ord("ÿ") + 1))
  )
  cs = list(bs)
  n = 0
  for b in range(256):
    if b not in bs:
      bs.append(b)
      cs.append(256 + n)
      n += 1
  return {chr(c): b for b, c in zip(bs, cs)}


def extract_vocab_pieces(hf_tokenizer: Any) -> tuple[list[bytes], list[int]]:
  """Extract raw byte pieces and special token IDs from a HuggingFace tokenizer."""
  vocab: dict[str, int] = hf_tokenizer.get_vocab()
  max_id = max(vocab.values()) if vocab else -1
  pieces: list[bytes] = [b""] * (max_id + 1)
  u2b = _gpt2_unicode_to_bytes()
  special_ids = sorted(
    int(i) for i in getattr(hf_tokenizer, "all_special_ids", []) if i is not None
  )
  special_set = set(special_ids)

  for tok_str, tid in vocab.items():
    if tid in special_set:
      pieces[tid] = tok_str.encode("utf-8", errors="ignore")
      continue
    # Byte-level BPE (Qwen2/Qwen3/Qwen3.5/GPT-2/Llama-3): every char is in u2b.
    if tok_str and all(ch in u2b for ch in tok_str):
      pieces[tid] = bytes(u2b[ch] for ch in tok_str)
    else:
      # SentencePiece metaspace '▁' -> ' ' fallback.
      pieces[tid] = tok_str.replace("\u2581", " ").encode("utf-8", errors="ignore")
  return pieces, special_ids


class CppStreamDetokenizer:
  """Zero-GIL C++20 streaming detokenizer + stop-sequence matcher."""

  def __init__(self, pieces: Sequence[bytes], special_ids: Sequence[int] = ()) -> None:
    self._native = load_native_tokenizer()
    vocab = self._native.VocabTable(list(pieces), [int(i) for i in special_ids])
    self._detok = self._native.StreamDetokenizer(vocab)

  @classmethod
  def from_hf_tokenizer(cls, hf_tokenizer: Any) -> CppStreamDetokenizer:
    pieces, special_ids = extract_vocab_pieces(hf_tokenizer)
    return cls(pieces, special_ids)

  def add_request(
    self,
    req_id: int,
    *,
    stop_token_ids: Sequence[int] = (),
    stop_strings: Sequence[str] = (),
    skip_special_tokens: bool = True,
    include_stop_str: bool = False,
  ) -> None:
    cfg = self._native.StreamConfig()
    cfg.stop_token_ids = [int(i) for i in stop_token_ids]
    cfg.stop_strings = list(stop_strings)
    cfg.skip_special_tokens = bool(skip_special_tokens)
    cfg.include_stop_str = bool(include_stop_str)
    self._detok.add_request(int(req_id), cfg)

  def step(self, req_id: int, token_id: int) -> Any:
    return self._detok.step(int(req_id), int(token_id))

  def step_batch(self, req_ids: Sequence[int], token_ids: Sequence[int]) -> list[Any]:
    return self._detok.step_batch([int(r) for r in req_ids], [int(t) for t in token_ids])

  def finish(self, req_id: int) -> Any:
    return self._detok.finish(int(req_id))

  def remove_request(self, req_id: int) -> None:
    self._detok.remove_request(int(req_id))

  @property
  def active_requests(self) -> int:
    return int(self._detok.active_requests())
