"""Real-GPU parity tests for Breakable CUDA Graph on Dense (Qwen3) and Hybrid (Qwen3.5)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils.sampling_params import SamplingParams

QWEN3_MODEL = Path(os.environ.get("MINIINFER_TEST_MODEL", "/home/lzy/models/Qwen3-0.6B"))
QWEN35_MODEL = Path(os.environ.get("MINIINFER_QWEN35_MODEL", "/home/lzy/models/qwen3.5-0.8B"))


def _run_batch(
  engine: LLMEngine, prompts: list[str | list[int]], max_tokens: int = 16
) -> list[list[int]]:
  sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
  rids = [engine.add_request(p, sp) for p in prompts]
  while not engine.is_finished():
    engine.step_overlap()
  return [list(engine._req_by_id[r].output_ids) for r in rids]


@pytest.mark.skipif(
  not torch.cuda.is_available() or not QWEN3_MODEL.is_dir(),
  reason=f"Requires CUDA GPU and local model at {QWEN3_MODEL}",
)
def test_breakable_cuda_graph_dense_matches_eager_prefill(monkeypatch):
  monkeypatch.setenv("MINIINFER_BREAKABLE_CG", "1")
  engine = LLMEngine(
    model=str(QWEN3_MODEL),
    enforce_eager=False,
    enable_prefix_cache=False,
    enable_overlap=True,
    max_num_seqs=8,
    max_context_len=512,
    gpu_memory_utilization=0.70,
    page_size=16,
    use_chat_template=False,
  )
  try:
    bcg = getattr(engine.model_runner, "breakable_graph_runner", None)
    assert bcg is not None and bcg.is_available(), "BreakableCudaGraphRunner failed to capture"

    exact_toks = engine.tokenizer.encode(
      "Explain why breakable CUDA graphs accelerate prefill and mixed batches in LLM serving engines. "
      * 2,
      add_special_tokens=False,
    )[:32]
    assert len(exact_toks) == 32

    padded_prompts = [
      "Explain why breakable CUDA graphs accelerate prefill in LLM serving:",
      "Write a short haiku about GPUs and latency:",
      "1 + 2 + 3 + 4 + 5 =",
    ]

    bcg_exact = _run_batch(engine, [exact_toks], max_tokens=16)
    bcg_padded = _run_batch(engine, padded_prompts, max_tokens=16)
    assert bcg.replay_count >= 2, "Expected BreakableCudaGraphRunner to replay both prefills"

    engine.model_runner.breakable_graph_runner = None
    eager_exact = _run_batch(engine, [exact_toks], max_tokens=16)
    eager_padded = _run_batch(engine, padded_prompts, max_tokens=16)

    assert bcg_exact == eager_exact, (
      f"Exact-bucket dense BCG diverged: {bcg_exact} != {eager_exact}"
    )
    assert [o[0] for o in bcg_padded] == [o[0] for o in eager_padded]
  finally:
    engine.stop()


@pytest.mark.skipif(
  not torch.cuda.is_available() or not QWEN35_MODEL.is_dir(),
  reason=f"Requires CUDA GPU and local model at {QWEN35_MODEL}",
)
def test_breakable_cuda_graph_hybrid_matches_eager_prefill(monkeypatch):
  monkeypatch.setenv("MINIINFER_BREAKABLE_CG", "1")
  engine = LLMEngine(
    model=str(QWEN35_MODEL),
    dtype=torch.bfloat16,
    enforce_eager=False,
    enable_prefix_cache=False,
    enable_overlap=True,
    max_num_seqs=4,
    max_context_len=512,
    gpu_memory_utilization=0.75,
    page_size=16,
    use_chat_template=False,
  )
  try:
    bcg = getattr(engine.model_runner, "breakable_graph_runner", None)
    assert bcg is not None and bcg.is_available() and bcg.is_hybrid

    exact_toks = engine.tokenizer.encode(
      "The capital of France is Paris, and the capital of Japan is Tokyo. "
      "Explain in one clear sentence why Tokyo is famous for technology, culture, and food: " * 2,
      add_special_tokens=False,
    )[:32]
    assert len(exact_toks) == 32

    padded_prompts = [
      "Explain why breakable CUDA graphs accelerate hybrid prefill:",
      "1 + 2 + 3 + 4 =",
    ]

    bcg_exact = _run_batch(engine, [exact_toks], max_tokens=16)
    bcg_padded = _run_batch(engine, padded_prompts, max_tokens=16)
    assert bcg.replay_count >= 2, "Expected Hybrid BreakableCudaGraphRunner to replay both prefills"

    engine.model_runner.breakable_graph_runner = None
    eager_exact = _run_batch(engine, [exact_toks], max_tokens=16)
    eager_padded = _run_batch(engine, padded_prompts, max_tokens=16)

    assert bcg_exact == eager_exact, (
      f"Exact-bucket hybrid BCG diverged: {bcg_exact} != {eager_exact}"
    )
    assert [o[0] for o in bcg_padded] == [o[0] for o in eager_padded]
  finally:
    engine.stop()
