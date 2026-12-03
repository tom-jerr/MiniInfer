"""Real GPU end-to-end tests for LLMEngine driven by the C++20 `miniinfer_scheduler`."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils.sampling_params import SamplingParams

DEFAULT_MODEL = Path(os.environ.get("MINIINFER_TEST_MODEL", "/home/lzy/models/Qwen3-0.6B"))

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or not DEFAULT_MODEL.is_dir(),
  reason=f"Requires CUDA GPU and local model at {DEFAULT_MODEL}",
)


def _run_until_done(engine: LLMEngine):
  steps = []
  while not engine.is_finished():
    steps.append(engine.step())
  return steps


def test_cpp_engine_gpu_e2e_multiturn_prefix_namespace_and_sync_guard(monkeypatch):
  engine = LLMEngine(
    model=str(DEFAULT_MODEL),
    enforce_eager=True,
    enable_prefix_cache=True,
    enable_overlap=False,
    max_num_seqs=4,
    max_context_len=512,
    gpu_memory_utilization=0.70,
    page_size=16,
    use_chat_template=False,
  )
  try:
    assert engine.execution_backend == "cpp"
    sp = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)

    # Turn 1 (cold): >= 32 tokens so at least 2 full 16-token prefix pages are published.
    base_tokens = engine.tokenizer.encode(
      "The quick brown fox jumps over the lazy dog while studying distributed systems "
      "and high performance inference engines in modern C++20. " * 2,
      add_special_tokens=False,
    )[:48]
    assert len(base_tokens) == 48

    req1 = engine.add_request(base_tokens, sp, namespace_id=101)
    steps1 = _run_until_done(engine)
    prefill1 = next(s for s in steps1 if s.num_prefill_tokens > 0)
    assert prefill1.prefill_prefix_lens[req1] == 0
    out1 = list(engine._req_by_id[req1].output_ids)
    assert len(out1) == 8

    # Arm TokenSpeed/DeepInfer steady-state zero implicit CUDA sync gate after Turn 1 warms up
    # torch.compile (inductor's one-time _sfdp_init() does a host->device constant upload).
    monkeypatch.setenv("MINIINFER_DATA_PLANE_SYNC_DEBUG", "error")

    # Turn 2 (warm, same namespace 101): must reuse all 48 prefix tokens and produce identical
    # continuation when given the same prompt + 1 new token deterministically.
    turn2_tokens = base_tokens + [out1[0]]
    req2 = engine.add_request(
      turn2_tokens, SamplingParams(temperature=0.0, max_tokens=7, ignore_eos=True), namespace_id=101
    )
    steps2 = _run_until_done(engine)
    prefill2 = next(s for s in steps2 if s.num_prefill_tokens > 0)
    assert prefill2.prefill_prefix_lens[req2] == 48
    assert prefill2.prefill_extend_lens[req2] == 1
    out2 = list(engine._req_by_id[req2].output_ids)
    assert out2 == out1[1:], f"Prefix-cached decode diverged from cold decode: {out2} != {out1[1:]}"

    # Turn 3 (different namespace 202): must NOT hit namespace 101's cached prefix!
    req3 = engine.add_request(
      turn2_tokens, SamplingParams(temperature=0.0, max_tokens=7, ignore_eos=True), namespace_id=202
    )
    steps3 = _run_until_done(engine)
    prefill3 = next(s for s in steps3 if s.num_prefill_tokens > 0)
    assert prefill3.prefill_prefix_lens[req3] == 0
    assert list(engine._req_by_id[req3].output_ids) == out1[1:]

    # Concurrent 2-request batch + mid-flight cancel leaves zero leaked slots.
    r_a = engine.add_request(
      base_tokens[:24],
      SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True),
      namespace_id=303,
    )
    r_b = engine.add_request(
      base_tokens[4:28],
      SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True),
      namespace_id=304,
    )
    engine.step()  # prefill
    engine.cancel_request(r_b)
    _run_until_done(engine)
    assert len(engine._req_by_id[r_a].output_ids) == 6
    assert engine._req_by_id[r_b].finished_reason == "cancelled"
    tel = engine.control_plane.telemetry()
    assert tel.active_requests == 0
    assert tel.req_pool_free == 4
  finally:
    engine.stop()


def test_cpp_engine_gpu_zos_overlap_matches_sync_with_cudagraph_and_sync_guard(monkeypatch):
  prompts = [
    [100 + i for i in range(32)],
    [200 + i for i in range(40)],
    [300 + i for i in range(28)],
  ]
  max_toks = [5, 12, 19]  # staggered finishes exercise speculative 1-token discard

  def run_mode(enable_overlap: bool) -> list[list[int]]:
    engine = LLMEngine(
      model=str(DEFAULT_MODEL),
      dtype=torch.bfloat16,
      enforce_eager=False,
      enable_prefix_cache=False,
      enable_overlap=enable_overlap,
      max_num_seqs=4,
      max_context_len=512,
      gpu_memory_utilization=0.70,
      page_size=16,
      use_chat_template=False,
    )
    try:
      # Warmup before arming strict zero-sync guard.
      engine.generate(
        prompts=[[100, 101, 102, 103] * 4],
        sampling_params=[SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)],
        use_tqdm=False,
      )
      monkeypatch.setenv("MINIINFER_DATA_PLANE_SYNC_DEBUG", "error")
      sps = [SamplingParams(temperature=0.0, max_tokens=m, ignore_eos=True) for m in max_toks]
      outs = engine.generate(prompts=prompts, sampling_params=sps, use_tqdm=False)
      assert engine.control_plane.idle()
      tel = engine.control_plane.telemetry()
      assert tel.active_requests == 0 and tel.req_pool_free == 4
      return [list(o["token_ids"]) for o in outs]
    finally:
      monkeypatch.delenv("MINIINFER_DATA_PLANE_SYNC_DEBUG", raising=False)
      engine.stop()

  sync_outs = run_mode(False)
  zos_outs = run_mode(True)
  assert zos_outs == sync_outs, f"ZOS overlap diverged from sync: {zos_outs} != {sync_outs}"
