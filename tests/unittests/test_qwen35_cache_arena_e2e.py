"""Real-GPU E2E test for TokenSpeed-style Qwen3.5-0.8B on unified CacheArena + C++20 Scheduler."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils.sampling_params import SamplingParams

QWEN35_MODEL = Path(os.environ.get("MINIINFER_QWEN35_MODEL", "/home/lzy/models/qwen3.5-0.8B"))

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or not QWEN35_MODEL.is_dir(),
  reason=f"Requires CUDA GPU and local Qwen3.5-0.8B at {QWEN35_MODEL}",
)


def _run_until_done(engine: LLMEngine):
  steps = []
  while not engine.is_finished():
    steps.append(engine.step_overlap())
  return steps


def test_qwen35_08b_cache_arena_multiturn_prefix_and_overlap():
  engine = LLMEngine(
    model=str(QWEN35_MODEL),
    dtype=torch.bfloat16,
    enforce_eager=False,
    enable_prefix_cache=True,
    enable_overlap=True,
    max_num_seqs=4,
    max_context_len=512,
    gpu_memory_utilization=0.75,
    page_size=16,
    use_chat_template=False,
  )
  try:
    # Verify unified single uint8 CacheArena with 2 groups: full_kv (6 layers) + gdn_state (18 layers)
    assert engine.cache_arena is not None
    assert len(engine.cache_arena.plan.groups) == 2
    assert engine.cache_arena.plan.groups[0].spec.group_id == "full_kv"
    assert engine.cache_arena.plan.groups[1].spec.group_id == "gdn_state"

    sp = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
    prompt = (
      "Count from one to twenty in English words separated by commas: "
      "one, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, "
    ) * 2
    base_tokens = engine.tokenizer.encode(prompt, add_special_tokens=False)[:32]
    assert len(base_tokens) == 32

    # Turn 1 (cold): publishes 2 aligned 16-token checkpoints for both full_kv and gdn_state
    r1 = engine.add_request(base_tokens, sp, namespace_id=7)
    steps1 = _run_until_done(engine)
    pf1 = next(s for s in steps1 if s.num_prefill_tokens > 0)
    assert pf1.prefill_prefix_lens[r1] == 0
    out1 = list(engine._req_by_id[r1].output_ids)
    assert len(out1) == 16

    # Turn 2 (warm, same namespace): must reuse all 32 tokens (both KV pages AND GDN checkpoint!)
    # and produce the exact same continuation tokens as Turn 1!
    turn2_tokens = base_tokens + [out1[0]]
    r2 = engine.add_request(
      turn2_tokens, SamplingParams(temperature=0.0, max_tokens=15, ignore_eos=True), namespace_id=7
    )
    steps2 = _run_until_done(engine)
    pf2 = next(s for s in steps2 if s.num_prefill_tokens > 0)
    assert pf2.prefill_prefix_lens[r2] == 32
    assert pf2.prefill_extend_lens[r2] == 1
    out2 = list(engine._req_by_id[r2].output_ids)
    assert out2 == out1[1:], f"Qwen3.5 prefix-cached continuation diverged: {out2} != {out1[1:]}"

    # Verify zero leaked blocks in C++ BlockPool
    tel = engine.control_plane.telemetry()
    assert tel.active_requests == 0
    assert tel.req_pool_free == 4
  finally:
    engine.stop()
