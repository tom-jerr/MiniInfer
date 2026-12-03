"""The unified pool lends in both directions on the *allocator* path too.

The Rust ledger drives those transactions with its own frontier; the ordinary
engine's KV capacity is the paged allocator, so the same story needs
``PagedTokenAllocator.shrink_capacity`` (give the highest page ids back when they
are unallocated) and an evict-hook chain: the radix first tries to *drop* a
cached state (cheaper, no byte movement — the plan's preferred order) and only
when nothing is droppable does the engine hand drained KV bytes back as a
checkpoint slot.

With the unified pool the engine's KV capacity comes from the joint plan, so the
test creates the precondition explicitly: one call to the *registered* reclaim
hook (the same one `prepare_for_extend` uses when the allocator runs short) hands
one of the two checkpoint slots to KV. Two concurrent sessions then starve the
remaining slot at their own prefill boundaries — both boundary nodes are locked
by their running requests, so the radix cannot drop either state, which is
exactly the case that must fall through to the byte-level lend.
"""

from __future__ import annotations

import os

import pytest
import torch

MODEL_PATH = os.environ.get("QWEN35_MODEL_PATH", "/home/lzy/models/qwen3.5-0.8B")
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16
PAGE_SIZE = 16
N_NEW = 8
STATE_SLOTS = 2

PROMPT_A = [
  760,
  3712,
  314,
  279,
  12386,
  19825,
  42824,
  777,
  1056,
  264,
  15706,
  1578,
  13,
  733,
  264,
  2342,
  22157,
  11,
  10033,
  279,
  1822,
  10814,
  314,
  1141,
  17177,
  11,
  20434,
  383,
  6739,
  321,
  6079,
  9085,
  13,
  5044,
  381,
  61446,
  321,
  5759,
  678,
  4087,
  430,
  264,
  2716,
  1103,
  440,
  2250,
  16916,
  3387,
]
PROMPT_B = [
  576,
  10012,
  279,
  4225,
  315,
  16171,
  11,
  323,
  358,
  1184,
  311,
  2585,
  279,
  4225,
  315,
  29175,
  13,
  4257,
  31175,
  11,
  1332,
  12861,
  3596,
  11,
  323,
  17338,
  3236,
  311,
  5641,
  1103,
  311,
  5688,
  382,
  1288,
  6461,
  374,
  4786,
  315,
  2022,
  11,
  323,
  264,
  12122,
  11187,
  1465,
  5617,
  499,
  1688,
]

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the data plane needs a GPU")


def _require_model():
  if not os.path.isdir(MODEL_PATH):
    pytest.skip(f"model dir not found: {MODEL_PATH}")


def _hf_greedy(prompt, n_new=N_NEW):
  from transformers import Qwen3_5ForConditionalGeneration

  model = (
    Qwen3_5ForConditionalGeneration.from_pretrained(
      MODEL_PATH, dtype=DTYPE, attn_implementation="eager", device_map="cuda"
    )
    .to(DEVICE)
    .eval()
  )
  try:
    with torch.no_grad():
      out = model(input_ids=torch.tensor([prompt], device=DEVICE), use_cache=True)
      past = out.past_key_values
      tokens = []
      for _ in range(n_new):
        token = out.logits[:, -1].argmax(-1)
        tokens.append(int(token.item()))
        out = model(input_ids=token.unsqueeze(0), past_key_values=past, use_cache=True)
        past = out.past_key_values
      return tokens
  finally:
    del model
    torch.cuda.empty_cache()


def test_a_starved_checkpoint_pool_gets_drained_kv_pages_back():
  _require_model()
  import atexit

  from benchmark.python_reference import load_python_engine

  LLMEngine = load_python_engine()
  from miniinfer.utils.sampling_params import SamplingParams

  want_a = _hf_greedy(PROMPT_A)
  want_b = _hf_greedy(PROMPT_B)
  params = SamplingParams(temperature=0.0, max_tokens=N_NEW, ignore_eos=True)

  previous = os.environ.get("MINIINFER_HYBRID_STATE_SLOTS")
  os.environ["MINIINFER_HYBRID_STATE_SLOTS"] = str(STATE_SLOTS)
  try:
    engine = LLMEngine(
      MODEL_PATH,
      dtype=DTYPE,
      attention_backend="flashinfer",
      gpu_memory_utilization=0.5,
      max_num_seqs=2,
      max_context_len=512,
      max_extend_len=2048,
      page_size=PAGE_SIZE,
      enable_prefix_cache=True,
      enable_chunked_prefill=False,
      enable_overlap=False,
      enforce_eager=True,
      use_chat_template=False,
    )
  finally:
    if previous is None:
      os.environ.pop("MINIINFER_HYBRID_STATE_SLOTS", None)
    else:
      os.environ["MINIINFER_HYBRID_STATE_SLOTS"] = previous

  try:
    assert engine._unified_pool is not None, "this test needs the unified pool"
    state_pool = engine._unified_state_pool
    allocator = engine.kv_cache_mgr.token_allocator
    assert state_pool.num_slots == STATE_SLOTS

    # Precondition: the KV side borrowed one checkpoint slot (the same call the
    # extend path makes when the allocator is short).
    assert engine.kv_cache_mgr.reclaim_hook(PAGE_SIZE * 2) > 0
    assert state_pool.num_slots == STATE_SLOTS - 1
    pages_after_yield = allocator.num_pages

    # Two concurrent sessions, two distinct boundary nodes, one usable slot: the
    # second capture has nothing to drop (both nodes are locked by running
    # requests) and must be served by the KV -> state lend.
    out = engine.generate([PROMPT_A, PROMPT_B], params, use_tqdm=False)
    got_a, got_b = list(out[0]["token_ids"]), list(out[1]["token_ids"])
    assert got_a == want_a and got_b == want_b, "the lend changed the tokens"
    assert engine._unified_lend_slots > 0, "the starved pool never got bytes back"
    assert state_pool.num_slots == STATE_SLOTS, "the ledger did not restore the slot"
    assert allocator.num_pages < pages_after_yield, "the allocator did not shrink"

    # The round trip must leave reuse intact: the same batch regenerated is
    # byte-identical and now hits the deeper boundaries.
    again = engine.generate([PROMPT_A, PROMPT_B], params, use_tqdm=False)
    assert list(again[0]["token_ids"]) == got_a and list(again[1]["token_ids"]) == got_b
  finally:
    atexit.unregister(engine.stop)
    engine.stop()
    del engine
    torch.cuda.empty_cache()
