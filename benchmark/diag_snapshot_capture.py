"""Verify the snapshot-capture mechanism: which seq_lens actually get checkpoints?

Instrument `_capture_state_snapshot` (log call seq_len and whether it captured) and
run the same 8-session x 1-turn hybrid workload, then compare against the claim
"a single-step prefill (1330 tokens, not a page multiple) captures nothing".
"""
import sys
sys.path.insert(0, "/home/lzy/MiniInfer")
from pathlib import Path
import torch
from benchmark.bench_agent_multiturn import GEN_PROMPT, load_sessions, render_system, select_sessions, session_segments
from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils.sampling_params import SamplingParams
from miniinfer.models import fused_qwen3_5 as M

calls = []
orig = M.Qwen35ForCausalLMWithState._capture_state_snapshot
def patched(self, cache, req):
    before = len(getattr(req, "state_snapshot_out", []) or [])
    out = orig(self, cache, req)
    after = len(getattr(req, "state_snapshot_out", []) or [])
    calls.append((int(cache.seq_len), after > before))
    return out
M.Qwen35ForCausalLMWithState._capture_state_snapshot = patched

sessions = select_sessions(load_sessions(Path("/home/lzy/MiniInfer/benchmark/data/agent_multiturn")), 8, 0)
engine = LLMEngine("/home/lzy/models/qwen3.5-0.8B", dtype=torch.bfloat16, gpu_memory_utilization=0.9,
                   max_num_seqs=8, max_context_len=8192, page_size=16, max_extend_len=8192,
                   enable_prefix_cache=True, enable_chunked_prefill=False, enable_overlap=False,
                   enforce_eager=True, use_chat_template=False)
try:
    enc = engine.prompt_tokenizer.encode_one
    gen = enc(GEN_PROMPT)
    prompts = [enc(render_system(s["system"])) + enc(session_segments(s)[0]) + gen for s in sessions]
    params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
    ids = engine.add_requests(prompts, [params] * len(prompts))
    while not engine.is_finished():
        engine.step_overlap()
    captured = sorted({s for s, ok in calls if ok})
    attempted = sorted({s for s, _ in calls})
    print("prompt_lens:", [len(p) for p in prompts])
    print("capture attempts (distinct seq_len):", attempted)
    print("snapshots actually captured at:", captured[:20], "..." if len(captured) > 20 else "")
finally:
    engine.stop()
