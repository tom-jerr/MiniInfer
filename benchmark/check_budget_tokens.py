"""Run one agent turn with a given step budget; print the per-request token streams."""
import json, sys
sys.path.insert(0, "/home/lzy/MiniInfer")
from pathlib import Path
import torch
from benchmark.bench_agent_multiturn import GEN_PROMPT, load_sessions, render_system, select_sessions, session_segments
from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils.sampling_params import SamplingParams

budget = int(sys.argv[1])
sessions = select_sessions(load_sessions(Path("/home/lzy/MiniInfer/benchmark/data/agent_multiturn")), 8, 0)
engine = LLMEngine("/home/lzy/models/Qwen3-0.6B", dtype=torch.float16, gpu_memory_utilization=0.9,
                   max_num_seqs=8, max_context_len=8192, page_size=16, max_extend_len=budget,
                   enable_prefix_cache=True, enable_chunked_prefill=False, enable_overlap=False,
                   enforce_eager=False, use_chat_template=False)
try:
    enc = engine.prompt_tokenizer.encode_one
    gen = enc(GEN_PROMPT)
    prompts = [enc(render_system(s["system"])) + enc(session_segments(s)[0]) + gen for s in sessions]
    params = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    ids = engine.add_requests(prompts, [params] * len(prompts))
    outs = {}
    steps = 0
    while not engine.is_finished():
        step = engine.step_overlap()
        steps += 1
        for o in step.outputs:
            outs[o.request_id] = list(o.output_token_ids)
    print(json.dumps({"budget": budget, "steps": steps,
                      "streams": {str(k): outs.get(k, []) for k in ids}}))
finally:
    engine.stop()
