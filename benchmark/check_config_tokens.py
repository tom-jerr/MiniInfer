"""Token identity across engine configurations (greedy, ignore_eos).

Runs the agent turns under a given engine config and prints (or writes) the
per-request token streams, so two configs — baseline vs a Host-tier arm, or a
chunked-prefill boundary — can be compared token by token. Turn k's prompt is
the previous turn's prompt + its own generated tokens + the next segment, i.e.
exactly what ``bench_agent_multiturn.run_mode`` drives, so a diff here is a diff
of the real workload.

Usage:
  .venv/bin/python benchmark/check_config_tokens.py --model ... --dtype bf16 \
      --data-dir benchmark/data/agent_multiturn --turns 3 --out /tmp/x.json
  # 对比两个配置（逐 token）：
  .venv/bin/python benchmark/check_config_tokens.py --compare /tmp/a.json /tmp/b.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmark.bench_agent_multiturn import (
  GEN_PROMPT,
  TURN_CLOSE,
  environment_snapshot,
  load_sessions,
  render_system,
  select_sessions,
  session_segments,
)
from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.utils.sampling_params import SamplingParams


def run_streams(args) -> dict:
  engine = LLMEngine(
    args.model,
    dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16,
    gpu_memory_utilization=args.gpu_util,
    max_num_seqs=args.max_seqs,
    max_context_len=args.max_context_len,
    page_size=args.page_size,
    max_extend_len=args.max_extend_len,
    enable_prefix_cache=True,
    enable_chunked_prefill=args.chunked_prefill_size > 0,
    chunked_prefill_size=args.chunked_prefill_size or 4096,
    enable_overlap=args.enable_overlap,
    enforce_eager=not args.cuda_graph,
    use_chat_template=False,
    **({} if not args.max_total_tokens else {"max_total_tokens": args.max_total_tokens}),
  )
  try:
    sessions = select_sessions(load_sessions(Path(args.data_dir)), args.sessions, args.seed)
    enc = engine.prompt_tokenizer.encode_one
    gen, close = enc(GEN_PROMPT), enc(TURN_CLOSE)
    prepared = [
      {
        "session_id": session["session_id"],
        "system": enc(render_system(session["system"])),
        "segments": [enc(seg) for seg in session_segments(session)[: args.turns]],
      }
      for session in sessions
    ]
    prepared = [item for item in prepared if item["segments"]]
    histories = [item["system"] + item["segments"][0] + gen for item in prepared]
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new, ignore_eos=True)
    streams: dict[str, list[int]] = {}
    steps_total = 0
    for turn in range(max(len(item["segments"]) for item in prepared)):
      active = [i for i, item in enumerate(prepared) if len(item["segments"]) > turn]
      if not active:
        break
      prompts = [
        (prepared[i]["system"] + prepared[i]["segments"][0] + gen) if turn == 0
        else (histories[i] + prepared[i]["segments"][turn] + gen)
        for i in active
      ]
      ids = engine.add_requests(prompts, [params] * len(prompts))
      outs: dict[int, list[int]] = {}
      while not engine.is_finished():
        step = engine.step_overlap()
        steps_total += 1
        for output in step.outputs:
          outs[output.request_id] = list(output.output_token_ids)
      for index, request_id, prompt in zip(active, ids, prompts):
        token_ids = outs.get(request_id, [])
        streams[f"{prepared[index]['session_id']}#{turn}"] = token_ids
        histories[index] = prompt + token_ids + close
    return {
      "model": args.model,
      "dtype": args.dtype,
      "sessions": [item["session_id"] for item in prepared],
      "max_extend_len": args.max_extend_len,
      "max_seqs": args.max_seqs,
      "max_new": args.max_new,
      "turns": args.turns,
      "seed": args.seed,
      "chunked_prefill_size": args.chunked_prefill_size,
      "enable_overlap": args.enable_overlap,
      "cuda_graph": args.cuda_graph,
      "max_total_tokens": args.max_total_tokens,
      "kv_slots": int(engine.kv_cache_mgr.size),
      "graph_bucket_step": os.environ.get("MINIINFER_GRAPH_BUCKET_STEP", "0"),
      "environment": environment_snapshot(),
      "steps": steps_total,
      "streams": streams,
    }
  finally:
    engine.stop()


def compare(left: dict, right: dict) -> dict:
  keys = sorted(set(left["streams"]) | set(right["streams"]))
  diverged = []
  for key in keys:
    a, b = left["streams"].get(key), right["streams"].get(key)
    if a != b:
      first = next(
        (i for i, (x, y) in enumerate(zip(a or [], b or [])) if x != y),
        min(len(a or []), len(b or [])),
      )
      diverged.append(
        {"key": key, "first_divergence": first, "left": a, "right": b}
      )
  return {
    "n_requests": len(keys),
    "n_diverged": len(diverged),
    "identical": not diverged,
    "diverged": diverged,
  }


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--model", default="/home/lzy/models/Qwen3-0.6B")
  ap.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
  ap.add_argument("--data-dir", default="benchmark/data/agent_multiturn")
  ap.add_argument("--sessions", type=int, default=8)
  ap.add_argument("--turns", type=int, default=3)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--max-new", type=int, default=32)
  ap.add_argument("--max-seqs", type=int, default=8)
  ap.add_argument("--max-extend-len", type=int, default=8192)
  ap.add_argument("--max-context-len", type=int, default=8192)
  ap.add_argument("--gpu-util", type=float, default=0.9)
  ap.add_argument("--page-size", type=int, default=16)
  ap.add_argument("--chunked-prefill-size", type=int, default=0, help="0 = 关闭分块 prefill")
  ap.add_argument("--enable-overlap", action="store_true")
  ap.add_argument("--max-total-tokens", type=int, default=0,
                  help="0 = 由 gpu-util 探测决定；>0 时两臂必须同值，否则重算差异会伪装成配置差异")
  ap.add_argument("--cuda-graph", action="store_true")
  ap.add_argument("--out", default=None)
  ap.add_argument("--compare", nargs=2, default=None, metavar=("LEFT", "RIGHT"),
                  help="比较两份已有结果，不再启动引擎")
  args = ap.parse_args()

  if args.compare:
    left = json.loads(Path(args.compare[0]).read_text())
    right = json.loads(Path(args.compare[1]).read_text())
    verdict = compare(left, right)
    print(json.dumps(verdict, ensure_ascii=False)[:4000])
    print(f"[compare] {args.compare[0]} vs {args.compare[1]}: "
          f"{verdict['n_requests']} requests, {verdict['n_diverged']} diverged")
    raise SystemExit(0 if verdict["identical"] else 1)

  payload = run_streams(args)
  text = json.dumps(payload, ensure_ascii=False)
  if args.out:
    Path(args.out).write_text(text)
    print(f"[out] wrote {args.out} ({len(payload['streams'])} request streams)")
  else:
    print(text)


if __name__ == "__main__":
  main()
