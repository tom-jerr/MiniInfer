"""GSM8K accuracy and throughput: archived Python vs production Rust.

The Rust control plane is only worth having if it is invisible in the output.
This script runs the standard 5-shot GSM8K test set through either the PyTorch
reference ``LLMEngine`` or the production Rust control plane driving the same
``ModelRunner``, with identical prompts, page geometry and greedy sampling, and
compares:

  * accuracy: the answer is the first ``#### <number>`` in the completion.
    Generation runs to a fixed token budget rather than a stop sequence, and
    the few-shot pattern makes the model invent follow-up Q&A after its answer,
    so lm-eval's "last match" would score a phantom answer; the last match is
    still recorded for inspection;
  * agreement: how often the two backends emitted the same tokens and the same
    final answer for a question;
  * throughput: wall time and output tokens/s for the whole test set, plus the
    number of steps each engine needed and the seam's share of the Rust path.

Each backend runs in its own process on purpose: the radix prefix cache is part
of an engine, so a second backend in the same process would start warm and the
two numbers would not be comparable.

    .venv/bin/python benchmark/bench_gsm8k.py --backend python
    .venv/bin/python benchmark/bench_gsm8k.py --backend rust
    .venv/bin/python benchmark/bench_gsm8k.py --compare <python.json> <rust.json>

The data set is the OpenAI grade-school-math ``test.jsonl`` (downloaded into
``benchmark/data/gsm8k/`` on first use); the few-shot exemplars are the first
``--shots`` training examples in order, which is the deterministic variant of
lm-eval's sampler.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import re
import statistics
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "benchmark" / "data" / "gsm8k"
DEFAULT_MODEL = "/home/lzy/models/Qwen3-0.6B"

_DATA_URL = (
  "https://raw.githubusercontent.com/openai/grade-school-math/master/"
  "grade_school_math/data/{split}.jsonl"
)

# The final answer line the exemplars and the gold annotation use.
_ANSWER_RE = re.compile(r"####\s*(-?(?:\d[\d,]*)(?:\.\d+)?)")

# Defaults; the CLI can override every one of them.
DEFAULTS = dict(
  shots=5,
  max_new=256,
  page_size=16,
  max_seqs=16,
  max_context_len=4096,
  gpu_util=0.9,
  max_total_tokens=None,
)


# ------------------------------------------------------------------- data --


def ensure_split(split: str, data_dir: Path) -> Path:
  """Return the path of one GSM8K split, downloading it once if needed."""
  path = Path(data_dir) / f"{split}.jsonl"
  if not path.exists():
    path.parent.mkdir(parents=True, exist_ok=True)
    url = _DATA_URL.format(split=split)
    print(f"[data] downloading {url}")
    with urllib.request.urlopen(url) as response:
      path.write_bytes(response.read())
  return path


def load_split(split: str, data_dir: Path) -> List[Dict[str, str]]:
  path = ensure_split(split, data_dir)
  rows = []
  with path.open() as handle:
    for line in handle:
      line = line.strip()
      if line:
        rows.append(json.loads(line))
  return rows


def normalize_number(text: str) -> str:
  """Compare answers the way lm-eval does: drop thousands separators."""
  text = text.replace(",", "").strip().removesuffix(".")
  return text.removesuffix(".0")


def extract_answer(text: str, which: str = "last") -> Optional[str]:
  """The ``#### N`` answer in ``text``; ``which`` picks first or last match."""
  matches = _ANSWER_RE.findall(text)
  if not matches:
    return None
  return normalize_number(matches[-1] if which == "last" else matches[0])


def parse_gold(answer: str) -> Optional[str]:
  return extract_answer(answer, which="last")


def build_prompt(question: str, few_shot: Sequence[Dict[str, str]]) -> str:
  """lm-eval's gsm8k prompt: ``Question: ...\\nAnswer: <cot>`` pairs, blank-line separated."""
  blocks = [f"Question: {row['question']}\nAnswer: {row['answer']}" for row in few_shot]
  blocks.append(f"Question: {question}\nAnswer:")
  return "\n\n".join(blocks)


# ------------------------------------------------------------------ engine --


def build_engine(args):
  if args.backend == "python":
    from benchmark.python_reference import load_python_engine

    LLMEngine = load_python_engine()
  else:
    from miniinfer.engine.llm_engine import LLMEngine

  import torch

  return LLMEngine(
    model=args.model,
    dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float16,
    enable_overlap=args.enable_overlap if args.backend == "python" else args.in_flight_depth > 0,
    overlap_depth=args.in_flight_depth,
    max_extend_len=args.prefill_budget,
    enforce_eager=not args.cuda_graph,
    gpu_memory_utilization=args.gpu_util,
    max_total_tokens=args.max_total_tokens,
    max_num_seqs=args.max_seqs,
    max_context_len=args.max_context_len,
    page_size=args.page_size,
    use_chat_template=False,
    debug=False,
  )


def warmup(engine, backend: str, args) -> None:
  """Initialize kernels and the CUDA context on prompts that are not scored."""
  if args.warmup <= 0:
    return
  prompts = [
    engine.prompt_tokenizer.encode_one(f"Question: {1 + index} + {2 + index}?\nAnswer:")
    for index in range(args.warmup)
  ]
  if backend == "python":
    from miniinfer.utils.sampling_params import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
    engine.generate(prompts, params, use_tqdm=False)
  else:
    from miniinfer.utils.sampling_params import SamplingParams

    engine.generate(
      prompts, SamplingParams(temperature=0, max_tokens=4, ignore_eos=True), use_tqdm=False
    )
  import torch

  torch.cuda.synchronize()


# ---------------------------------------------------------------- backends --


def run_python(
  engine, prompt_ids: List[List[int]], args
) -> Tuple[List[List[int]], float, Dict[str, Any]]:
  import torch

  from miniinfer.utils.sampling_params import SamplingParams

  params = SamplingParams(temperature=0.0, max_tokens=args.max_new, ignore_eos=True)
  steps = {"count": 0}
  original = engine.step_overlap

  def counted_step():
    steps["count"] += 1
    return original()

  engine.step_overlap = counted_step
  try:
    torch.cuda.synchronize()
    start = time.perf_counter()
    wave = args.submission_wave or len(prompt_ids)
    raw = []
    for offset in range(0, len(prompt_ids), wave):
      raw.extend(
        engine.generate(
          [list(p) for p in prompt_ids[offset : offset + wave]], params, use_tqdm=False
        )
      )
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
  finally:
    engine.step_overlap = original

  completions = [list(row["token_ids"]) for row in raw]
  return completions, wall, {"steps": steps["count"]}


def run_rust(
  engine, prompt_ids: List[List[int]], args
) -> Tuple[List[List[int]], float, Dict[str, Any]]:
  import torch

  import miniinfer.engine.rust_control_plane as control_plane

  plane = engine.rust_control_plane

  # Time the packet reader and current native metadata reader independently.
  seam = {"packet_s": 0.0, "metadata_s": 0.0}
  original_packet, original_metadata = control_plane.Packet, control_plane.NativeMetadata

  def timed_packet(buffer):
    start = time.perf_counter()
    packet = original_packet(buffer)
    seam["packet_s"] += time.perf_counter() - start
    return packet

  def timed_metadata(*args, **kwargs):
    start = time.perf_counter()
    batch = original_metadata(*args, **kwargs)
    seam["metadata_s"] += time.perf_counter() - start
    return batch

  control_plane.Packet, control_plane.NativeMetadata = timed_packet, timed_metadata

  stats = {
    "steps": 0,
    "rows": 0,
    "prefill_rows": 0,
    "decode_rows": 0,
    "extend_tokens": 0,
    "commit_s": 0.0,
    "forward_s": 0.0,
    "sample_s": 0.0,
  }
  original_commit = plane._commit
  original_forward, original_sample = plane.runner.forward, plane.runner.sample

  def timed_forward(forward_batch):
    start = time.perf_counter()
    output = original_forward(forward_batch)
    stats["forward_s"] += time.perf_counter() - start
    return output

  def timed_sample(logits, forward_batch, **kwargs):
    start = time.perf_counter()
    sampled = original_sample(logits, forward_batch, **kwargs)
    stats["sample_s"] += time.perf_counter() - start
    return sampled

  def counted_commit(inflight):
    start = time.perf_counter()
    step = original_commit(inflight)
    # How long the driver had to wait for a batch's tokens: with overlap this
    # should be a fraction of the wall time, because the wait happens while the
    # next batch is already executing.
    stats["commit_s"] += time.perf_counter() - start
    stats["steps"] += 1
    stats["rows"] += step.packet.batch_size
    for row in step.packet.rows:
      if row.is_decode:
        stats["decode_rows"] += 1
      else:
        stats["prefill_rows"] += 1
        stats["extend_tokens"] += row.extend_len
    return step

  plane._commit = counted_commit
  plane.runner.forward = timed_forward
  plane.runner.sample = timed_sample
  try:
    torch.cuda.synchronize()
    start = time.perf_counter()
    from miniinfer.utils.sampling_params import SamplingParams

    wave = args.submission_wave or len(prompt_ids)
    raw = []
    for offset in range(0, len(prompt_ids), wave):
      raw.extend(
        engine.generate(
          [list(p) for p in prompt_ids[offset : offset + wave]],
          SamplingParams(temperature=0, max_tokens=args.max_new, ignore_eos=True),
          use_tqdm=False,
        )
      )
    completions = [list(row["token_ids"]) for row in raw]
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
  finally:
    control_plane.Packet, control_plane.NativeMetadata = original_packet, original_metadata
    plane.runner.forward = original_forward
    plane.runner.sample = original_sample
    plane._commit = original_commit

  stats["seam_packet_s"] = seam["packet_s"]
  stats["seam_metadata_s"] = seam["metadata_s"]
  return completions, wall, stats


# ------------------------------------------------------------------ report --


def _percentile(samples: List[float], fraction: float) -> float:
  ordered = sorted(samples)
  index = max(0, min(len(ordered) - 1, int(len(ordered) * fraction + 0.999) - 1))
  return ordered[index]


def score(questions, golds, completions, decode) -> Dict[str, Any]:
  rows = []
  for index, (question, gold, tokens) in enumerate(zip(questions, golds, completions)):
    text = decode(tokens)
    predicted = extract_answer(text, which="first")
    trailing = extract_answer(text, which="last")
    rows.append(
      {
        "index": index,
        "gold": gold,
        "predicted": predicted,
        "trailing": trailing,
        "correct": predicted is not None and predicted == gold,
        "trailing_correct": trailing is not None and trailing == gold,
        "tokens": list(tokens),
        "text": text,
      }
    )
  total = len(rows)
  return {
    "questions": total,
    "correct": sum(row["correct"] for row in rows),
    "accuracy": sum(row["correct"] for row in rows) / max(total, 1),
    "trailing_accuracy": sum(row["trailing_correct"] for row in rows) / max(total, 1),
    "unparsed": sum(row["predicted"] is None for row in rows),
    "rows": rows,
  }


def describe_run(config: Dict[str, Any], metrics: Dict[str, Any]) -> str:
  out_tokens = metrics["output_tokens"]
  wall = metrics["wall_s"]
  lines = [
    (
      f"backend={config['backend']} questions={metrics['questions']} "
      f"shots={config['shots']} page={config['page_size']} max_seqs={config['max_seqs']} "
      f"max_new={config['max_new']}"
    ),
    (
      f"prompt tokens: min={metrics['prompt_tokens_min']} "
      f"median={metrics['prompt_tokens_median']} max={metrics['prompt_tokens_max']}"
    ),
    (
      f"wall={wall:8.1f} s  steps={metrics['steps']}  "
      f"output tokens={out_tokens}  {out_tokens / wall:8.1f} tok/s  "
      f"(prompt+output {metrics['total_tokens'] / wall:8.1f} tok/s)"
    ),
    (
      f"accuracy (first #### match)={metrics['accuracy']:.4f} "
      f"({metrics['correct']}/{metrics['questions']})  "
      f"last-match={metrics['trailing_accuracy']:.4f}  unparsed={metrics['unparsed']}"
    ),
  ]
  if "seam_packet_s" in metrics:
    seam = metrics["seam_packet_s"] + metrics["seam_metadata_s"]
    lines.append(
      f"steps: {metrics['steps']} (prefill rows={metrics['prefill_rows']}, "
      f"decode rows={metrics['decode_rows']}), mean rows/step="
      f"{metrics['rows'] / max(metrics['steps'], 1):.2f}"
    )
    lines.append(
      f"seam: packet={metrics['seam_packet_s'] * 1e3:.2f} ms "
      f"metadata={metrics['seam_metadata_s'] * 1e3:.2f} ms "
      f"total={seam * 1e3:.2f} ms ({seam / max(wall, 1e-9) * 100:.2f}% of wall)"
    )
    lines.append(
      f"commit wait={metrics['commit_s']:.2f} s "
      f"({metrics['commit_s'] / max(wall, 1e-9) * 100:.1f}% of wall, "
      f"{metrics['commit_s'] / max(metrics['steps'], 1) * 1e3:.2f} ms/step)"
    )
    lines.append(
      f"model: forward={metrics['forward_s']:.2f} s "
      f"({metrics['forward_s'] / max(wall, 1e-9) * 100:.1f}% of wall), "
      f"sample={metrics['sample_s']:.2f} s "
      f"({metrics['sample_s'] / max(wall, 1e-9) * 100:.1f}% of wall)"
    )
  return "\n".join(lines)


def run(args) -> None:
  import torch

  questions = load_split("test", Path(args.data_dir))
  if args.limit > 0:
    questions = questions[: args.limit]
  few_shot = load_split("train", Path(args.data_dir))[: args.shots] if args.shots else []
  prompts = [build_prompt(row["question"], few_shot) for row in questions]
  golds = [parse_gold(row["answer"]) for row in questions]

  engine = build_engine(args)
  try:
    # Tokenize with the engine's own path so both backends see identical ids.
    prompt_ids = engine.prompt_tokenizer.encode_batch(prompts)
    lengths = [len(ids) for ids in prompt_ids]
    if max(lengths) + args.max_new >= args.max_context_len:
      raise SystemExit(
        f"prompt+max_new of {max(lengths) + args.max_new} tokens exceeds "
        f"--max-context-len {args.max_context_len}; raise it"
      )

    print(
      f"[data] model={args.model} backend={args.backend} questions={len(questions)} "
      f"shots={args.shots} max_new={args.max_new} page={args.page_size} "
      f"max_seqs={args.max_seqs}"
    )
    print(
      f"[data] prompt tokens: min={min(lengths)} median={int(statistics.median(lengths))} "
      f"max={max(lengths)}"
    )
    manager = engine.kv_cache_mgr
    print(
      f"[engine] KV slots={manager.size} page_size={manager.page_size} "
      f"pages={manager.size // manager.page_size} max_context_len={manager.max_context_len}"
    )

    warmup(engine, args.backend, args)

    if args.backend == "python":
      completions, wall, stats = run_python(engine, prompt_ids, args)
    else:
      completions, wall, stats = run_rust(engine, prompt_ids, args)

    def decode(tokens: List[int]) -> str:
      return engine.tokenizer.decode(list(tokens), skip_special_tokens=False)

    scored = score(questions, golds, completions, decode)
    output_tokens = sum(len(tokens) for tokens in completions)
    total_tokens = output_tokens + sum(lengths)
    metrics = {
      "questions": scored["questions"],
      "correct": scored["correct"],
      "accuracy": scored["accuracy"],
      "trailing_accuracy": scored["trailing_accuracy"],
      "unparsed": scored["unparsed"],
      "wall_s": wall,
      "output_tokens": output_tokens,
      "total_tokens": total_tokens,
      "prompt_tokens_min": min(lengths),
      "prompt_tokens_median": int(statistics.median(lengths)),
      "prompt_tokens_max": max(lengths),
      **stats,
    }
    config = {
      "model": args.model,
      "backend": args.backend,
      "shots": args.shots,
      "max_new": args.max_new,
      "page_size": args.page_size,
      "max_seqs": args.max_seqs,
      "max_context_len": args.max_context_len,
      "gpu_memory_utilization": args.gpu_util,
      "max_total_tokens": args.max_total_tokens,
      "enable_overlap": args.enable_overlap,
      "cuda_graph": args.cuda_graph,
      "in_flight_depth": args.in_flight_depth,
      "gpu": torch.cuda.get_device_name(0),
      "torch": torch.__version__,
    }
    print(f"[run]\n{describe_run(config, metrics)}")

    payload = {"config": config, "metrics": metrics, "questions": scored["rows"]}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=1))
    print(f"[out] wrote {output} ({output.stat().st_size / 1e6:.1f} MB)")
  finally:
    engine.stop()


# ----------------------------------------------------------------- compare --


def compare(paths: Sequence[Path]) -> None:
  if len(paths) != 2:
    raise SystemExit("--compare needs exactly two result files")
  left, right = (json.loads(Path(path).read_text()) for path in paths)
  names = [Path(path).stem for path in paths]

  print(f"{'':30s} {names[0]:>22s} {names[1]:>22s}")
  for key in ("accuracy", "trailing_accuracy", "unparsed"):
    print(f"{key:30s} {left['metrics'][key]:>22} {right['metrics'][key]:>22}")
  for key in ("questions", "wall_s", "steps", "output_tokens"):
    print(f"{key:30s} {left['metrics'][key]:>22} {right['metrics'][key]:>22}")
  for name, payload in zip(names, (left, right)):
    wall = payload["metrics"]["wall_s"]
    tokens = payload["metrics"]["output_tokens"]
    print(f"{name + ' output tok/s':30s} {tokens / wall:>22.1f}")

  left_rows, right_rows = left["questions"], right["questions"]
  if [row["index"] for row in left_rows] != [row["index"] for row in right_rows]:
    raise SystemExit("the two result files do not cover the same questions")
  same_tokens = sum(row["tokens"] == other["tokens"] for row, other in zip(left_rows, right_rows))
  same_answers = sum(
    row["predicted"] == other["predicted"] for row, other in zip(left_rows, right_rows)
  )
  same_correct = sum(
    row["correct"] == other["correct"] for row, other in zip(left_rows, right_rows)
  )
  total = len(left_rows)
  print(
    f"{'identical token streams':30s} {same_tokens:>22} / {total} "
    f"({same_tokens / max(total, 1):.4f})"
  )
  print(
    f"{'identical final answers':30s} {same_answers:>22} / {total} "
    f"({same_answers / max(total, 1):.4f})"
  )
  print(f"{'identical correctness':30s} {same_correct:>22} / {total}")

  disagreements = [
    (row, other) for row, other in zip(left_rows, right_rows) if row["tokens"] != other["tokens"]
  ]
  if disagreements:
    print(f"\nfirst {min(10, len(disagreements))} token-level disagreements:")
    for row, other in disagreements[:10]:
      print(
        f"  #{row['index']:4d} gold={row['gold']!r:>8s} "
        f"{names[0]}={row['predicted']!r} {names[1]}={other['predicted']!r} "
        f"(tokens {len(row['tokens'])} vs {len(other['tokens'])})"
      )


# ---------------------------------------------------------------- selftest --


def selftest() -> None:
  assert extract_answer("work\n#### 1,200") == "1200"
  assert extract_answer("#### -3.5\n") == "-3.5"
  assert extract_answer("#### 18\n#### 19") == "19"
  assert extract_answer("#### 18\n#### 19", which="first") == "18"
  assert extract_answer("no answer here") is None
  assert parse_gold("steps... #### 42") == "42"
  prompt = build_prompt(
    "What is 1+1?",
    [{"question": "What is 2+2?", "answer": "2+2=4. #### 4"}],
  )
  assert prompt == (
    "Question: What is 2+2?\nAnswer: 2+2=4. #### 4\n\nQuestion: What is 1+1?\nAnswer:"
  )
  print("selftest ok")


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument("--backend", choices=("python", "rust"), default="rust")
  parser.add_argument("--model", default=DEFAULT_MODEL)
  parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
  parser.add_argument("--limit", type=int, default=0, help="0 runs the whole test set")
  parser.add_argument("--shots", type=int, default=DEFAULTS["shots"])
  parser.add_argument("--max-new", type=int, default=DEFAULTS["max_new"])
  parser.add_argument("--page-size", type=int, default=DEFAULTS["page_size"])
  parser.add_argument("--max-seqs", type=int, default=DEFAULTS["max_seqs"])
  parser.add_argument(
    "--submission-wave",
    type=int,
    default=0,
    help="Requests per submission wave; 0 queues the entire set",
  )
  parser.add_argument("--max-context-len", type=int, default=DEFAULTS["max_context_len"])
  parser.add_argument("--gpu-util", type=float, default=DEFAULTS["gpu_util"])
  parser.add_argument(
    "--max-total-tokens",
    type=int,
    default=DEFAULTS["max_total_tokens"],
    help="显式 KV cache 容量（token 数），覆盖按剩余显存的自动估算（WSL2 上探测可能过悲观）",
  )
  parser.add_argument(
    "--dtype",
    choices=("fp16", "bf16"),
    default="fp16",
    help="激活/权重精度（默认 fp16，与既有数字一致）。bf16 在 0.6B 上明显更稳。",
  )
  parser.add_argument(
    "--prefill-budget",
    type=int,
    default=8192,
    help="rust backend: token budget for admitting prefills, mirrors max_extend_len",
  )
  parser.add_argument(
    "--in-flight-depth",
    type=int,
    default=1,
    help="rust backend: batches executing while the next one is prepared (0 = strictly synchronous)",
  )
  parser.add_argument("--warmup", type=int, default=2)
  parser.add_argument("--enable-overlap", action="store_true", help="both backends")
  parser.add_argument("--cuda-graph", action="store_true", help="both backends")
  parser.add_argument("--output", default="benchmark/results/gsm8k_{backend}.json")
  parser.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))
  parser.add_argument("--selftest", action="store_true")
  args = parser.parse_args()

  if args.selftest:
    selftest()
    return
  if args.compare:
    compare(args.compare)
    return
  args.output = args.output.format(backend=args.backend)
  run(args)


if __name__ == "__main__":
  main()
