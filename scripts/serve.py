#!/usr/bin/env python3
"""One-click MiniInfer OpenAI-compatible HTTP/SSE + Chat UI server."""

from __future__ import annotations

import argparse
import os
import signal
from pathlib import Path
from typing import Any, Literal

from miniinfer.engine.llm_engine import LLMEngine
from miniinfer.server.cpp_http_server import OpenAIServer
from miniinfer.utils.logger import get_logger
from miniinfer.utils.sampling_params import SamplingParams

logger = get_logger(__name__)


def main() -> None:
  ap = argparse.ArgumentParser(description="MiniInfer HTTP/SSE + Chat Web UI server")
  ap.add_argument(
    "--model", default=os.environ.get("MINIINFER_MODEL", "/home/lzy/models/Qwen3-0.6B")
  )
  ap.add_argument("--served-model-name", default=None)
  ap.add_argument("--host", default="0.0.0.0")
  ap.add_argument("--port", type=int, default=8000)
  ap.add_argument("--workers", type=int, default=4, help="epoll SO_REUSEPORT worker threads")
  ap.add_argument("--max-num-seqs", type=int, default=64)
  ap.add_argument("--max-context-len", type=int, default=2048)
  ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
  ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16"])
  ap.add_argument("--no-prefix-cache", action="store_true")
  ap.add_argument("--no-overlap", action="store_true")
  ap.add_argument(
    "--eager", action="store_true", help="Disable both decode and piecewise CUDA Graphs"
  )
  args = ap.parse_args()

  model_name = args.served_model_name or Path(args.model).name
  import torch as _torch

  dtype_map = {"float16": _torch.float16, "bfloat16": _torch.bfloat16}
  engine_kwargs = dict(
    model=args.model,
    enforce_eager=args.eager,
    enable_prefix_cache=not args.no_prefix_cache,
    enable_overlap=not args.no_overlap,
    max_num_seqs=args.max_num_seqs,
    max_context_len=args.max_context_len,
    gpu_memory_utilization=args.gpu_memory_utilization,
    page_size=16,
    use_chat_template=False,
  )
  if args.dtype in dtype_map:
    engine_kwargs["dtype"] = dtype_map[args.dtype]
  else:
    try:
      from transformers import AutoConfig

      hf_cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
      text_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg
      raw_dtype = getattr(text_cfg, "dtype", None) or getattr(text_cfg, "torch_dtype", None)
      if raw_dtype in (_torch.bfloat16, "bfloat16") and _torch.cuda.is_bf16_supported():
        engine_kwargs["dtype"] = _torch.bfloat16
      elif raw_dtype in (_torch.float16, "float16"):
        engine_kwargs["dtype"] = _torch.float16
    except Exception:  # noqa: BLE001
      pass
  engine = LLMEngine(**engine_kwargs)

  # Run one dummy prefill+decode request so FlashInfer's prefill kernel JIT finishes
  # during startup instead of adding ~20s to the first user request's TTFT.
  logger.info("Running warmup request to JIT prefill kernel")
  engine.add_request("warmup", SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True))
  while not engine.is_finished():
    engine.step_overlap()

  srv = OpenAIServer(engine, model_name=model_name)
  repo_root = Path(__file__).resolve().parents[1]
  ui_path = next(
    (
      p
      for p in (repo_root / "chat_ui.html", repo_root / "miniinfer" / "server" / "chat_ui.html")
      if p.is_file()
    ),
    None,
  )
  if ui_path is not None:
    srv.set_index_html(ui_path.read_text(encoding="utf-8"))

  port = srv.start(args.host, args.port, num_workers=args.workers)
  bcg_runner = getattr(engine.model_runner, "breakable_graph_runner", None)
  bcg_on = bool(bcg_runner and bcg_runner.is_available())
  logger.info(
    f"MiniInfer server ready (TCP {args.host}:{port}), Model {model_name} (backend={engine.execution_backend}, overlap={not args.no_overlap}, decode_cg={not args.eager}, breakable_cg={bcg_on})",
  )

  stop = False

  def _on_sig(_sig, _frame) -> None:
    nonlocal stop
    stop = True

  signal.signal(signal.SIGINT, _on_sig)
  signal.signal(signal.SIGTERM, _on_sig)

  try:
    while not stop:
      srv.serve_once(wait_ms=10)
  finally:
    srv.stop()


if __name__ == "__main__":
  main()
