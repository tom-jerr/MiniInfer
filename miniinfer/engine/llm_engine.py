"""LLMEngine - C++20 control plane + TokenSpeed-style CacheArena data plane."""

from __future__ import annotations

import atexit
import gc
import queue
import threading
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from miniinfer.config.engine.config import EngineConfig, resolve_kv_cache_dtype
from miniinfer.config.model.qwen3_5 import Qwen35Config
from miniinfer.kvcache.cache_arena import (
  CacheArena,
  CacheGroupSpec,
  CacheMemoryPlan,
  bind_cache_groups,
)
from miniinfer.layers.linear import clear_quant_weight_cache
from miniinfer.scheduler.scheduler_batch import ForwardBatch, Req
from miniinfer.utils import get_logger
from miniinfer.utils.memory_utils import get_available_gpu_memory
from miniinfer.utils.profiler_utils import profile_methods, stage

from ..utils.request_validation import validate_request
from ..utils.sampling_params import SamplingParams
from .cpp_control_plane import CppControlPlane, load_native
from .detokenizer import IncrementalDecoder
from .incremental_batch_tokenizer import IncrementalBatchTokenizer
from .model_runner import ModelRunner

logger = get_logger(__name__)


@dataclass
class RequestOutput:
  request_id: int
  delta_text: str
  full_text: str
  token_id: Optional[int]
  output_token_ids: List[int]
  finished: bool
  finish_reason: Optional[str] = None


@dataclass
class StepOutput:
  outputs: List[RequestOutput]
  num_prefill_tokens: int = 0
  num_decode_tokens: int = 0
  prefill_prefix_lens: Dict[int, int] = field(default_factory=dict)
  prefill_cold_ids: frozenset = frozenset()
  prefill_extend_lens: Dict[int, int] = field(default_factory=dict)
  prefill_page_hit_lens: Dict[int, int] = field(default_factory=dict)

  @property
  def has_output(self) -> bool:
    return len(self.outputs) > 0


@profile_methods("LLMEngine")
class LLMEngine:
  """Single-process LLM engine: C++20 Scheduler + TokenSpeed-style CacheArena."""

  def __init__(self, model: str, **kwargs):
    config_fields = {f.name for f in fields(EngineConfig)}
    config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
    self.config = EngineConfig(model, **config_kwargs)

    self.use_chat_template = kwargs.get("use_chat_template", "auto")
    self.system_prompt = kwargs.get("system_prompt", "You are a helpful assistant.")
    self.debug = bool(kwargs.get("debug", True))
    self.vocab_mask_fn = kwargs.get("vocab_mask_fn", None)
    self._started = False
    self._streaming = False

    load_native()
    self.execution_backend = "cpp"
    self._req_by_id: Dict[int, Req] = {}
    self._next_req_id = 0
    self._init_engine()
    atexit.register(self.stop)

  def _build_cache_group_specs(self, kv_dtype: torch.dtype) -> list[CacheGroupSpec]:
    mcfg = self.model_runner.model_config
    page_size = int(self.config.page_size)
    if isinstance(mcfg, Qwen35Config):
      full_ids = tuple(i for i, t in enumerate(mcfg.layer_types) if t == "full_attention")
      lin_ids = tuple(i for i, t in enumerate(mcfg.layer_types) if t == "linear_attention")
      key_dim = mcfg.linear_num_key_heads * mcfg.linear_key_head_dim
      val_dim = mcfg.linear_num_value_heads * mcfg.linear_value_head_dim
      return [
        CacheGroupSpec(
          group_id="full_kv",
          family="history",
          retention="full_history",
          layer_ids=full_ids,
          rows_per_page=page_size,
          num_kv_heads=mcfg.num_key_value_heads,
          head_dim=mcfg.head_dim,
          kv_dtype=kv_dtype,
        ),
        CacheGroupSpec(
          group_id="gdn_state",
          family="state",
          retention="full_history",
          layer_ids=lin_ids,
          checkpoint_granularity=page_size,
          num_value_heads=mcfg.linear_num_value_heads,
          key_head_dim=mcfg.linear_key_head_dim,
          value_head_dim=mcfg.linear_value_head_dim,
          conv_dim=key_dim * 2 + val_dim,
          conv_kernel=mcfg.linear_conv_kernel_dim,
          recurrent_dtype=torch.float32,
          conv_dtype=self.config.dtype,
        ),
      ]

    num_layers = int(
      getattr(mcfg, "num_hidden_layers", self.config.text_hf_config.num_hidden_layers)
    )
    num_kv_heads = int(
      getattr(mcfg, "num_key_value_heads", self.config.text_hf_config.num_key_value_heads)
    )
    head_dim = int(
      getattr(
        mcfg,
        "head_dim",
        self.config.text_hf_config.hidden_size // self.config.text_hf_config.num_attention_heads,
      )
    )
    return [
      CacheGroupSpec(
        group_id="full_kv",
        family="history",
        retention="full_history",
        layer_ids=tuple(range(num_layers)),
        rows_per_page=page_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        kv_dtype=kv_dtype,
      )
    ]

  def _init_engine(self) -> None:
    cfg = self.config
    logger.info("Step 1: Loading model...")
    with stage("stage::LLMEngine.init.model_runner"):
      self.model_runner = ModelRunner(
        config=cfg,
        kv_cache_mgr=None,
        attn_backend=cfg.attention_backend,
      )

    logger.info("Step 2: Planning unified uint8 CacheArena...")
    kv_dtype = resolve_kv_cache_dtype(getattr(cfg, "kv_cache_dtype", "auto"), cfg.dtype)
    specs = self._build_cache_group_specs(kv_dtype)
    if cfg.max_total_tokens is not None:
      num_pages = max(2, int(cfg.max_total_tokens) // cfg.page_size)
      arena_bytes = num_pages * max(s.block_bytes() for s in specs)
    else:
      avail = get_available_gpu_memory(
        gpu_memory_utilization=float(cfg.gpu_memory_utilization), log=logger
      )
      if avail <= 0:
        raise RuntimeError(
          f"no GPU memory left for CacheArena: gpu_memory_utilization={cfg.gpu_memory_utilization:.2f} "
          f"leaves {avail} bytes after resident allocations"
        )
      arena_bytes = int(avail * 0.80)

    plan = CacheMemoryPlan.from_specs(specs, arena_bytes)
    self.cache_arena = CacheArena(plan, device="cuda")
    self.kv_cache_mgr = self.cache_arena
    self.max_total_tokens = self.cache_arena.size
    bind_cache_groups(self.model_runner.model, self.cache_arena)
    logger.info(
      "CacheArena ready: %.2f MiB, %d LCM parents (lcm=%d B), groups=%s",
      plan.total_bytes / (1024 * 1024),
      plan.num_lcm_blocks,
      plan.lcm_block_bytes,
      [(g.spec.group_id, g.spec.family, f"pack={g.slots_per_parent}") for g in plan.groups],
    )

    logger.info("Step 3: Initializing FlashInfer backend...")
    self.model_runner.set_kv_cache_mgr(self.cache_arena)

    self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, use_fast=True, trust_remote_code=True)
    self.prompt_tokenizer = IncrementalBatchTokenizer(
      self.tokenizer,
      use_chat_template=self.use_chat_template,
      model_name=str(cfg.model),
      system_prompt=self.system_prompt,
    )
    self.detokenizer = IncrementalDecoder(tokenizer=self.tokenizer, skip_special_tokens=True)
    cfg.eos = self.tokenizer.eos_token_id

    if not cfg.enforce_eager:
      max_bs = cfg.cuda_graph_max_bs if cfg.cuda_graph_max_bs > 0 else cfg.max_num_seqs
      max_bs = min(max_bs, cfg.max_num_seqs)
      self.model_runner.init_cuda_graph(max_batch_size=max_bs, max_context_len=cfg.max_context_len)

    self.control_plane = CppControlPlane(
      self.model_runner,
      max_running=cfg.max_num_seqs,
      token_budget=cfg.max_extend_len,
      num_pages=plan.num_lcm_blocks + 1,
      page_size=cfg.page_size,
      enable_prefix_cache=cfg.enable_prefix_cache,
      overlap_depth=cfg.overlap_depth if cfg.enable_overlap else 0,
      vocab_mask_fn=self._build_vocab_mask if self.vocab_mask_fn is not None else None,
      cache_arena=self.cache_arena,
    )
    self._pending_requests: queue.Queue = queue.Queue()
    self._request_lock = threading.Lock()
    self._closing = False
    self._started = True

  def _build_vocab_mask(self, forward_batch: ForwardBatch) -> Optional[torch.Tensor]:
    fn = getattr(self, "vocab_mask_fn", None)
    if fn is None:
      return None
    mask = fn(forward_batch)
    if mask is None:
      return None
    if not isinstance(mask, torch.Tensor):
      mask = torch.as_tensor(mask)
    return mask.to(torch.bool)

  def _next_id(self) -> int:
    self._next_req_id += 1
    return self._next_req_id

  def _register_request(
    self, req: Req, *, namespace_id: int = 0, sched_rank: Optional[int] = None
  ) -> int:
    if not req.origin_input_ids:
      raise ValueError("a prompt must have at least one token")
    self.control_plane.submit(req, namespace_id=namespace_id, sched_rank=sched_rank)
    self._req_by_id[req.req_id] = req
    return req.req_id

  def set_namespace_meta(
    self,
    namespace_id: int,
    *,
    tier: int = 1,
    lossy_depth: int = 0,
    keep_value: float = 0.0,
    retain_until_ns: int = 0,
  ) -> None:
    self.control_plane.set_namespace_meta(
      namespace_id,
      tier=tier,
      lossy_depth=lossy_depth,
      keep_value=keep_value,
      retain_until_ns=retain_until_ns,
    )

  def add_request(
    self,
    prompt: str | List[int],
    sampling_params: Optional[SamplingParams] = None,
    *,
    namespace_id: int = 0,
    sched_rank: Optional[int] = None,
  ) -> int:
    sp = sampling_params or SamplingParams()
    if isinstance(prompt, str):
      input_ids = self.prompt_tokenizer.encode_one(prompt)
    else:
      input_ids = [int(t) for t in prompt]
    validate_request(input_ids, sp, self.config.max_context_len)
    req = Req(input_ids, sp)
    with self._request_lock:
      if self._closing:
        raise RuntimeError("engine is closing")
      self._pending_requests.put((req, int(namespace_id), sched_rank))
    return req.req_id

  def add_requests(self, prompts, sampling_params=None, *, namespace_id: int = 0) -> List[int]:
    prompts_list, params_list = self._normalize(prompts, sampling_params)
    return [
      self.add_request(p, sp, namespace_id=namespace_id) for p, sp in zip(prompts_list, params_list)
    ]

  def _normalize(self, prompts, sampling_params):
    if isinstance(prompts, str) or (
      isinstance(prompts, list) and prompts and isinstance(prompts[0], int)
    ):
      prompts = [prompts]
    if sampling_params is None:
      params = [SamplingParams() for _ in prompts]
    elif isinstance(sampling_params, SamplingParams):
      params = [sampling_params for _ in prompts]
    else:
      params = list(sampling_params)
    return list(prompts), params

  def cancel_request(self, request_id: int) -> None:
    self.control_plane.cancel(int(request_id))
    req = self._req_by_id.get(int(request_id))
    if req is not None and not req.finished:
      req.finished = True
      req.finished_reason = "cancelled"

  def _recv_requests(self) -> int:
    count = 0
    while True:
      try:
        req, ns_id, sched_rank = self._pending_requests.get_nowait()
      except queue.Empty:
        return count
      if not req.finished:
        self._register_request(req, namespace_id=ns_id, sched_rank=sched_rank)
        count += 1

  def _cpp_step(self, overlap: bool) -> StepOutput:
    self._recv_requests()
    result = self.control_plane.advance(overlap=overlap)
    if result is None:
      return StepOutput(outputs=[])
    outputs: List[RequestOutput] = []
    for client, token in result.tokens.items():
      req = self._req_by_id[client]
      finished = client in result.finished
      reason = None
      if finished:
        reason = "eos" if not req.ignore_eos and token == self.config.eos else "max_tokens"
        req.finished, req.finished_reason = True, reason
      delta, full = "", ""
      if self._streaming:
        delta, _, full = self.detokenizer.decode_batch(
          [client],
          [token],
          eos_token_id=-1 if req.ignore_eos else self.config.eos,
          return_full_text=True,
        )[0]
        if finished:
          delta += self.detokenizer.flush(client)
          self.detokenizer.cleanup(client)
      outputs.append(
        RequestOutput(
          request_id=client,
          delta_text=delta,
          full_text=full,
          token_id=token,
          output_token_ids=list(req.output_ids),
          finished=finished,
          finish_reason=reason,
        )
      )
    for client in result.finished:
      if client in result.tokens:
        continue
      req = self._req_by_id[client]
      req.finished, req.finished_reason = True, "prefill"
      outputs.append(
        RequestOutput(
          request_id=client,
          delta_text="",
          full_text="",
          token_id=None,
          output_token_ids=list(req.output_ids),
          finished=True,
          finish_reason="prefill",
        )
      )
    return StepOutput(
      outputs=outputs,
      num_prefill_tokens=result.num_prefill_tokens,
      num_decode_tokens=result.num_decode_tokens,
      prefill_prefix_lens=result.prefill_prefix_lens,
      prefill_extend_lens=result.prefill_extend_lens,
      prefill_cold_ids=frozenset(result.prefill_cold_ids),
      prefill_page_hit_lens=dict(result.prefill_prefix_lens),
    )

  def step(self) -> StepOutput:
    return self._cpp_step(False)

  def step_overlap(self) -> StepOutput:
    return self._cpp_step(self.config.enable_overlap)

  def is_finished(self) -> bool:
    return self._pending_requests.empty() and self.control_plane.idle()

  def generate(self, prompts, sampling_params=None, use_tqdm: bool = True) -> List[Dict[str, Any]]:
    self.start()
    prompts_list, params_list = self._normalize(prompts, sampling_params)
    ids = self.add_requests(prompts_list, params_list)
    results: Dict[int, Dict[str, Any]] = {}
    bar = tqdm(total=len(ids), desc="Generating") if use_tqdm else None
    try:
      while not self.is_finished():
        for out in self.step_overlap().outputs:
          if out.finished:
            text = self.tokenizer.decode(out.output_token_ids, skip_special_tokens=True)
            results[out.request_id] = {
              "text": text,
              "token_ids": out.output_token_ids,
              "finish_reason": out.finish_reason,
            }
            if bar:
              bar.update(1)
    finally:
      if bar:
        bar.close()
    return [results[rid] for rid in ids]

  def stream_generate(self, prompts, sampling_params=None):
    self.start()
    prompts_list, params_list = self._normalize(prompts, sampling_params)
    self.add_requests(prompts_list, params_list)
    self._streaming = True
    try:
      while not self.is_finished():
        yield from self.step_overlap().outputs
    finally:
      self._streaming = False

  def start(self) -> None:
    if not self._started:
      raise RuntimeError("engine was stopped; construct a new LLMEngine")

  def stop(self) -> None:
    if not self._started:
      return
    plane = getattr(self, "control_plane", None)
    with self._request_lock:
      self._closing = True
    if plane is not None:
      plane.close()
    self.control_plane = None
    self.model_runner = None
    self.kv_cache_mgr = None
    self.cache_arena = None
    clear_quant_weight_cache()
    for req in self._req_by_id.values():
      if not req.finished:
        req.finished = True
        req.finished_reason = "cancelled"
    while not self._pending_requests.empty():
      self._pending_requests.get_nowait()
    self._started = False
    atexit.unregister(self.stop)
    del plane
    gc.collect()
    torch.cuda.empty_cache()

  def __enter__(self):
    self.start()
    return self

  def __exit__(self, *_exc):
    self.stop()
