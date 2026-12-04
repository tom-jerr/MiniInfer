"""ModelRunner - loads weights, runs forward passes (eager / CUDA Graph / Breakable CG), and samples."""

from __future__ import annotations

import os
from typing import Any

import torch

from miniinfer.config.engine.config import EngineConfig
from miniinfer.config.model.base import PretrainedConfig
from miniinfer.config.model.qwen2 import Qwen2Config
from miniinfer.config.model.qwen3 import Qwen3Config
from miniinfer.config.model.qwen3_5 import Qwen35Config
from miniinfer.engine.breakable_cuda_graph_runner import BreakableCudaGraphRunner
from miniinfer.engine.cuda_graph_runner import CudaGraphRunner
from miniinfer.layers.attention_backend import FlashInferBackend
from miniinfer.layers.linear import GEMM_BACKEND
from miniinfer.layers.sample import Sampler, SamplingBatchInfo
from miniinfer.loader.weight import load_hf_weight
from miniinfer.models.base import BaseModelOutput
from miniinfer.models.fused_qwen2 import Qwen2ForCausalLM
from miniinfer.models.fused_qwen3 import Qwen3ForCausalLM
from miniinfer.models.fused_qwen3_5 import Qwen35ForCausalLM, load_qwen35_text_state_dict
from miniinfer.scheduler.scheduler_batch import ForwardBatch
from miniinfer.utils import get_logger
from miniinfer.utils.profiler_utils import profile_methods

logger = get_logger(__name__)


@profile_methods("ModelRunner")
class ModelRunner:
  """GPU model executor backed by `CacheArena` and `FlashInferBackend`."""

  def __init__(
    self,
    config: EngineConfig,
    kv_cache_mgr: Any = None,
    rank: int = 0,
    events: list | None = None,
    attn_backend: str = "flashinfer",
  ):
    self.config = config
    self.kv_cache_mgr = kv_cache_mgr
    self.rank = rank
    self.events = events or []
    self.device = "cuda" if torch.cuda.is_available() else "cpu"
    self.attn_backend: FlashInferBackend | None = None
    self._attn_backend_type = attn_backend

    model_type = getattr(config.hf_config, "model_type", "").lower()
    architectures = getattr(config.hf_config, "architectures", []) or []
    if model_type == "qwen3_5" or "Qwen3_5ForConditionalGeneration" in architectures:
      self.model_config: PretrainedConfig = Qwen35Config.from_pretrained(config.model)
      self.model = Qwen35ForCausalLM(self.model_config, device=self.device, precision=config.dtype)
      logger.info("Initialized Qwen35ForCausalLM (TokenSpeed CacheArena hybrid)")
    elif model_type == "qwen3":
      self.model_config = Qwen3Config.from_pretrained(config.model)
      self.model = Qwen3ForCausalLM(self.model_config, device=self.device, precision=config.dtype)
      logger.info("Initialized Qwen3ForCausalLM")
    elif model_type == "qwen2" or "Qwen2" in config.model:
      self.model_config = Qwen2Config.from_pretrained(config.model)
      self.model = Qwen2ForCausalLM(self.model_config, device=self.device, precision=config.dtype)
      logger.info("Initialized Qwen2ForCausalLM")
    else:
      raise ValueError(f"Unsupported model_type={model_type!r}, architectures={architectures!r}")

    self.sampler = Sampler()
    self.init_load_model()

    self.cuda_graph_runner: CudaGraphRunner | None = None
    self.breakable_graph_runner: BreakableCudaGraphRunner | None = None
    self.is_hybrid = isinstance(self.model_config, Qwen35Config)
    self.use_cuda_graph: bool = not config.enforce_eager

    if kv_cache_mgr is not None:
      self.init_attn_backend(attn_backend)

  def init_load_model(self) -> None:
    if getattr(self.model, "needs_raw_text_weights", False):
      self.state_dicts = load_qwen35_text_state_dict(self.config.model)
    else:
      self.state_dicts = load_hf_weight(self.config.model, self.device)
    self.model.load_weights(self.state_dicts)
    self.model.eval()
    if GEMM_BACKEND in ("int8", "quant") and hasattr(self.model, "quantize_weights"):
      self.model.quantize_weights()
      torch.cuda.empty_cache()
    logger.info("Model loaded on device %s.", self.device)

  def init_attn_backend(self, attn_backend: str | None = None) -> None:
    if self.kv_cache_mgr is None:
      raise RuntimeError("Cannot initialize attn_backend without CacheArena")
    self.attn_backend = FlashInferBackend(self.kv_cache_mgr)
    logger.info("Using %s as attention backend.", self.attn_backend.type())

  def set_kv_cache_mgr(self, kv_cache_mgr: Any) -> None:
    self.kv_cache_mgr = kv_cache_mgr
    self.init_attn_backend()

  def forward(
    self,
    forward_batch: ForwardBatch,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    if self.attn_backend is None:
      raise RuntimeError("Attention backend not initialized.")
    if forward_batch.forward_mode.is_decode():
      return self.forward_decode(forward_batch, return_hidden_states=return_hidden_states)
    if forward_batch.forward_mode.is_extend():
      return self.forward_extend(forward_batch, return_hidden_states=return_hidden_states)
    raise ValueError(f"Unsupported forward mode: {forward_batch.forward_mode}")

  def forward_extend(
    self,
    forward_batch: ForwardBatch,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    self.attn_backend.init_forward_metadata(forward_batch)
    if (
      self.use_cuda_graph
      and self.breakable_graph_runner is not None
      and self.breakable_graph_runner.is_available()
      and not return_hidden_states
    ):
      out = self.breakable_graph_runner.replay(forward_batch)
      if out is not None:
        return out
    return self.model.forward(
      forward_batch.input_ids,
      forward_batch.positions,
      forward_batch,
      return_hidden_states=return_hidden_states,
    )

  def forward_decode(
    self,
    forward_batch: ForwardBatch,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    if (
      self.use_cuda_graph
      and self.cuda_graph_runner is not None
      and self.cuda_graph_runner.is_available()
      and not return_hidden_states
    ):
      return self.cuda_graph_runner.replay(forward_batch)
    self.attn_backend.init_forward_metadata(forward_batch)
    return self.model.forward(
      forward_batch.input_ids,
      forward_batch.positions,
      forward_batch,
      return_hidden_states=return_hidden_states,
    )

  def init_cuda_graph(self, max_batch_size: int = 256, max_context_len: int = 4096) -> None:
    if not self.use_cuda_graph:
      logger.info(
        "CUDA Graph disabled (enforce_eager=%s, hybrid=%s)",
        self.config.enforce_eager,
        self.is_hybrid,
      )
      return
    if self.attn_backend is None or self.kv_cache_mgr is None:
      raise RuntimeError("Call set_kv_cache_mgr() before init_cuda_graph().")

    self.cuda_graph_runner = CudaGraphRunner(
      model=self.model,
      attn_backend=self.attn_backend,
      kv_cache_mgr=self.kv_cache_mgr,
      max_batch_size=max_batch_size,
      max_context_len=max_context_len,
      page_size=self.kv_cache_mgr.page_size,
      vocab_size=self.model_config.vocab_size,
      dtype=self.config.dtype,
      device=self.device,
    )
    self.cuda_graph_runner.warmup()

    if os.getenv("MINIINFER_BREAKABLE_CG", "1").strip().lower() not in (
      "0",
      "false",
      "off",
      "no",
    ):
      max_bcg = int(os.getenv("MINIINFER_BREAKABLE_MAX_TOKENS", "1024"))
      try:
        bcg = BreakableCudaGraphRunner(
          model=self.model,
          max_capture_tokens=max_bcg,
          dtype=self.config.dtype,
          device=self.device,
        )
        bcg.warmup()
        if bcg.is_available():
          self.breakable_graph_runner = bcg
      except Exception as error:  # noqa: BLE001
        logger.warning("Breakable CUDA Graph init failed (%r); prefill falls back to eager", error)

  def sample(
    self,
    logits: torch.Tensor,
    batch: ForwardBatch,
    *,
    vocab_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    if logits is None:
      return []
    if (
      getattr(batch, "logits_are_selected", False)
      or not batch.forward_mode.is_extend()
      or logits.size(0) == batch.batch_size
    ):
      logits_for_sampling = logits
    else:
      last_idx = getattr(batch, "last_token_indices", None)
      if last_idx is None:
        extend_lens = batch.extend_seq_lens_cpu or []
        indices, acc = [], 0
        for length in extend_lens:
          indices.append(acc + int(length) - 1)
          acc += int(length)
        last_idx = torch.as_tensor(indices, dtype=torch.int64, device=logits.device)
      logits_for_sampling = logits[last_idx]

    if vocab_mask is not None:
      mask = vocab_mask if isinstance(vocab_mask, torch.Tensor) else torch.as_tensor(vocab_mask)
      mask = mask.to(device=logits_for_sampling.device, dtype=torch.bool, non_blocking=True)
      logits_for_sampling = logits_for_sampling.masked_fill(~mask, float("-inf"))

    if getattr(batch, "sampling_all_greedy", False):
      from miniinfer.layers.greedy_sampling import checked_argmax

      return checked_argmax(logits_for_sampling)

    sampling_batch_info = SamplingBatchInfo(
      temperature=batch.sampling_temperatures,
      top_ps=batch.sampling_top_ps,
      top_ks=batch.sampling_top_ks,
      enable_top_k_top_p=getattr(batch, "sampling_enable_top_k_top_p", False),
      all_greedy=False,
      all_non_greedy=getattr(batch, "sampling_all_non_greedy", True),
      vocab_size=logits.size(-1),
      keys=batch.sampling_keys,
      max_top_k=batch.sampling_max_top_k,
    )
    return self.sampler(logits_for_sampling, sampling_batch_info)
