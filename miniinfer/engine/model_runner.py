"""
ModelRunner - 模型推理执行器

负责:
1. 加载模型
2. 执行 forward pass
3. 采样生成 token
"""

from typing import Any

import torch

from miniinfer.config.engine.config import EngineConfig
from miniinfer.config.model.base import PretrainedConfig
from miniinfer.config.model.qwen2 import Qwen2Config
from miniinfer.config.model.qwen3 import Qwen3Config
from miniinfer.config.model.qwen3_5 import Qwen35Config
from miniinfer.config.model.qwen3_moe import Qwen3MoeConfig
from miniinfer.engine.cuda_graph_runner import CudaGraphRunner
from miniinfer.layers.attention_backend import (
  FlashInferBackend,
  Int8KVBackend,
)
from miniinfer.layers.linear import GEMM_BACKEND
from miniinfer.layers.sample import Sampler, SamplingBatchInfo
from miniinfer.loader.weight import load_hf_weight
from miniinfer.models.base import BaseModelOutput
from miniinfer.models.fused_qwen2 import Qwen2ForCausalLM
from miniinfer.models.fused_qwen3 import Qwen3ForCausalLM
from miniinfer.models.fused_qwen3_5 import (
  Qwen35ForCausalLMWithState,
  load_qwen35_text_state_dict,
)
from miniinfer.models.fused_qwen3_moe import Qwen3MoeForCausalLM
from miniinfer.scheduler.scheduler_batch import ForwardBatch
from miniinfer.utils import get_logger
from miniinfer.utils.profiler_utils import profile_methods

logger = get_logger(__name__)


@profile_methods("ModelRunner")
class ModelRunner:
  """
  模型执行器：加载模型权重、执行 forward pass、采样 token。

  KV 由 `KVCacheManager` 的页式物理存储承载（Rust 控制面给出每步的页表与
  写回位置），hybrid 模型（Qwen3.5）的 conv/递归状态由请求自带的 StatePool 承载。
  """

  def __init__(
    self,
    config: EngineConfig,
    kv_cache_mgr: Any = None,
    rank: int = 0,
    events: list = None,
    attn_backend: str = "flash_attn",
  ):
    self.config = config
    self.kv_cache_mgr = kv_cache_mgr
    self.rank = rank
    self.events = events or []
    self.device = "cuda" if torch.cuda.is_available() else "cpu"
    self.attn_backend = None
    self._attn_backend_type = attn_backend

    model_type = getattr(config.hf_config, "model_type", "").lower()
    architectures = getattr(config.hf_config, "architectures", []) or []
    if model_type == "qwen2" or (
      "Qwen2" in config.model and model_type not in ("qwen3", "qwen3_moe")
    ):
      self.model_config: PretrainedConfig = Qwen2Config.from_pretrained(config.model)
      self.model = Qwen2ForCausalLM(self.model_config, device=self.device, precision=config.dtype)
      logger.info("Initialized Qwen2Model")
    elif model_type == "qwen3":
      self.model_config: PretrainedConfig = Qwen3Config.from_pretrained(config.model)
      self.model = Qwen3ForCausalLM(self.model_config, device=self.device, precision=config.dtype)
      logger.info("Initialized Qwen3Model")
    elif model_type == "qwen3_moe" or "Qwen3MoeForCausalLM" in architectures:
      self.model_config: PretrainedConfig = Qwen3MoeConfig.from_pretrained(config.model)
      self.model = Qwen3MoeForCausalLM(
        self.model_config, device=self.device, precision=config.dtype
      )
      logger.info("Initialized Qwen3MoeModel")
    elif model_type == "qwen3_5" or "Qwen3_5ForConditionalGeneration" in architectures:
      # Qwen3.5 hybrid（gated DeltaNet + full attention）文本塔：模型自管
      # KV / recurrent 状态，不走引擎 paged KV，也不依赖 attention backend。
      self.model_config: PretrainedConfig = Qwen35Config.from_pretrained(config.model)
      self.model = Qwen35ForCausalLMWithState(
        self.model_config, device=self.device, precision=config.dtype
      )
      # The recovery-aware checkpoint codec binds its artifact to the checkpoint
      # path before StatePool allocation.  Keep this as metadata only; CUDA
      # tensors and page ownership remain on their existing sides of the seam.
      self.model._checkpoint_path = config.model
      logger.info("Initialized Qwen35ForCausalLMWithState")
    else:
      self.model = None
    self.sampler = Sampler()
    self.init_load_model()

    # CUDA Graph support
    self.cuda_graph_runner: CudaGraphRunner = None
    self.use_cuda_graph: bool = not config.enforce_eager
    if self.use_cuda_graph and getattr(self.model, "manages_own_state", False):
      # 自管状态模型（Qwen3.5 hybrid 等）按请求维护 KV/recurrent 状态，CUDA Graph
      # 捕获的固定输入布局与之不兼容（且 graph 路径不带 all_seqs），这里强制走 eager。
      logger.info("CUDA Graph disabled for self-managed-state model (qwen3_5)")
      self.use_cuda_graph = False

    # 如果提供了 kv_cache_mgr，立即初始化 attn_backend
    if kv_cache_mgr is not None:
      self.init_attn_backend(attn_backend)

  def init_load_model(self):
    """初始化加载模型"""
    if self.model is None:
      raise RuntimeError("Model is not initialized")
    if getattr(self.model, "needs_raw_text_weights", False):
      # Qwen3.5 文本塔：需要未融合的 HF 原始 state_dict（q/k/v、gate/up 保持独立），
      # 由 load_qwen35_text_state_dict 剥掉多模态前缀并过滤视觉/mtp 权重。
      self.state_dicts = load_qwen35_text_state_dict(self.config.model)
    else:
      self.state_dicts = load_hf_weight(self.config.model, self.device)
    self.model.load_weights(self.state_dicts)
    self.model.eval()
    # int8/quant 后端：加载后立刻把权重换成 int8（fp16 权重按张量逐个释放，
    # 峰值显存只有单个张量）。auto/torch/cuda 后端保持 fp16/bf16。
    if GEMM_BACKEND in ("int8", "quant") and hasattr(self.model, "quantize_weights"):
      saved = self.model.quantize_weights()
      # The fp16 weights are freed tensor by tensor, but the allocator keeps their
      # blocks cached; hand them back to the driver so the KV budget probe
      # (mem_get_info) sees the real footprint instead of the peak.
      torch.cuda.empty_cache()
      logger.info(
        "Quantized weights to int8 (MINIINFER_GEMM_BACKEND=%s): saved %.2f GB, "
        "GPU allocated %.2f GB, reserved %.2f GB",
        GEMM_BACKEND,
        saved / (1024**3),
        torch.cuda.memory_allocated() / (1024**3),
        torch.cuda.memory_reserved() / (1024**3),
      )
    logger.info(f"Model loaded on device {self.device}.")

  def init_attn_backend(self, attn_backend: str = None):
    """初始化 attention backend（需要先提供 kv_cache_mgr）

    ``flashinfer`` / ``flash_infer`` 使用原生页表；int8 KV 使用专用后端。
    """
    if self.kv_cache_mgr is None:
      raise RuntimeError("Cannot initialize attn_backend without kv_cache_mgr")

    attn_backend = (attn_backend or self._attn_backend_type or "").lower()
    fi_aliases = {"flashinfer", "flash_infer", "flash-infer"}

    # 量化 KV（fp8）必须由 attention 内核在读取时反量化；目前只有 flashinfer 支持
    # （k_scale/v_scale）。其它后端会直接把 fp8 当 fp16 用 → 结果错但不报错，所以这里拦死。
    kv_dtype = getattr(self.kv_cache_mgr, "kv_dtype", None)
    model_dtype = getattr(self.kv_cache_mgr, "dtype", None)
    if kv_dtype == torch.int8:
      # int8 KV 用 MiniInfer 自己的 paged int8 内核（per-(slot, head) absmax scale），
      # flashinfer 的 per-tensor k_scale/v_scale 读不了这种口径 ⇒ 忽略所请求的后端。
      if attn_backend not in fi_aliases and attn_backend not in ("int8", "auto", ""):
        logger.warning(
          "int8 KV 需要 MiniInfer 的 int8 后端，忽略 attention_backend=%r", attn_backend
        )
      self.attn_backend = Int8KVBackend(self.kv_cache_mgr)
      logger.info("Using int8 KV attention backend (MiniInfer paged int8 kernels).")
      return
    if kv_dtype is not None and kv_dtype != model_dtype and attn_backend not in fi_aliases:
      raise ValueError(
        f"量化 KV（{kv_dtype}）只支持 flashinfer 后端，当前 attn_backend={attn_backend!r}；"
        "请设置 attention_backend='flashinfer' 或 kv_cache_dtype='auto'"
      )
    if attn_backend in fi_aliases:
      self.attn_backend = FlashInferBackend(self.kv_cache_mgr)
    else:
      raise ValueError(f"Unsupported attention backend: {attn_backend}")
    logger.info(f"Using {self.attn_backend.type()} as attention backend.")

  def set_kv_cache_mgr(self, kv_cache_mgr: Any):
    """设置 KV Cache 管理器并初始化 attn_backend"""
    self.kv_cache_mgr = kv_cache_mgr
    self.init_attn_backend()
    # Hybrid 模型（Qwen3.5）：把状态池 + 页大小交给模型，此后 full-attention 层
    # 走引擎 paged KV，linear-attention 层用池化快照做前缀复用。
    if hasattr(self.model, "attach_engine_cache"):
      self.model.attach_engine_cache(
        getattr(kv_cache_mgr, "state_pool", None),
        kv_cache_mgr.page_size,
        # active 状态池（G3）：运行态状态按槽位池化，是 hybrid 进 CUDA Graph 的前置
        max_num_seqs=getattr(self.config, "max_num_seqs", None),
      )

  def forward(
    self,
    forward_batch: ForwardBatch,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    # 自管状态模型（如 Qwen3.5 hybrid）：conv/recurrent 状态在模型内部按请求维护。
    # 装配了引擎状态池时，full-attention 层走 attention backend + paged KV，
    # 需要先按 batch 建一次 forward metadata（每步一次，不是每层）。
    if getattr(self.model, "manages_own_state", False):
      if getattr(self.model, "state_pool", None) is not None:
        # decode 且会命中整段图时，attention metadata 由图跑器负责（见 replay 里的
        # update_cuda_graph_metadata），这里再建一份纯属浪费（实测 0.67 ms/步）。
        runner = getattr(self.model, "_decode_graph_runner", None)
        hit_graph = (
          runner is not None
          and forward_batch.forward_mode.is_decode()
          and runner.padded_batch_size(int(forward_batch.batch_size)) is not None
          and forward_batch.native_block_table is not None
        )
        if not hit_graph:
          self.attn_backend.init_forward_metadata(forward_batch)
      return self.model.forward(
        forward_batch.input_ids,
        forward_batch.positions,
        forward_batch,
        return_hidden_states=return_hidden_states,
      )

    if self.attn_backend is None:
      raise RuntimeError(
        "Attention backend not initialized. "
        "Call set_kv_cache_mgr() first to initialize the backend."
      )

    if forward_batch.forward_mode.is_decode():
      return self.forward_decode(forward_batch, return_hidden_states=return_hidden_states)
    elif forward_batch.forward_mode.is_extend():
      return self.forward_extend(forward_batch, return_hidden_states=return_hidden_states)
    else:
      raise ValueError(f"Unsupported forward mode: {forward_batch.forward_mode}")

  def forward_extend(
    self,
    forward_batch: ForwardBatch,
    return_hidden_states: bool = False,
  ) -> BaseModelOutput:
    self.attn_backend.init_forward_metadata(forward_batch)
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
    # Use CUDA Graph if available and enabled
    if (
      self.use_cuda_graph
      and self.cuda_graph_runner is not None
      and self.cuda_graph_runner.is_available()
      and not return_hidden_states  # CUDA Graph doesn't support hidden states
    ):
      return self.cuda_graph_runner.replay(forward_batch)

    # Fallback to eager mode
    self.attn_backend.init_forward_metadata(forward_batch)
    return self.model.forward(
      forward_batch.input_ids,
      forward_batch.positions,
      forward_batch,
      return_hidden_states=return_hidden_states,
    )

  def init_cuda_graph(
    self,
    max_batch_size: int = 256,
    max_context_len: int = 4096,
  ) -> None:
    """
    Initialize CUDA Graph runner and warmup.

    Should be called after model and KV cache are fully initialized.
    This captures CUDA graphs for all power-of-2 batch sizes from 1 to max_batch_size.

    Args:
        max_batch_size: Maximum batch size to capture (typically max_num_seqs)
        max_context_len: Maximum context length for block table sizing
    """
    if self.kv_cache_mgr is not None and getattr(self.kv_cache_mgr, "kv_dtype", None) == torch.int8:
      # int8 KV 的 attention 走 MiniInfer 自己的内核（输出/workspace 每次调用分配），
      # 图路径没有收益也未被验证；这条实验性路径先只跑 eager（dense 与 hybrid 都适用）。
      logger.info("int8 KV: CUDA Graph disabled（decode/图路径未验证，走 eager）")
      return

    if getattr(self.model, "manages_own_state", False):
      # hybrid（Qwen3.5）：`use_cuda_graph` 被强制关掉（见 __init__ 的说明），
      # 但池化后的 decode 前向可以整段进图 —— 走独立的跑器。
      self._init_hybrid_decode_graph(max_batch_size, max_context_len)
      return

    if not self.use_cuda_graph:
      logger.info("CUDA Graph disabled (enforce_eager=True)")
      return

    if self.attn_backend is None:
      raise RuntimeError(
        "Attention backend not initialized. Call set_kv_cache_mgr() first before init_cuda_graph()."
      )

    if self.kv_cache_mgr is None:
      raise RuntimeError(
        "KV cache manager not initialized. Call set_kv_cache_mgr() first before init_cuda_graph()."
      )

    logger.info(
      f"Initializing CUDA Graph runner with max_bs={max_batch_size}, "
      f"max_context_len={max_context_len}"
    )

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

    # Warmup: capture all graphs
    self.cuda_graph_runner.warmup()
    logger.info("CUDA Graph warmup complete")

  def _init_hybrid_decode_graph(self, max_batch_size: int, max_context_len: int) -> None:
    """hybrid decode 的整段 CUDA Graph（与 dense 的 CudaGraphRunner 平行）。

    前置：模型已装配 active 状态池（``attach_engine_cache(..., max_num_seqs)``）——
    池化让前向只依赖 ``req_pool_indices`` 张量，才能被捕获。
    捕获失败一律回落 eager（这条路径是纯加速，正确性不依赖它）。
    """
    import os as _os

    # 默认开启（``MINIINFER_HYBRID_DECODE_CG=0`` 退回 eager）。早期版本回放产出的 logits 与
    # eager 不一致（4 条请求里只有 1 条 token 流相同，见 docs/SGLang对齐… §3.2），修复后由
    # tests/unittests/test_qwen35_engine_e2e.py::test_hybrid_decode_graph_matches_eager 逐 token
    # 断言「图 == eager」且 ``replays > 0``；捕获失败/显存不足回落 eager（纯加速路径）。
    if _os.getenv("MINIINFER_HYBRID_DECODE_CG", "1").strip().lower() in (
      "0",
      "false",
      "off",
      "no",
    ):
      logger.info("Hybrid decode CUDA graph disabled (MINIINFER_HYBRID_DECODE_CG=0)")
      return
    # 池在 wrapper 的内层 Qwen35Model 上（逐层张量在那里）
    inner = getattr(self.model, "model", self.model)
    model = self.model
    if getattr(inner, "active_state_pool", None) is None and not hasattr(
      self.model, "attach_engine_cache"
    ):
      logger.info("Hybrid decode CUDA graph skipped: 不是自管状态模型")
      return
    if getattr(inner, "active_state_pool", None) is None:
      # 池没建起来（例如 attach_engine_cache 没拿到 max_num_seqs）：用当前配置现补一个
      getattr(model, "_alloc_active_state_pool", None)
      alloc = getattr(model, "_alloc_active_state_pool", None)
      if alloc is None:
        logger.info("Hybrid decode CUDA graph skipped: 没有 active 状态池")
        return
      try:
        alloc(int(self.config.max_num_seqs))
      except Exception as error:  # noqa: BLE001
        logger.warning("active 状态池分配失败(%r)；decode 走 eager", error)
        return
      if getattr(inner, "active_state_pool", None) is None:
        logger.info("Hybrid decode CUDA graph skipped: active 状态池仍为空")
        return
    try:
      from miniinfer.engine.hybrid_decode_graph import HybridDecodeGraphRunner

      runner = HybridDecodeGraphRunner(
        self,
        max_batch_size=max_batch_size,
        max_context_len=max_context_len,
        page_size=self.kv_cache_mgr.page_size,
        vocab_size=self.model_config.vocab_size,
        dtype=self.config.dtype,
        device=self.device,
      )
      runner.capture()
      if runner.is_available():
        self.model._decode_graph_runner = runner
        logger.info(
          "Hybrid decode CUDA graph ready: bs=%s (pad_slot=%d)",
          sorted(runner.graphs),
          runner.pad_slot,
        )
      else:
        logger.info("Hybrid decode CUDA graph: 没捕到任何 batch size；decode 走 eager")
    except Exception as error:  # noqa: BLE001 - 纯加速路径，失败必须回落
      logger.warning("Hybrid decode CUDA graph init failed (%r); decode 走 eager", error)

  def sample(
    self,
    logits: torch.Tensor,
    batch: ForwardBatch,
    *,
    vocab_mask: torch.Tensor | None = None,
  ) -> torch.Tensor:
    """
    采样生成 token

    Args:
        logits: 通常为 [batch_size, vocab_size]（decode 以及优化后的 extend/mixed）。
                旧路径下 extend 可能为 [total_tokens, vocab_size]（所有序列 token 拼接）。
        batch: 当前 batch

    Returns:
        生成的 token 列表
    """
    if logits is None:
      return []

    # 在 extend（prefill/mixed）模式下，如果 logits 仍是 [total_tokens, vocab_size]，
    # 需要提取每个序列最后一个 token 的 logits；否则 logits 已经是 [batch_size, vocab_size]。
    if getattr(batch, "logits_are_selected", False):
      logits_for_sampling = logits
    elif batch.forward_mode.is_extend():
      if logits.size(0) == batch.batch_size:
        logits_for_sampling = logits
      else:
        # Prefer precomputed device-side indices built during ForwardBatch.init_new()
        # (on schedule_stream via pinned buffers) to avoid per-step GPU allocations/H2D copies.
        last_idx = getattr(batch, "last_token_indices", None)
        if last_idx is None:
          extend_lens = batch.extend_seq_lens_cpu or []
          last_token_indices = []
          cumsum = 0
          for length in extend_lens:
            last_token_indices.append(cumsum + int(length) - 1)
            cumsum += int(length)
          last_idx = torch.as_tensor(last_token_indices, dtype=torch.int64).to(
            logits.device, non_blocking=True
          )
        logits_for_sampling = logits[last_idx]
    else:
      # decode 模式下，每个序列只有一个 token，logits 已经是 [batch_size, vocab_size]
      logits_for_sampling = logits

    if vocab_mask is not None:
      if not isinstance(vocab_mask, torch.Tensor):
        vocab_mask = torch.as_tensor(vocab_mask)
      if vocab_mask.dtype != torch.bool:
        vocab_mask = vocab_mask.to(torch.bool)
      if vocab_mask.device != logits_for_sampling.device:
        vocab_mask = vocab_mask.to(logits_for_sampling.device, non_blocking=True)
      if vocab_mask.shape != logits_for_sampling.shape:
        raise ValueError(
          "vocab_mask shape mismatch: "
          f"mask={tuple(vocab_mask.shape)} logits={tuple(logits_for_sampling.shape)}"
        )
      logits_for_sampling = logits_for_sampling.masked_fill(~vocab_mask, float("-inf"))

    # Greedy needs no temperature/filter tensors. In the Rust path this also
    # avoids three unused H2D copies; masks and extend selection above still apply.
    if getattr(batch, "sampling_all_greedy", False):
      from miniinfer.layers.greedy_sampling import checked_argmax

      return checked_argmax(logits_for_sampling)

    # Use pre-built sampling params from ForwardBatch to avoid per-step H2D
    temps = getattr(batch, "sampling_temperatures", None)
    top_ps = getattr(batch, "sampling_top_ps", None)
    top_ks = getattr(batch, "sampling_top_ks", None)
    if temps is not None and top_ps is not None and top_ks is not None:
      sampling_batch_info = SamplingBatchInfo(
        temperature=temps,
        top_ps=top_ps,
        top_ks=top_ks,
        enable_top_k_top_p=getattr(batch, "sampling_enable_top_k_top_p", False),
        all_greedy=getattr(batch, "sampling_all_greedy", False),
        all_non_greedy=getattr(batch, "sampling_all_non_greedy", True),
        # max_top_k=getattr(batch, "sampling_max_top_k", None),
        vocab_size=logits.size(-1),
        keys=batch.sampling_keys,
        max_top_k=batch.sampling_max_top_k,
      )
    else:
      # Fallback: create from Python lists (legacy path)
      if batch.all_seqs is None:
        raise ValueError(
          "ForwardBatch is missing sampling tensors and `all_seqs`; "
          "cannot construct per-sequence SamplingBatchInfo."
        )
      seqs = batch.all_seqs
      _temps = [seq.sampling_params.temperature for seq in seqs]
      sampling_batch_info = SamplingBatchInfo(
        temperature=torch.tensor(_temps, device=logits.device),
        top_ps=torch.tensor(
          [seq.sampling_params.top_p for seq in seqs],
          device=logits.device,
        ),
        top_ks=torch.tensor(
          [seq.sampling_params.top_k for seq in seqs],
          device=logits.device,
        ),
        enable_top_k_top_p=(
          any(int(seq.sampling_params.top_k) > 0 for seq in seqs)
          or any(float(seq.sampling_params.top_p) < 1.0 for seq in seqs)
        ),
        all_greedy=all(float(t) <= 0 for t in _temps),
        all_non_greedy=all(float(t) > 0 for t in _temps),
        # max_top_k=max(
        #   1,
        #   max(
        #     (int(seq.sampling_params.top_k) for seq in seqs),
        #     default=0,
        #   ),
        # ),
        vocab_size=logits.size(-1),
      )

    next_token_ids = self.sampler(logits_for_sampling, sampling_batch_info)  # [num_seqs,]
    return next_token_ids
