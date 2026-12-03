import os
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from transformers import AutoConfig

#: KV cache 的存储精度别名 -> torch dtype。``auto`` 表示跟随模型 dtype。
KV_CACHE_DTYPES: dict[str, torch.dtype] = {
  "fp8": torch.float8_e4m3fn,
  "e4m3": torch.float8_e4m3fn,
  "fp8_e4m3": torch.float8_e4m3fn,
  # int8：每 (slot, kv_head) 一个 fp32 absmax scale（不是 fp8 的 per-tensor scale），
  # 由 MiniInfer 自己的 store/attention 内核读写，见 kernels/csrc/ops/kv_int8.cu 与
  # miniinfer/layers/attention_backend/int8_backend.py；flashinfer 读不了这种口径。
  "int8": torch.int8,
}


def resolve_kv_cache_dtype(name: str | torch.dtype | None, model_dtype: torch.dtype) -> torch.dtype:
  """把 ``kv_cache_dtype`` 配置解析成实际存储 dtype。

  ``auto``/``None`` 跟随模型 dtype；``fp8`` 走 e4m3（1 字节/元素，KV 显存减半，由
  flashinfer 按 per-tensor k_scale/v_scale 反量化）；``int8`` 走 MiniInfer 的 paged
  int8 内核（每行一个 absmax scale，另加一张 fp32 scale 平面，容量按两份算）。
  未知取值直接报错，避免静默退回 fp16 后与 attention 后端声明的 kv_data_type 不一致。
  """
  if name is None or isinstance(name, torch.dtype):
    return model_dtype if name is None else name
  key = str(name).strip().lower()
  if key in ("", "auto", "model"):
    return model_dtype
  if key not in KV_CACHE_DTYPES:
    raise ValueError(
      f"未知 kv_cache_dtype={name!r}，可选: auto/{'/'.join(sorted(KV_CACHE_DTYPES))}"
    )
  return KV_CACHE_DTYPES[key]


@dataclass
class EngineConfig:
  """
  推理引擎配置

  显存管理相关参数:
  - gpu_memory_utilization: GPU 显存利用率 (0.0 ~ 1.0)，用于计算 KV cache 可用容量
  - max_total_tokens: 手动指定 KV cache 可容纳的最大 token 数（覆盖自动计算）
  - max_num_batched_tokens: 单次推理的最大 token 数（用于 prefill 调度）
  - num_pages: 手动指定 KV cache 页面数（覆盖自动计算）
  - page_size: 每页包含的 token 数
  """

  model_path: str
  dtype: torch.dtype = torch.float16
  # 默认 flashinfer：无 flash_attn 的 page_size-必须被 256 整除约束，且是 vLLM-grade
  # paged decode attention，直接使用 Rust 生成的原生页表。
  # 注：benchmark 显示二者在 page_size=256 下吞吐接近（见
  # docs/性能优化_FA2对比_与长序列attention瓶颈.md §8）。
  attention_backend: str = "flashinfer"

  # ============ 显存管理配置 ============
  # GPU 显存利用率，用于自动计算 KV cache 容量
  # 默认 0.9（与 vLLM 一致）：长序列/大 batch 下避免 KV 不足导致 retraction 或
  # 分配失败。0.6 在 256 seq × 长序列下会 KV 耗尽。如需保守可下调。
  gpu_memory_utilization: float = 0.9
  # 手动指定 KV cache 容量（token 数），覆盖「按剩余显存自动计算」。
  # 用途：WSL2 下 `mem_get_info` 会被分配器里不可回收的 split 块压成 0（探测过悲观，而分配器
  # 的缓存池其实还能放 KV），此时按显式容量建池；4B int8 的记录口径 = 1632 tokens
  # （见 benchmark/results/gsm8k_4b_int8_100.json 与 results/llama_cpp_vs_miniinfer_agent.md）。
  max_total_tokens: Optional[int] = None
  # 每页 token 数
  page_size: int = 256
  # ============ KV cache 精度 ============
  # auto: 跟随模型 dtype；fp8: e4m3 存储（1 字节/元素，KV 容量翻倍）。
  # fp8 需要 flashinfer 后端（它按 k_scale/v_scale 在 attention 里反量化），
  # 且行字节数必须是 16 的倍数。可用 MINIINFER_KV_DTYPE 覆盖。
  kv_cache_dtype: str = field(default_factory=lambda: os.environ.get("MINIINFER_KV_DTYPE", "auto"))
  # 量化 KV 的 per-tensor 缩放：存 `k/scale`，attention 时乘回。默认 1.0
  # （K 侧有 qk-norm 归一化，量级友好）；MINIINFER_KV_SCALE 可覆盖。
  kv_cache_scale: float = field(
    default_factory=lambda: float(os.environ.get("MINIINFER_KV_SCALE", "1.0"))
  )

  # ============ 调度配置 ============
  max_num_seqs: int = 256
  max_context_len: int = 4096
  max_extend_len: int = 8192  # for chunked prefill
  chunked_prefill_size: int = 4096
  enable_prefix_cache: bool = True
  enable_chunked_prefill: bool = False

  # ============ 并行配置 ============
  tensor_parallel_size: int = 1

  # ============ 其他配置 ============
  enforce_eager: bool = False
  hf_config: Optional[AutoConfig] = field(default=None, repr=False)
  eos: int = -1

  # ============ CUDA Graph 配置 ============
  # 是否启用 CUDA Graph 加速 decode 阶段 (enforce_eager=True 时禁用)
  # cuda_graph_max_bs: 0 表示使用 max_num_seqs
  cuda_graph_max_bs: int = 0

  # ============ Overlap 配置 ============
  # 是否启用双 Batch 交替执行 (overlap scheduling)
  # 启用后 GPU 执行当前 batch 时 CPU 并行处理上一 batch
  enable_overlap: bool = True
  # Staging ring uses overlap_depth + 1 slots.  Keep the engine at depth 1
  # until a deeper scheduler dependency chain has been implemented and profiled.
  overlap_depth: int = 1

  # 别名支持（兼容旧配置）
  @property
  def model(self) -> str:
    return self.model_path

  @property
  def memory_ratio(self) -> float:
    """兼容旧的 memory_ratio 参数名"""
    return self.gpu_memory_utilization

  @property
  def text_hf_config(self) -> Any:
    """文本塔 HF config。

    Qwen3.5 这类多模态 checkpoint 的顶层 config 只有 ``text_config`` 子结构
    （``hidden_size`` / ``num_hidden_layers`` / ``head_dim`` 等都在里面），
    纯文本模型则直接返回自身。
    """
    return getattr(self.hf_config, "text_config", None) or self.hf_config

  def __post_init__(self):
    if self.overlap_depth != 1:
      raise ValueError("the engine currently supports only overlap_depth=1")
    # 加载 HuggingFace 配置
    self.hf_config = AutoConfig.from_pretrained(self.model_path)

    # 限制 max_context_len 不超过模型支持的最大位置编码
    self.max_context_len = min(self.max_context_len, self.text_hf_config.max_position_embeddings)
