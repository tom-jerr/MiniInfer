from __future__ import annotations

import logging
from typing import Optional

import torch

from miniinfer.config.engine.config import EngineConfig, resolve_kv_cache_dtype
from miniinfer.utils import get_logger

logger = get_logger(__name__)


def get_available_gpu_memory(
  *,
  gpu_memory_utilization: float,
  device: Optional[int] = None,
  log: Optional[logging.Logger] = None,
) -> int:
  """
  Get available GPU memory in bytes.

  Uses `torch.cuda.mem_get_info` to account for CUDA context, driver overhead,
  other processes, and PyTorch allocations.
  """
  if not torch.cuda.is_available():
    return 0

  dev = torch.cuda.current_device() if device is None else int(device)
  free_memory, total_memory = torch.cuda.mem_get_info(dev)

  used_memory = total_memory - free_memory
  available_memory = int(total_memory * float(gpu_memory_utilization)) - used_memory

  (log or logger).info(
    "GPU Memory - Total: %.2fGB, Used: %.2fGB, Free: %.2fGB, "
    "Available for KV Cache (with %.1f%% utilization): %.2fGB",
    total_memory / (1024**3),
    used_memory / (1024**3),
    free_memory / (1024**3),
    float(gpu_memory_utilization) * 100.0,
    available_memory / (1024**3),
  )

  return max(0, int(available_memory))


def get_kv_cache_bytes_per_token(
  config: EngineConfig,
  *,
  layers: Optional[int] = None,
  log: Optional[logging.Logger] = None,
) -> int:
  """
  Compute KV cache bytes per token.

  KV cache size = 2 (K + V) × num_layers × num_kv_heads × head_dim × dtype_size

  ``layers`` overrides the layer count: hybrid models (Qwen3.5) only keep paged
  KV for their full-attention layers, so budgeting all layers would waste 4x.
  """
  # 存储精度可能与模型 dtype 不同（fp8 KV）：显存预算必须按实际存储算，
  # 否则 fp8 下会少算一半 KV 容量。
  kv_dtype = resolve_kv_cache_dtype(getattr(config, "kv_cache_dtype", "auto"), config.dtype)
  dtype_size = torch.tensor([], dtype=kv_dtype).element_size()
  # Qwen3.5 等多模态 checkpoint 的文本参数在 text_config 里；Qwen3 等模型有独立 head_dim
  text_cfg = config.text_hf_config
  head_dim = getattr(
    text_cfg,
    "head_dim",
    text_cfg.hidden_size // text_cfg.num_attention_heads,
  )
  num_layers = int(layers) if layers else int(text_cfg.num_hidden_layers)
  bytes_per_token = (
    2
    * num_layers
    * text_cfg.num_key_value_heads
    * head_dim
    * dtype_size
  )
  if kv_dtype == torch.int8:
    # int8 KV 另有一张 fp32 scale 平面：每个 (token, kv_head) 行一个 absmax scale，
    # K/V 各一份 ⇒ 每层多 2 * kv_heads * 4 字节。漏算会让预算超发（池建不起来或 OOM）。
    bytes_per_token += 2 * num_layers * text_cfg.num_key_value_heads * 4

  (log or logger).info(
    "KV Cache per token: %d bytes (layers=%d, heads=%d, head_dim=%d, dtype=%s)",
    bytes_per_token,
    num_layers,
    text_cfg.num_key_value_heads,
    head_dim,
    kv_dtype,
  )

  return int(bytes_per_token)


def calc_max_total_tokens(
  config: EngineConfig,
  *,
  reserved_ratio: float = 0.20,
  device: Optional[int] = None,
  gpu_memory_utilization: Optional[float] = None,
  kv_layers: Optional[int] = None,
  log: Optional[logging.Logger] = None,
) -> int:
  """
  Calculate the maximum number of tokens the KV cache can hold.

  Notes:
  - Intended to be called after the model is loaded, using actual remaining VRAM.
  - Aligns to `page_size` to match paged attention layout assumptions.
  """
  util = (
    float(config.gpu_memory_utilization)
    if gpu_memory_utilization is None
    else float(gpu_memory_utilization)
  )
  available_memory = get_available_gpu_memory(gpu_memory_utilization=util, device=device, log=log)
  if available_memory <= 0:
    # The utilization budget is already exceeded by what is resident (weights +
    # other processes).  Clamping to the minimum here would hand the scheduler a
    # 2-page pool, and its warmup would spin instead of failing.
    raise RuntimeError(
      f"no GPU memory left for the KV cache: gpu_memory_utilization={util:.2f} "
      f"leaves {available_memory} bytes after the resident allocations; "
      "lower the model footprint / free the GPU, or raise gpu_memory_utilization"
    )

  bytes_per_token = get_kv_cache_bytes_per_token(config, layers=kv_layers, log=log)
  if bytes_per_token <= 0:
    (log or logger).error("bytes_per_token is 0, cannot calculate max_total_tokens")
    return 0

  usable_memory = int(available_memory * (1.0 - float(reserved_ratio)))

  page_size = int(config.page_size)
  raw_tokens = usable_memory // bytes_per_token
  max_total_tokens = raw_tokens - page_size
  max_total_tokens = (max_total_tokens // page_size) * page_size

  min_kv_tokens = 2 * page_size
  max_total_tokens = max(max_total_tokens, min_kv_tokens)

  if max_total_tokens <= min_kv_tokens:
    (log or logger).warning(
      "KV cache capacity (%d tokens) is at minimum. "
      "Available GPU memory may be insufficient. "
      "Consider using a smaller model or increasing GPU memory.",
      max_total_tokens,
    )

  (log or logger).info(
    "Calculated max_total_tokens: %d (available: %.2fGB, usable: %.2fGB, "
    "bytes_per_token: %d, raw_tokens: %d, page_size: %d, min_kv_tokens: %d, "
    "actual_allocation: %.2fGB)",
    max_total_tokens,
    available_memory / (1024**3),
    usable_memory / (1024**3),
    bytes_per_token,
    raw_tokens,
    page_size,
    min_kv_tokens,
    ((max_total_tokens + page_size) * bytes_per_token) / (1024**3),
  )

  return int(max_total_tokens)
