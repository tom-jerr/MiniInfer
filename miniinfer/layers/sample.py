from dataclasses import dataclass
from typing import Callable, List, Optional

import flashinfer.sampling as sampling
import torch
import torch.nn as nn

from miniinfer.utils import get_logger

logger = get_logger(__name__)


def _is_sm90_supported(device: torch.device) -> bool:
  if device.type != "cuda" or not torch.cuda.is_available():
    return False
  try:
    major, minor = torch.cuda.get_device_capability(device)
  except Exception:
    return False
  return major == 9 and minor == 0


@dataclass
class SamplingBatchInfo:
  temperature: torch.Tensor
  top_ps: torch.Tensor
  top_ks: torch.Tensor
  # Grammar-based sampling
  vocab_size: int
  keys: Optional[torch.Tensor] = None
  max_top_k: Optional[int] = None
  # CPU-side flag: True if ANY seq requests top-k (>0) or top-p (<1.0) filtering.
  # When False the sampler takes the fast pure-temperature/greedy path (no GPU sync,
  # no full-vocab sort). Computed on CPU in ForwardBatch.init_new to avoid sync.
  enable_top_k_top_p: bool = False
  # CPU-side flags for temperature routing (computed in ForwardBatch.init_new):
  #   all_greedy      — every seq has temperature <= 0  -> 直接 argmax（最快）
  #   all_non_greedy  — every seq has temperature > 0   -> flashinfer 融合采样（快）
  #   否则（mixed）走 Gumbel-max 兼容路径（慢，但正确处理混合）。
  all_greedy: bool = False
  all_non_greedy: bool = False
  # Optional CPU-side maximum top-k used to avoid GPU->CPU sync in batched top-k.
  # If not provided, batched_sample may fall back to a sync to compute it.
  grammars: Optional[List] = None
  vocab_mask: Optional[torch.Tensor] = None
  apply_mask_func: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None

  has_custom_logits_processor: bool = False


class Sampler(nn.Module):
  def __init__(self):
    super().__init__()

  def _preprocess_logits(
    self, logits: torch.Tensor, sampling_batch_info: SamplingBatchInfo
  ) -> torch.Tensor:
    if sampling_batch_info.has_custom_logits_processor:
      apply_custom_logits_processor(logits, sampling_batch_info)

    return logits

  def forward(self, logits: torch.Tensor, sampling_batch_info: SamplingBatchInfo) -> torch.Tensor:
    """
    对 logits 进行采样，返回采样的 token ids（批量化实现，无 GPU->CPU 同步）

    Args:
        logits: [num_seqs, vocab_size]
        sampling_batch_info: 每个序列的采样信息

    Returns:
        采样的 token ids: [num_seqs] (int64)
    """
    logits = self._preprocess_logits(logits, sampling_batch_info)
    if sampling_batch_info.keys is not None:
      from .request_sampling import sample_requests

      return sample_requests(
        logits,
        sampling_batch_info.temperature,
        sampling_batch_info.top_ps,
        sampling_batch_info.top_ks,
        sampling_batch_info.keys,
        filtered=sampling_batch_info.enable_top_k_top_p,
        max_top_k=sampling_batch_info.max_top_k,
        all_non_greedy=sampling_batch_info.all_non_greedy,
      )
    return self._sample_impl(
      logits,
      sampling_batch_info.temperature,
      sampling_batch_info.top_ps,
      sampling_batch_info.top_ks,
      enable_top_k_top_p=sampling_batch_info.enable_top_k_top_p,
      all_greedy=sampling_batch_info.all_greedy,
      all_non_greedy=sampling_batch_info.all_non_greedy,
      # max_top_k=sampling_batch_info.max_top_k,
    )

  def _sample_impl(
    self,
    logits: torch.Tensor,
    temperature: torch.Tensor,
    top_p: torch.Tensor,
    top_k: torch.Tensor,
    enable_top_k_top_p: bool = False,
    all_greedy: bool = False,
    all_non_greedy: bool = False,
    # max_top_k: Optional[int],
  ) -> torch.Tensor:
    """批量采样。

    路由（CPU 端 flag 决定，避免 GPU sync）：
      - all_greedy（全部 temperature<=0）→ torch.argmax，最快，无需 softmax。
      - all_non_greedy（全部 temperature>0）→ flashinfer 融合 softmax+sampling，
        比 float32 Gumbel-max 快 ~10×（避免 [B,V] logits 上转 float32 的 4× 显存与算力）。
        有 top-k/top-p 过滤时用 flashinfer.top_k_top_p（禁用的 top_k clamp 到 V）。
      - mixed（greedy 与 temp>0 混合）→ Gumbel-max 兼容路径（float32，慢但正确）。

    历史 bug：flashinfer.sampling.softmax(temperature=0) 返回均匀分布而非 one-hot，
    故 greedy 必须走 argmax；temp>0 下 flashinfer softmax 正常，用融合路径。
    """
    V = logits.size(-1)

    # 1. 全 greedy：直接 argmax。
    if all_greedy:
      from .greedy_sampling import checked_argmax

      return checked_argmax(logits)

    # 2. 全非 greedy（temp>0）：flashinfer 融合路径。
    if all_non_greedy:
      probs = sampling.softmax(logits, temperature, enable_pdl=_is_sm90_supported(logits.device))
      if enable_top_k_top_p:
        top_k = torch.where(top_k > 0, top_k, torch.full_like(top_k, V))
        return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p).to(torch.int64)
      return sampling.sampling_from_probs(probs).to(torch.int64)

    # 3. mixed：Gumbel-max 兼容路径（float32，正确处理 greedy one-hot 与 temp>0）。
    temp = temperature.clamp_min(1e-5).unsqueeze(-1)
    probs = torch.softmax(logits.float() / temp, dim=-1)
    noise = torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)
    return (probs / noise).argmax(dim=-1).to(torch.int64)


def apply_custom_logits_processor(
  logits: torch.Tensor, sampling_batch_info: SamplingBatchInfo
) -> torch.Tensor:
  for _, (
    processor,
    batch_mask,
  ) in sampling_batch_info.custom_logit_processor.items():
    # Get the batch indices that need to be processed
    batch_indices = batch_mask.nonzero(as_tuple=True)[0]

    assert batch_mask.shape[0] == len(sampling_batch_info), (
      f"The number of batch mask ({batch_mask.shape[0]}) does not match the number of "
      f"sampling_batch_info ({len(sampling_batch_info)})"
    )
    batch_mask = torch.repeat_interleave(batch_mask, 1)

    # Apply the processor to the logits
    logits[batch_mask] = processor(
      logits[batch_mask],
      [sampling_batch_info.custom_params[i] for i in batch_indices],
    )

    logger.debug(f"Custom logit processor {processor.__class__.__name__} is applied.")
