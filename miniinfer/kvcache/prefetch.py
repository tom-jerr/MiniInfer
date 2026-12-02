"""HiRadix 的代价模型：按带宽决定「拉取还是重算」，以及预取到多深。

SGLang 的 HiCache 把前缀分成 L1(设备) / L2(主机 DRAM) / L3(本地 SSD) 三层，命中判定
逐层降级。拉一层回来要花 `bytes / bandwidth`，而重算同样多 token 要花
`tokens / prefill_tokens_per_s`；**只有前者更便宜时才值得拉**——这就是本模块的全部内容。

单位与口径（都是"实测/标定"输入，不在代码里写死硬件常数）：

- ``bandwidth_bytes_per_s``：该层 → 设备的有效带宽（L2 走 PCIe/NVLink，L3 还要加 SSD 读）。
- ``prefill_tokens_per_s``：本机该模型/后端的 prefill 速率（用 benchmark 量，见文档 §6.4）。
- 状态快照的字节数与覆盖长度**无关**（一个槽就是一份固定大小），所以判据是
  「拉一次 vs 重算 (L - L_shallow) 个 token」；KV 页是按 token 计字节，判据逐 token 可比。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class PrefetchCostModel:
  """把「拉取时间」与「重算时间」放在同一把尺子上。"""

  #: 该层到设备的有效带宽（字节/秒）
  bandwidth_bytes_per_s: float
  #: 本机该模型的 prefill 速率（token/秒）
  prefill_tokens_per_s: float
  #: 安全系数：拉取必须比重算快 margin 倍才做（默认 1.0 = 只要不更慢就拉）
  margin: float = 1.0

  def fetch_seconds(self, nbytes: float) -> float:
    if self.bandwidth_bytes_per_s <= 0:
      return float("inf")
    return nbytes / self.bandwidth_bytes_per_s

  def recompute_seconds(self, tokens: int) -> float:
    if self.prefill_tokens_per_s <= 0:
      return float("inf")
    return tokens / self.prefill_tokens_per_s

  def should_fetch(self, nbytes: float, saved_tokens: int) -> tuple[bool, dict]:
    """拉一份（状态快照 / 一段 KV）：返回 (是否值得, 明细)。

    明细里同时给出 ``min_saved_tokens``：按当前带宽，这笔拉取至少要省下多少 token 的重算
    才划算（未标定时为 ``None``），便于日志里一眼看出「是带宽不够，还是这段前缀本来就不值
    得」。

    未标定（``bandwidth_bytes_per_s`` 或 ``prefill_tokens_per_s`` ≤ 0）时 ``fetch`` /
    ``recompute`` 是 ``inf``：既算不出阈值，也不该假装能替调用方做决定 —— 一律按「不拉」
    返回，等价于退化成重算。此前这里会 `int(inf)` / `int(nan)` 直接抛
    OverflowError/ValueError。
    """
    fetch = self.fetch_seconds(nbytes)
    recompute = self.recompute_seconds(saved_tokens)
    if not math.isfinite(fetch) or not math.isfinite(recompute):
      return False, {
        "fetch_ms": fetch * 1e3,
        "recompute_ms": recompute * 1e3,
        "saved_tokens": saved_tokens,
        "min_saved_tokens": None,
        "nbytes": nbytes,
      }
    worth = fetch * self.margin <= recompute
    min_tokens = int(fetch * self.prefill_tokens_per_s * self.margin + 0.999)
    return worth, {
      "fetch_ms": fetch * 1e3,
      "recompute_ms": recompute * 1e3,
      "saved_tokens": saved_tokens,
      "min_saved_tokens": min_tokens,
      "nbytes": nbytes,
    }

  def min_saved_tokens(self, nbytes: float) -> int | None:
    """这份数据至少要能省下多少 token 的重算，拉取才划算；未标定时返回 ``None``。"""
    fetch = self.fetch_seconds(nbytes)
    if not math.isfinite(fetch):
      return None
    return int(fetch * self.prefill_tokens_per_s * self.margin + 0.999)

  def best_prefetch_tokens(self, bytes_per_token: float, available_tokens: int) -> int:
    """KV 逐 token 计价时，预取到多深仍然划算。

    KV 的字节数随深度线性增长，因此「拉 K 个 token」与「重算 K 个 token」是常数比较：
    只要 ``bytes_per_token / bandwidth < 1 / prefill_tokens_per_s``，预取得越深越好
    （受 ``available_tokens`` 限制）；否则一个 token 都不值得拉。
    """
    if bytes_per_token <= 0 or self.bandwidth_bytes_per_s <= 0:
      return 0
    per_token_fetch = self.fetch_seconds(bytes_per_token)
    per_token_recompute = self.recompute_seconds(1)
    if per_token_fetch * self.margin > per_token_recompute:
      return 0
    return int(available_tokens)


def model_from_engine(
  *,
  bandwidth_bytes_per_s: float,
  prefill_tokens_per_s: float,
  margin: float = 1.0,
) -> PrefetchCostModel:
  """方便调用的构造器（引擎侧只传标定值）。"""
  return PrefetchCostModel(
    bandwidth_bytes_per_s=float(bandwidth_bytes_per_s),
    prefill_tokens_per_s=float(prefill_tokens_per_s),
    margin=float(margin),
  )


__all__ = ["PrefetchCostModel", "model_from_engine"]
