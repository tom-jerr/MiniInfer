"""HiCache 代价模型：「拉一份」还是「重算一段」，以及预取到多深，纯 CPU。

这是 KV/状态外置的唯一判据（``Swap`` vs ``Recompute``），所以边界必须钉住：
``should_fetch`` 与 ``min_saved_tokens`` 必须自洽，``margin`` 必须真的改变决策，
带宽为 0（未标定）时必须退化成「不拉」而不是崩溃或乱拉。
"""

from miniinfer.kvcache.prefetch import PrefetchCostModel, model_from_engine

BW = 6e9  # 6 GB/s：与 MINIINFER_HICACHE_BW_GBPS 默认值同量级
TPS = 6000.0  # 6k tok/s prefill


def _model(margin: float = 1.0) -> PrefetchCostModel:
  return PrefetchCostModel(bandwidth_bytes_per_s=BW, prefill_tokens_per_s=TPS, margin=margin)


def test_fetch_wins_when_the_bytes_cost_less_than_the_recompute():
  m = _model()
  # 6 MB / 6 GB/s = 1 ms；6000 token / 6000 tok/s = 1 s
  worth, detail = m.should_fetch(6e6, 6000)
  assert worth is True
  assert detail["nbytes"] == 6e6 and detail["saved_tokens"] == 6000
  assert detail["fetch_ms"] < detail["recompute_ms"]


def test_the_decision_flips_exactly_at_the_break_even():
  m = _model()
  # 拉 6 MB = 1 ms；重算 6 token = 1 ms ⇒ 边界上算「值得」（<=），5 token 不值得
  assert m.should_fetch(6e6, 6)[0] is True
  assert m.should_fetch(6e6, 5)[0] is False
  assert m.min_saved_tokens(6e6) == 6


def test_should_fetch_agrees_with_min_saved_tokens():
  m = _model()
  for nbytes in (512 << 10, 6 << 20, 50 << 20):
    floor = m.min_saved_tokens(nbytes)
    assert m.should_fetch(nbytes, floor)[0] is True
    assert m.should_fetch(nbytes, floor - 1)[0] is False


def test_margin_can_veto_a_decision_at_the_boundary():
  cheap = _model()
  strict = _model(margin=2.0)
  assert cheap.should_fetch(6e6, 6)[0] is True
  assert strict.should_fetch(6e6, 6)[0] is False
  assert strict.should_fetch(6e6, 12)[0] is True
  assert strict.min_saved_tokens(6e6) == 12


def test_uncalibrated_bandwidth_degrades_to_recompute():
  m = PrefetchCostModel(bandwidth_bytes_per_s=0.0, prefill_tokens_per_s=TPS)
  assert m.fetch_seconds(1 << 20) == float("inf")
  assert m.should_fetch(1, 10**6)[0] is False


def test_best_prefetch_tokens_is_all_or_nothing_per_token():
  m = _model()
  # 盈亏点：每 token 6 GB/s ÷ 6000 tok/s = 1 MB/token
  assert m.best_prefetch_tokens(1024.0, 4096) == 4096      # 1 KB/token：越深越好
  assert m.best_prefetch_tokens(512 << 10, 4096) == 4096   # 512 KB/token：仍划算
  assert m.best_prefetch_tokens(1 << 20, 4096) == 0        # 1 MiB/token：已越过盈亏点
  assert m.best_prefetch_tokens(2 << 20, 4096) == 0        # 2 MB/token：一个 token 都不拉
  # margin=2 把 512 KB/token 也判成不划算（此时它不再是「只要不更慢就拉」）
  assert _model(margin=2.0).best_prefetch_tokens(512 << 10, 4096) == 0
  assert _model(margin=2.0).best_prefetch_tokens(256 << 10, 4096) == 4096


def test_degenerate_inputs_do_not_raise():
  """未标定（或空对象）时既不能崩，也不能悄悄做出「值得拉」的判断。"""
  m = _model()
  assert m.best_prefetch_tokens(0.0, 4096) == 0
  assert m.best_prefetch_tokens(1024.0, 0) == 0

  uncalibrated = PrefetchCostModel(bandwidth_bytes_per_s=0.0, prefill_tokens_per_s=TPS)
  worth, detail = uncalibrated.should_fetch(1 << 20, 10**6)
  assert worth is False
  assert detail["min_saved_tokens"] is None
  assert uncalibrated.min_saved_tokens(1 << 20) is None

  zero = PrefetchCostModel(bandwidth_bytes_per_s=0.0, prefill_tokens_per_s=0.0)
  assert zero.should_fetch(1, 1)[0] is False
  assert zero.min_saved_tokens(1) is None


def test_model_from_engine_forwards_the_calibration():
  m = model_from_engine(bandwidth_bytes_per_s=BW, prefill_tokens_per_s=TPS, margin=3.0)
  assert isinstance(m, PrefetchCostModel)
  assert m.margin == 3.0
  assert m.should_fetch(6e6, 18)[0] is True
  assert m.should_fetch(6e6, 17)[0] is False
