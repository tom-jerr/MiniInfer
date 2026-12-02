"""TierQoS（传输预算）与 TTL（按换出轮次计龄）：P3/P4 的收尾两项。

为什么需要它们：端侧换出/回填和前台请求抢同一条总线，搬运必须先向预算要令牌；而
「写下去很久没被读」的对象应当自己过期，否则 L2/L3 会被历史垃圾占住（实测 92 次 spill
里有 43 次被驱逐，其中一部分就是这种）。两者都默认关闭，只在显式配置时生效。
"""

import pytest

from miniinfer.kvcache.state_pool import HybridStateSpec, StatePool
from miniinfer.kvcache.tier_io import TokenBucket


def _spec(layers=2, heads=2, key_dim=4, value_dim=4, conv_dim=8, kernel=4) -> HybridStateSpec:
  return HybridStateSpec(
    num_layers=layers,
    num_value_heads=heads,
    key_head_dim=key_dim,
    value_head_dim=value_dim,
    conv_dim=conv_dim,
    conv_kernel=kernel,
  )


class _Clock:
  def __init__(self) -> None:
    self.now = 0.0

  def __call__(self) -> float:
    return self.now

  def advance(self, seconds: float) -> None:
    self.now += seconds


def test_token_bucket_grants_refills_and_denies():
  clock = _Clock()
  bucket = TokenBucket(1000.0, burst_bytes=1000.0, clock=clock)
  assert bucket.take(1000) is True
  assert bucket.take(1) is False, "刚取完就再要：不够"
  assert bucket.denied == 1 and bucket.granted == 1

  clock.advance(0.5)  # 按 1000 B/s 补 500
  assert bucket.take(500) is True
  assert bucket.take(1) is False

  clock.advance(10.0)  # 补满到 burst 上限（不是无限累积）
  assert bucket.tokens == pytest.approx(1000.0)
  assert bucket.take(1000) is True


def test_token_bucket_rejects_degenerate_rates():
  with pytest.raises(ValueError):
    TokenBucket(0.0)
  with pytest.raises(ValueError):
    TokenBucket(-1.0)


def test_qos_budget_makes_spill_yield_instead_of_competing():
  """预算见底时转出让路（返回 None 并计数），而不是把前台挤下去。"""
  import torch

  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(2)
  host.qos = TokenBucket(1.0, burst_bytes=1.0, clock=_Clock())  # 预算几乎为零
  slot = pool.snapshot([torch.zeros(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim) for _ in range(spec.num_layers)],
                       [torch.zeros(spec.conv_dim, spec.conv_kernel) for _ in range(spec.num_layers)])
  assert slot is not None

  assert host.spill(pool, slot) is None
  assert host.qos_throttled == 1 and host.spills == 0


def test_ttl_expires_flash_objects_by_spill_epochs(tmp_path):
  """TTL 主要作用在 L3：L2 的槽会被分配器按 LRU 复用，L3（append-only）才会累积。"""
  import torch

  from miniinfer.kvcache.tier_io import FlashExtentStore

  spec = _spec()
  pool = StatePool(spec, num_slots=2, device="cpu")
  states = [torch.zeros(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim)
            for _ in range(spec.num_layers)]
  conv = [torch.zeros(spec.conv_dim, spec.conv_kernel) for _ in range(spec.num_layers)]
  first = pool.snapshot(states, conv)
  second = pool.snapshot(states, conv)
  assert first is not None and second is not None

  with FlashExtentStore(tmp_path / "l3") as store:
    host = pool.enable_host_tier(2, flash=store)
    host.ttl_spills = 2
    assert host.spill_to_flash(pool, first) is not None       # epoch 1
    for _ in range(3):
      host.spill_to_flash(pool, second)                       # epochs 2..4
    assert host.flash_handles() == 4
    host._epoch += 2  # 又过了两轮换出：三条老记录的年龄变成 5/4/3 > ttl(2)，最新那条是 2

    removed = host.expire_stale()
    assert removed == 3, "跨过 TTL 的三条老记录应当过期，最新那条留下"
    assert host.ttl_expired == 3 and host.flash_handles() == 1


def test_ttl_keeps_pinned_l2_objects():
  """被引用的 L2 对象不能过期（在飞请求可能正要读它）。"""
  import torch

  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(2)
  host.ttl_spills = 1
  slot = pool.snapshot([torch.zeros(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim)
                        for _ in range(spec.num_layers)],
                       [torch.zeros(spec.conv_dim, spec.conv_kernel) for _ in range(spec.num_layers)])
  host_slot = host.spill(pool, slot)
  assert host_slot is not None
  host.acquire(host_slot)
  host._epoch += 10

  assert host.expire_stale() == 0
  assert host.object_for_slot(host_slot) is not None

  host.release(host_slot)
  assert host.expire_stale() == 1
  assert host.object_for_slot(host_slot) is None


def test_ttl_is_off_by_default():
  import torch

  spec = _spec()
  pool = StatePool(spec, num_slots=1, device="cpu")
  host = pool.enable_host_tier(2)
  assert host.ttl_spills == 0 and host.qos is None
  slot = pool.snapshot([torch.zeros(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim) for _ in range(spec.num_layers)],
                       [torch.zeros(spec.conv_dim, spec.conv_kernel) for _ in range(spec.num_layers)])
  host_slot = host.spill(pool, slot)
  host._epoch += 10_000  # 就算轮次走得很远
  assert host.expire_stale() == 0, "默认不做过期"
  assert host.object_for_slot(host_slot) is not None
