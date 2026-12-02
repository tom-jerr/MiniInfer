"""KV 页组换出/回填（方案 P2）：整页 envelope 先出后进必须逐字节一致。

这里测的是机制本身（页主序 ⇒ 一页是紧凑 envelope ⇒ 可以整体搬走）：
offload 把页字节写进 host arena 并在目录里登记成 kind=kv 的对象；restore 落进**新页**。
真正「什么时候换出」由引擎的 evict/materialize 环节决定，不在本文件的职责里。
"""

import pytest
import torch

from miniinfer.kvcache.kv_tier import KvRunTier
from miniinfer.kvcache.memory_pool import MHAKVCacheStorage

PAGE = 16
PAGES = 4


def _storage() -> MHAKVCacheStorage:
  return MHAKVCacheStorage(
    size=PAGE * PAGES,
    page_size=PAGE,
    num_layers=2,
    num_heads=2,
    head_dim=8,
    dtype=torch.float16,
    device="cuda" if torch.cuda.is_available() else "cpu",
  )


def _fill_page(storage: MHAKVCacheStorage, page: int, value: float) -> None:
  device = storage.page_envelope(1).device if hasattr(storage, "page_envelope") else "cpu"
  loc = torch.arange(page * PAGE, (page + 1) * PAGE, device=device)
  k = torch.full((PAGE, 2, 8), value, dtype=torch.float16, device=device)
  v = torch.full((PAGE, 2, 8), value + 0.5, dtype=torch.float16, device=device)
  storage.set_kv_buffer(0, loc, k, v)


def test_kv_tier_requires_a_single_stream():
  """栅栏契约：overlap（多 stream）下必须拒绝开启，直到 event 栅栏接进来。"""
  from miniinfer.kvcache.kv_tier import kv_tier_available

  allowed, why = kv_tier_available(enable_overlap=True)
  assert allowed is False and "event" in why
  allowed, why = kv_tier_available(enable_overlap=False)
  assert allowed is True and why == ""


def test_kv_run_requires_a_page_major_layout(monkeypatch):
  monkeypatch.setenv("MINIINFER_KV_LAYOUT", "layer_major")
  with pytest.raises(ValueError, match="页主序"):
    KvRunTier(_storage(), num_pages=2)


def test_kv_run_offload_and_restore_is_byte_exact():
  storage = _storage()
  assert storage.page_is_compact(), "页主序下整页才是一条紧凑 envelope"
  _fill_page(storage, 1, 1.0)
  _fill_page(storage, 2, 2.0)
  original = [storage.page_envelope(page).clone() for page in (1, 2)]

  runs = KvRunTier(storage, num_pages=4)
  assert runs.bytes_per_page() == storage.page_envelope_bytes()
  assert runs.free_pages() == 4
  handle = runs.offload([1, 2], [0x11, 0x22])
  assert handle is not None
  assert runs.free_pages() == 2 and runs.stats()["offloads"] == 1
  assert runs.batch_exists([0x11, 0x22, 0x33]) == 2, "从头部连续两页"
  assert runs.batch_exists([0x22]) == 1

  # 模拟设备页被分配器拿走：抹掉原页，再恢复到「新分配」的页 3/4
  for page in (1, 2):
    storage.page_envelope(page).zero_()
  runs.restore(handle, [3, 4])
  for want, page in zip(original, (3, 4)):
    assert torch.equal(want, storage.page_envelope(page)), "换出/回填必须逐字节一致"
  assert runs.stats()["restores"] == 1

  runs.release(handle)
  assert runs.stats()["runs"] == 0 and runs.free_pages() == 4


def test_kv_run_refuses_rather_than_splitting_a_run():
  storage = _storage()
  runs = KvRunTier(storage, num_pages=2)
  assert runs.has_room(2) is True
  assert runs.offload([1, 2, 3], [1, 2, 3]) is None
  assert runs.stats()["refusals"] == 1
  assert runs.stats()["runs"] == 0, "容量不够时宁可不动，也不要搬一半"


def test_kv_run_restore_checks_the_page_count():
  storage = _storage()
  _fill_page(storage, 1, 1.0)
  runs = KvRunTier(storage, num_pages=4)
  handle = runs.offload([1], [0xAB])
  assert handle is not None
  with pytest.raises(ValueError, match="恢复需要 1 页"):
    runs.restore(handle, [2, 3])
  with pytest.raises(ValueError, match="unknown KV run handle"):
    runs.restore(999, [2])


def test_packed_kv_requires_explicit_quality_permission():
  storage = _storage()
  with pytest.raises(ValueError, match="quality_permitted"):
    KvRunTier(storage, num_pages=4, codec="int4")
  with pytest.raises(ValueError, match="no INT2"):
    KvRunTier(storage, num_pages=4, codec="int2", quality_permitted=True)


@pytest.mark.parametrize("codec,max_error", [("int8", 0.03), ("int4", 0.35)])
def test_packed_cold_kv_uses_real_bytes_and_restores_original_dtype(codec,max_error):
  storage = _storage()
  _fill_page(storage, 1, 1.25)
  _fill_page(storage, 2, -2.0)
  original = [storage.page_envelope(page).clone() for page in (1, 2)]
  runs = KvRunTier(storage, num_pages=4, codec=codec, quality_permitted=True, quant_group=8)
  assert runs.bytes_per_page() < storage.page_envelope_bytes()
  raw_capacity = 4 * storage.page_envelope_bytes()
  assert runs.stats()["capacity_pages"] == raw_capacity // runs.bytes_per_page()
  handle = runs.offload([1, 2], [0x31, 0x32])
  assert handle is not None
  for page in (3, 4):
    storage.page_envelope(page).zero_()
  runs.restore(handle, [3, 4])
  for want,page in zip(original,(3,4)):
    got=storage.page_envelope(page)
    assert got.dtype==want.dtype
    assert float((got.float()-want.float()).abs().max()) <= max_error
  stats=runs.stats()
  assert stats["codec"]==codec and stats["stored_bytes_per_page"]==runs.bytes_per_page()
  assert stats["bytes_per_page"]==runs.bytes_per_page()
  assert stats["raw_bytes_per_page"]==storage.page_envelope_bytes()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 流/事件")
def test_async_offload_is_not_hittable_until_the_bytes_land():
  """异步换出：D2H 落地前目录里是 ``writing``（按定义不可命中），回填会自己等这一次拷贝。"""
  from miniinfer.kvcache.transfer import TransferEngine

  storage = _storage()
  _fill_page(storage, 1, 1.0)
  _fill_page(storage, 2, 2.0)
  original = [storage.page_envelope(page).clone() for page in (1, 2)]
  engine = TransferEngine(enabled=True)
  runs = KvRunTier(storage, num_pages=4, transfers=engine)
  assert runs.transfers_active()

  handle = runs.offload([1, 2], [0x11, 0x22])
  assert handle is not None
  assert runs.pending_runs() == 1 and runs.stats()["deferred"] == 1
  assert runs.batch_exists([0x11, 0x22]) == 0, "writing 的对象不得被命中（链式命中要跳过在飞 run）"
  assert runs._dir.batch_exists([0x22]) == 0, "目录里也是 writing（链尾键尚不可命中）"

  runs.restore(handle, [3, 4])  # 命中路径自己等落地，不需要调用方先 sync
  for want, page in zip(original, (3, 4)):
    assert torch.equal(want, storage.page_envelope(page)), "等落地后必须逐字节一致"
  assert runs.pending_runs() == 0 and runs.stats()["commit_waits"] == 1
  assert runs.batch_exists([0x11, 0x22]) == 2, "落地后必须按链式语义整段可命中"
  assert runs._dir.batch_exists([0x22]) == 1, "链尾键此刻在目录里可命中"

  runs.release(handle)
  assert runs.stats()["runs"] == 0 and runs.free_pages() == 4
