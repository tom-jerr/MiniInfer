"""Host extent arena: 字节粒度的首次适配 + 合并 + 陈旧句柄拒绝（纯 CPU）。

L2 的容量权威为什么要从「一组等长 pinned 缓冲」换成字节 arena：状态快照与 KV 页 envelope
大小不同，而一段 KV 又是 `k × envelope`；字节 arena 让同一条缓冲装下两类对象（方案 P1）。
这里的测试同时钉住「碎片化时如实返回 None」——宁可说满，也不要悄悄覆盖别人的字节。
"""

import pytest

from miniinfer.kvcache.tier_io import HostExtentArena


def _arena(capacity: int = 1024, **kwargs) -> HostExtentArena:
  return HostExtentArena(capacity, **kwargs)


def test_allocate_is_aligned_and_extents_do_not_overlap():
  arena = _arena()
  first = arena.allocate(100)
  second = arena.allocate(200)
  assert first is not None and second is not None
  assert first.offset % arena.align == 0 and second.offset % arena.align == 0
  assert first.nbytes == 104 and second.nbytes == 200  # 100 向上对齐到 8 的倍数
  assert first.offset + first.nbytes <= second.offset

  # arena 不清零（是缓存缓冲，读之前一定先写）：用不同的值证明两个 extent 不共享字节
  arena.view(first)[:] = 7
  arena.view(second)[:] = 9
  assert bool((arena.view(first) == 7).all())
  assert bool((arena.view(second) == 9).all()), "两个 extent 不得互相踩"
  assert arena.used_bytes() == 304 and arena.free_bytes() == 1024 - 304


def test_release_coalesces_back_to_one_run():
  arena = _arena()
  extents = [arena.allocate(256) for _ in range(3)]
  assert all(e is not None for e in extents)
  assert arena.largest_free_run() == 1024 - 768

  for extent in (extents[1], extents[0], extents[2]):  # 乱序释放也要合并
    arena.release(extent)
  assert arena.free_bytes() == 1024
  assert arena.largest_free_run() == 1024, "释放后必须合并成一整段"
  assert arena.fragmentation() == 0.0
  assert arena.allocate(1024) is not None


def test_fragmentation_reports_an_honest_full():
  """空闲字节够、但没有**单段**够长时必须返回 None，并把碎片率报出来。"""
  arena = _arena()
  empty = [arena.allocate(512), arena.allocate(512)]
  assert all(empty)
  for extent in empty:
    arena.release(extent)
  assert arena.fragmentation() == 0.0, "全空时没有碎片"

  # 造真正的碎片：头尾放掉，中间那 256B 拿住 ⇒ 两个空段（512 + 256），最大段只有 512
  head = arena.allocate(512)
  mid = arena.allocate(256)
  tail = arena.allocate(256)
  assert head and mid and tail
  arena.release(head)
  arena.release(tail)

  assert arena.free_bytes() == 768 and arena.largest_free_run() == 512
  assert arena.allocate(1024) is None, "没有单段 1024B ⇒ 如实说满（哪怕空闲字节够）"
  assert arena.stats["misses"] >= 1
  assert 0.3 < arena.fragmentation() < 0.4
  assert arena.allocate(512) is not None, "够大的那一段仍然能用"


def test_resize_in_place_shrinks_and_frees_the_tail():
  arena = _arena()
  first = arena.allocate(256)
  second = arena.allocate(256)
  assert first is not None and second is not None
  before_free = arena.free_bytes()

  smaller = arena.resize_in_place(first, 64)
  assert smaller.offset == first.offset and smaller.nbytes == 64
  assert arena.free_bytes() == before_free + (256 - 64), "尾部字节应回到空闲表"
  with pytest.raises(ValueError, match="unknown or released extent"):
    arena.view(first)  # 旧句柄作废（防 ABA）

  # 长大不行（压缩只会变小）
  with pytest.raises(ValueError, match="只能缩小"):
    arena.resize_in_place(smaller, 512)
  assert arena.view(smaller).numel() == 64


def test_stale_or_released_handles_are_rejected():
  arena = _arena()
  extent = arena.allocate(64)
  assert extent is not None
  arena.release(extent)
  with pytest.raises(ValueError, match="unknown or released extent"):
    arena.view(extent)
  with pytest.raises(ValueError, match="unknown or released extent"):
    arena.release(extent)

  # extent_id 单调递增：新分配的句柄不会与旧的相同（防 ABA）
  again = arena.allocate(64)
  assert again is not None and again.extent_id != extent.extent_id


def test_view_bounds_are_checked():
  arena = _arena()
  extent = arena.allocate(32)
  with pytest.raises(ValueError, match="越界"):
    arena.view(extent, offset=32, nbytes=1)
  with pytest.raises(ValueError, match="越界"):
    arena.view(extent, offset=-1)
  assert arena.view(extent, offset=8, nbytes=8).numel() == 8


def test_degenerate_arguments_are_rejected():
  with pytest.raises(ValueError):
    HostExtentArena(0)
  with pytest.raises(ValueError):
    HostExtentArena(1024, align=3)
  arena = _arena()
  with pytest.raises(ValueError):
    arena.allocate(0)


def test_arena_can_be_backed_by_device_memory_for_tests():
  """``device=`` 只是给单测用的小口子（默认是 pinned host）。"""
  arena = HostExtentArena(256, device="cpu")
  extent = arena.allocate(128)
  assert extent is not None and arena.view(extent).numel() == 128
  assert not arena.buffer.is_pinned()
