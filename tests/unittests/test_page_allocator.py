"""页分配器的页号约定（0 哨兵 / 1-based / 让位只追加 / free 过滤），纯 CPU。

这两处约定是「换出与回填不能和 allocator 打架」的地基（坑的来历见
``docs/统一池_分配管理_KV分页与状态槽.md`` §Step 3a）：

* ``grow_capacity`` 若从当前最高页号重发，会与 free 表撞车 —— ``alloc_extend`` 的唯一性
  断言会炸；
* ``free`` 若不丢 page 0 / 越界页号，哨兵会进入 free 表并被当成可用页发出，attention
  会读到填充页。

``get_num_new_pages`` 一并钉住：它是「这批请求要新开几页」的唯一算法，CPU 张量入参是
刻意约定（避免每步同步）。
"""

import pytest
import torch

from miniinfer.kvcache.memory_pool import PagedTokenAllocator, get_num_new_pages


def _alloc(size: int = 64, page_size: int = 16) -> PagedTokenAllocator:
  return PagedTokenAllocator(size=size, page_size=page_size, device="cpu")


def test_free_list_is_one_based_and_page_zero_is_a_sentinel():
  a = _alloc()
  assert int(a.free_pages.min()) == 1
  assert int(a.free_pages.max()) == a.num_pages
  issued = a.alloc(a.page_size)
  assert issued is not None and int(issued.min()) >= 1  # 页 0 永不发出


def test_alloc_returns_whole_pages_in_order_and_then_fails_honestly():
  a = _alloc(size=64, page_size=16)  # 页 1..4
  first = a.alloc(32)
  second = a.alloc(32)
  assert [int(x) for x in first] == list(range(16, 48))
  assert [int(x) for x in second] == list(range(48, 80))
  assert a.available_size() == 0
  assert a.alloc(16) is None  # 如实返回 None，而不是发出重复页号


def test_free_drops_the_sentinel_and_out_of_range_pages():
  """free 的入参是 token 位置（``loc // page_size`` 才是页号）。"""
  a = _alloc(size=64, page_size=16)
  a.alloc(64)  # free 表清空
  assert a.available_size() == 0

  # 0 -> page 0（哨兵）、5 -> page 0、999/1000 -> page 62（> num_pages）全部必须丢弃
  a.free(torch.tensor([0, 5, 999, 1000], dtype=torch.int64))
  assert len(a.free_pages) == 0, "哨兵或越界页号进入了 free 表"


def test_free_dedups_so_a_page_is_never_issued_twice():
  a = _alloc(size=64, page_size=16)
  a.alloc(64)
  a.free(torch.tensor([16, 16, 17], dtype=torch.int64))  # 同一个页 1 被释放三次
  assert sorted(a.free_pages.tolist()) == [1]

  assert [int(x) for x in a.alloc(16)] == list(range(16, 32))
  assert a.alloc(16) is None, "重复释放让同一页被发出了两次"


def test_free_group_batches_and_equals_immediate_frees():
  a = _alloc(size=64, page_size=16)
  a.alloc(48)  # 页 1..3 发出，剩 [4]
  assert sorted(a.free_pages.tolist()) == [4]

  a.begin_free_group()
  a.free(torch.tensor([16], dtype=torch.int64))  # 页 1
  a.free(torch.tensor([32], dtype=torch.int64))  # 页 2
  assert sorted(a.free_pages.tolist()) == [4], "批量模式下还没落回 free 表"

  a.end_free_group()
  assert sorted(a.free_pages.tolist()) == [1, 2, 4]
  assert a.available_size() == 48

  a.end_free_group()  # 幂等：重复 flush 不改变账本
  assert sorted(a.free_pages.tolist()) == [1, 2, 4]


def test_grow_capacity_appends_new_page_ids_without_recolliding():
  """让位扩容：新页号从 ``num_pages + 1`` 开始，旧页号一个都不重发。"""
  a = _alloc(size=64, page_size=16)  # 页 1..4
  assert a.grow_capacity(15) == 0, "不足一页不给容量"
  assert a.num_pages == 4 and len(a.free_pages) == 4

  assert a.grow_capacity(16) == 16
  assert a.num_pages == 5 and a.size == 80
  ids = a.free_pages.tolist()
  assert sorted(ids) == [1, 2, 3, 4, 5]
  assert len(ids) == len(set(ids)), "扩容重发了已有页号"

  # 按页向下取整，余数不产生半页
  assert a.grow_capacity(40) == 32
  assert a.num_pages == 7
  assert len(a.free_pages) == len(set(a.free_pages.tolist())) == 7


def test_extend_page_math_is_the_ceil_difference():
  seq = torch.tensor([48, 80], dtype=torch.int64)
  prefix = torch.tensor([16, 32], dtype=torch.int64)
  assert get_num_new_pages(seq, 16, prefix_lens=prefix) == 5  # (3-1) + (5-2)
  assert get_num_new_pages(torch.tensor([16]), 16, prefix_lens=torch.tensor([16])) == 0
  assert get_num_new_pages(torch.tensor([17]), 16, prefix_lens=torch.tensor([16])) == 1
  assert get_num_new_pages(torch.tensor([32]), 16, prefix_lens=torch.tensor([1])) == 1  # ceil(1/16)=1


def test_decode_page_math_counts_only_requests_starting_a_new_page():
  seq = torch.tensor([15, 16, 31, 32], dtype=torch.int64)
  assert get_num_new_pages(seq, 16, decode=True) == 2
  assert get_num_new_pages(torch.tensor([1, 2, 3]), 16, decode=True) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 张量验证 device 断言")
def test_cpu_only_contract_is_enforced():
  """入参必须是 CPU 张量：否则每步都会为「要开几页」付一次同步。"""
  with pytest.raises(AssertionError):
    get_num_new_pages(
      torch.tensor([16], device="cuda"), 16, prefix_lens=torch.tensor([0], device="cuda")
    )
