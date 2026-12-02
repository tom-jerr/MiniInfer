"""虚拟页 → 物理页的翻译与搬迁原语（统一池反向互借的前置件），CPU 可跑。

三条不变量：

1. 没有映射表时必须是**恒等且零拷贝**（返回原张量），否则热路径白付一次索引；
2. 装了映射表之后**负值必须原样保留** —— ``-1 // page_size == -1``、``-1 % page_size
   == page_size - 1``，直接翻译会把 padding / null block 变成合法位置，注意力就不再
   mask 它（见 ``translate_locs`` 的 docstring 与 AGENTS.md）；
3. ``migrate_pages`` 之后映射必须仍是**置换**，否则被释放再重发的虚拟页会与别的页共享
   同一物理页 —— 静默数据损坏。
"""

import pytest
import torch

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
    device="cpu",
  )


def test_translation_is_identity_and_zero_copy_without_a_map():
  s = _storage()
  locs = torch.arange(PAGE, dtype=torch.int64)
  assert s.translate_pages(locs) is locs
  assert s.translate_locs(locs) is locs


def test_page_map_translates_pages_and_keeps_in_page_offsets():
  s = _storage()
  s.set_page_map(torch.tensor([1, 0, 3, 2]))
  assert [int(x) for x in s.translate_pages(torch.tensor([0, 1, 2, 3]))] == [1, 0, 3, 2]
  locs = torch.tensor([0, 5, 15, 16, 31, 62])
  assert [int(x) for x in s.translate_locs(locs)] == [16, 21, 31, 0, 15, 46]


def test_negative_locations_survive_a_page_map():
  s = _storage()
  s.set_page_map(torch.tensor([3, 2, 1, 0]))
  # 混合输入：负值原样，正值按映射翻译
  locs = torch.tensor([-1, -2, -PAGE - 1, 0, 17])
  assert [int(x) for x in s.translate_locs(locs)] == [-1, -2, -PAGE - 1, 48, 33]


def test_page_map_builds_the_inverse_table():
  s = _storage()
  s.set_page_map(torch.tensor([2, 3, 0, 1]))
  assert [int(x) for x in s.page_map_inv] == [2, 3, 0, 1]
  assert torch.equal(s.page_map[s.page_map_inv], torch.arange(PAGES))


def test_migrate_pages_copies_the_bytes_and_keeps_a_permutation():
  s = _storage()
  s.set_page_map(torch.arange(PAGES))
  for layer in range(2):
    k, v = s.get_kv_buffer(layer)
    k[3 * PAGE : 4 * PAGE] = 7
    v[3 * PAGE : 4 * PAGE] = 9

  s.migrate_pages(torch.tensor([3]), torch.tensor([0]))

  # 虚拟页 3 的映射换到物理页 0，虚拟页 0 被换到源物理页 3（置换保持）
  assert [int(x) for x in s.page_map] == [3, 1, 2, 0]
  assert sorted(s.page_map.tolist()) == [0, 1, 2, 3]

  # 数据跟着虚拟页走：按映射读虚拟页 3 仍是 7/9，两层都搬了
  moved = s.translate_locs(torch.arange(3 * PAGE, 4 * PAGE))
  for layer in range(2):
    k, v = s.get_kv_buffer(layer)
    assert bool((k[moved] == 7).all()) and bool((v[moved] == 9).all())
    # 是拷贝而不是搬空：源物理页的内容保持原样
    assert bool((k[3 * PAGE : 4 * PAGE] == 7).all())
    assert bool((v[3 * PAGE : 4 * PAGE] == 9).all())


def test_migrate_pages_refuses_without_a_page_map():
  """没有映射表时虚拟页号就是物理偏移，搬迁只会把数据搞乱，必须显式拒绝。"""
  s = _storage()
  with pytest.raises(RuntimeError):
    s.migrate_pages(torch.tensor([1]), torch.tensor([2]))
