"""`store_kv_cache` 的布局契约：目标张量可以带 stride（page-major），但必须按 stride 寻址。

守的回归：内核若退回"目标按每 token 紧凑块寻址"的假设，写 page-major 视图时会**写脏同 token 内
相邻层的行**（或写到别的 token 上）——token 看起来"存进去了"，实际是错的。
"""

import pytest
import torch

from kernels.ops import store_kv_cache

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")


def _page_major(N, L, H, D, dtype):
  row = H * D
  stride0 = 2 * L * row
  buf = torch.zeros(N * stride0, dtype=dtype, device="cuda")
  ks = [torch.as_strided(buf, (N, H, D), (stride0, D, 1), l * row) for l in range(L)]
  vs = [torch.as_strided(buf, (N, H, D), (stride0, D, 1), (l + L) * row) for l in range(L)]
  return buf, ks, vs


@pytest.mark.parametrize("head_dim", [8, 6])  # 8: 向量化路径；6: 行宽不是 16B 倍数 -> 字节回退路径
def test_strided_destination_matches_packed_and_leaves_neighbours_clean(head_dim):
  L, H, D, N, T = 3, 2, head_dim, 64, 16
  dtype = torch.float16
  packed_k = torch.zeros(N, H, D, dtype=dtype, device="cuda")
  packed_v = torch.zeros_like(packed_k)
  buf, ks, vs = _page_major(N, L, H, D, dtype)
  key = torch.randn(T, H, D, dtype=dtype, device="cuda")
  val = torch.randn(T, H, D, dtype=dtype, device="cuda")
  idx = (torch.arange(T, device="cuda") * 3) % N

  store_kv_cache(packed_k, packed_v, idx, key, val)
  store_kv_cache(ks[0], vs[0], idx, key, val)

  # 同一批 (loc, 行) 的内容必须一致
  assert torch.equal(packed_k[idx], ks[0][idx])
  assert torch.equal(packed_v[idx], vs[0][idx])

  # V 行写到该到的地方
  assert torch.equal(vs[0][idx], val), "V 未按预期写入"
  # 邻层（同 token 内层间交织的另一层）必须保持为 0：写 K 不能碰到别的层，写 V 同理
  zero = torch.zeros(T, H, D, dtype=dtype, device="cuda")
  assert torch.equal(ks[1][idx], zero), "层 1 的 K 被写脏：目标未按 stride 寻址"
  assert torch.equal(vs[1][idx], zero), "层 1 的 V 被写脏：目标未按 stride 寻址"
  # 未被寻址的槽位也不该动
  touched = torch.zeros(N, dtype=torch.bool, device="cuda")
  touched[idx] = True
  rest = torch.arange(N, device="cuda")[~touched]
  assert torch.equal(ks[0][rest], torch.zeros(rest.numel(), H, D, dtype=dtype, device="cuda"))
