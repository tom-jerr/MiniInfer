"""int8 KV（per-(slot, kv_head) absmax scale）的存储路径与容量口径。

引擎路径 = 独立 KV 池（统一池没有 scale 平面）+ MiniInfer 自己的 paged int8 内核 +
eager only；这里只钉住「写入量化」「scale 平面」「容量记账」「行宽约束」四条，
attention 正确性由 kernels 单测与端到端 smoke 覆盖。
"""

import types

import pytest
import torch

from miniinfer.kvcache.memory_pool import MHAKVCacheStorage
from miniinfer.utils.memory_utils import get_kv_cache_bytes_per_token

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA")

PAGE_SIZE = 16


def _storage(**overrides) -> MHAKVCacheStorage:
  kwargs = dict(
    size=4 * PAGE_SIZE,
    page_size=PAGE_SIZE,
    num_layers=1,
    num_heads=2,
    head_dim=64,
    dtype=torch.float16,
    device="cuda",
  )
  kwargs.update(overrides)
  return MHAKVCacheStorage(**kwargs)


def test_int8_store_quantizes_and_writes_scales():
  """写入 int8 KV：行按 absmax/127 量化，scale 落在 (slot, head) 平面上。"""
  storage = _storage(kv_dtype=torch.int8)
  k_scales, v_scales = storage.get_kv_scales(0)
  assert k_scales.shape == (4 * PAGE_SIZE + PAGE_SIZE, 2)
  assert v_scales.dtype == torch.float32

  torch.manual_seed(0)
  cache_k = torch.randn(2, 2, 64, dtype=torch.float16, device="cuda")
  cache_v = torch.randn(2, 2, 64, dtype=torch.float16, device="cuda")
  loc = torch.tensor([PAGE_SIZE, PAGE_SIZE + 1], dtype=torch.int64, device="cuda")
  storage.set_kv_buffer(0, loc, cache_k, cache_v)

  k_cache, v_cache = storage.get_kv_buffer(0)
  assert (k_cache.dtype, v_cache.dtype) == (torch.int8, torch.int8)
  # 反量化回来应当逼近原值（int8 台阶 = amax/254）。
  k_rows = k_cache[loc].float() * k_scales[loc].unsqueeze(-1)
  v_rows = v_cache[loc].float() * v_scales[loc].unsqueeze(-1)
  assert torch.allclose(k_rows, cache_k.float(), atol=0.02)
  assert torch.allclose(v_rows, cache_v.float(), atol=0.02)


def test_int8_kv_bytes_per_token_counts_the_scale_plane():
  """容量口径必须含 fp32 scale 平面（K/V 各一份），否则预算超发。"""
  config = types.SimpleNamespace(
    dtype=torch.float16,
    kv_cache_dtype="int8",
    text_hf_config=types.SimpleNamespace(
      num_hidden_layers=2,
      num_key_value_heads=4,
      head_dim=64,
      # memory_utils 的 head_dim 回退表达式会被 eager 求值，属性必须存在
      hidden_size=256,
      num_attention_heads=4,
    ),
  )
  assert get_kv_cache_bytes_per_token(config) == 2 * 2 * 4 * 64 * 1 + 2 * 2 * 4 * 4


def test_int8_requires_16_byte_rows():
  """int8 store 按 16 字节向量化寻址：行宽不整除会读越界，必须在构造期拦下。"""
  with pytest.raises(ValueError, match="16"):
    _storage(kv_dtype=torch.int8, num_heads=1, head_dim=8)
