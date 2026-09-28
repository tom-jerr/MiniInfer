import pytest
import torch

from kernels import is_available, store_kv_cache, vector_add

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available() or not is_available(),
  reason="compiled MiniInfer CUDA kernels are unavailable",
)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("shape", [(1, 8, 128), (17, 3, 65)])
def test_store_kv_cache(dtype, index_dtype, shape):
  tokens, heads, head_dim = shape
  capacity = 64
  indices = torch.randperm(capacity, device="cuda")[:tokens].to(index_dtype)
  key = torch.randn(shape, device="cuda", dtype=dtype)
  value = torch.randn_like(key)
  key_cache = torch.zeros((capacity, heads, head_dim), device="cuda", dtype=dtype)
  value_cache = torch.zeros_like(key_cache)

  store_kv_cache(key_cache, value_cache, indices, key, value)

  torch.testing.assert_close(key_cache[indices.long()], key)
  torch.testing.assert_close(value_cache[indices.long()], value)


def test_store_kv_cache_uses_current_stream():
  stream = torch.cuda.Stream()
  key = torch.empty((8, 8, 128), device="cuda", dtype=torch.bfloat16)
  value = torch.empty_like(key)
  key_cache = torch.zeros((32, 8, 128), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.zeros_like(key_cache)
  indices = torch.arange(8, device="cuda", dtype=torch.int32) + 3

  with torch.cuda.stream(stream):
    key.fill_(4)
    value.fill_(7)
    store_kv_cache(key_cache, value_cache, indices, key, value)
  torch.cuda.current_stream().wait_stream(stream)

  torch.testing.assert_close(key_cache[indices.long()], torch.full_like(key, 4))
  torch.testing.assert_close(value_cache[indices.long()], torch.full_like(value, 7))


def test_store_kv_cache_qkv_split_views():
  tokens = 8
  qkv = torch.randn((tokens, (16 + 8 + 8) * 128), device="cuda", dtype=torch.bfloat16)
  _, key_flat, value_flat = qkv.split([16 * 128, 8 * 128, 8 * 128], dim=-1)
  key = key_flat.view(tokens, 8, 128)
  value = value_flat.view(tokens, 8, 128)
  assert not key.is_contiguous()
  assert not value.is_contiguous()
  key_cache = torch.zeros((32, 8, 128), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.zeros_like(key_cache)
  indices = torch.arange(tokens, device="cuda", dtype=torch.int32) + 3

  store_kv_cache(key_cache, value_cache, indices, key, value)

  torch.testing.assert_close(key_cache[indices.long()], key)
  torch.testing.assert_close(value_cache[indices.long()], value)


def test_store_kv_cache_cuda_graph_replay():
  key = torch.randn((4, 8, 128), device="cuda", dtype=torch.bfloat16)
  value = torch.randn_like(key)
  key_cache = torch.zeros((16, 8, 128), device="cuda", dtype=torch.bfloat16)
  value_cache = torch.zeros_like(key_cache)
  indices = torch.tensor([2, 4, 6, 8], device="cuda", dtype=torch.int32)
  graph = torch.cuda.CUDAGraph()

  store_kv_cache(key_cache, value_cache, indices, key, value)
  torch.cuda.synchronize()
  with torch.cuda.graph(graph):
    store_kv_cache(key_cache, value_cache, indices, key, value)

  key.fill_(9)
  value.fill_(11)
  graph.replay()
  torch.cuda.synchronize()
  torch.testing.assert_close(key_cache[indices.long()], torch.full_like(key, 9))
  torch.testing.assert_close(value_cache[indices.long()], torch.full_like(value, 11))


def test_vector_add():
  lhs = torch.randn(4096, device="cuda", dtype=torch.float16)
  rhs = torch.randn_like(lhs)
  torch.testing.assert_close(vector_add(lhs, rhs), lhs + rhs)
