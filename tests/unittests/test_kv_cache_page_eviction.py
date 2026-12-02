"""A decode landing on a page boundary must evict evictable radix pages.

The check before allocating used to compare free *tokens* against the number of
decode tokens (one per request).  But a request whose resident length is a page
multiple pays a whole page for that single token: four boundary decodes need
four pages even though they carry four tokens.  With two free pages the
allocator returned ``None`` and the engine raised, even though the radix cache
held perfectly evictable pages.  The check now counts pages and evicts the
difference first.

This is the small-geometry version of the failure; the GSM8K workload hits it
after a few dozen prefix-heavy answers once the cache is full.
"""

import pytest
import torch

from miniinfer.kvcache.kv_cache_manager import KVCacheManager
from miniinfer.scheduler.scheduler_batch import Req, ScheduledBatch
from miniinfer.utils.sampling_params import SamplingParams

pytestmark = pytest.mark.skipif(
  not torch.cuda.is_available(), reason="the allocation kernels need a GPU"
)

PAGE_SIZE = 16
SIZE = 8 * PAGE_SIZE


@pytest.fixture
def manager():
  return KVCacheManager(
    size=SIZE,
    max_requests=8,
    max_context_len=256,
    num_layers=1,
    num_heads=1,
    head_dim=8,
    device="cuda",
    enable_prefix_cache=True,
    page_size=PAGE_SIZE,
    max_extend_tokens=256,
  )


def _cache_six_pages(manager: KVCacheManager) -> None:
  """Run one 96-token request and keep its pages in the radix cache."""
  token_ids = list(range(1, 6 * PAGE_SIZE + 1))
  req = Req(token_ids, SamplingParams(temperature=0.0, max_tokens=1))
  req.fill_ids = list(token_ids)
  req.output_ids = []
  req.prefix_indices = torch.empty(0, dtype=torch.int64, device="cuda")
  req.cache_protected_len = 0
  req.extend_input_len = len(token_ids)
  # What `prefix_for_waiting_req` does on a miss, including the lock.
  req.last_node = manager.prefix_cache.root
  manager.prefix_cache.inc_lock_ref(req.last_node)

  batch = ScheduledBatch(reqs=[req], device=torch.device("cuda"))
  manager.prepare_for_extend(batch)
  manager.release_request(req, is_insert=True)


def _decode_batch(manager: KVCacheManager, bs: int) -> ScheduledBatch:
  """``bs`` running requests whose resident length is exactly one page."""
  reqs = []
  for _ in range(bs):
    req = Req([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=4))
    req.output_ids = [7]
    reqs.append(req)

  batch = ScheduledBatch(reqs=reqs, device=torch.device("cuda"))
  pool_indices = manager.request_pool.alloc(bs)
  batch.req_pool_indices = torch.as_tensor(pool_indices, dtype=torch.int64, device="cuda")
  batch.seq_lens = torch.full((bs,), PAGE_SIZE, dtype=torch.int64, device="cuda")
  batch.seq_lens_cpu = torch.full((bs,), PAGE_SIZE, dtype=torch.int64)
  return batch


def test_a_boundary_decode_evicts_before_allocating(manager):
  _cache_six_pages(manager)
  assert manager.token_allocator.available_size() == 2 * PAGE_SIZE
  evictable_before = manager.prefix_cache.evictable_size()
  assert evictable_before == 6 * PAGE_SIZE

  batch = _decode_batch(manager, bs=4)
  # Four boundary decodes need four pages and only two are free: this used to
  # raise "Failed to allocate KV cache for decode batch".
  manager.prepare_for_decode(batch)

  assert len(set(batch.out_cache_loc.tolist())) == 4
  # The two missing pages came out of the radix cache, not out of thin air.
  assert manager.prefix_cache.evictable_size() < evictable_before
  assert manager.token_allocator.available_size() == 4 * PAGE_SIZE
