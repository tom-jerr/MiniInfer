"""Isolated CPU contract tests; candidate has not replaced production storage."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

module=importlib.import_module('miniinfer.kvcache.physical')


def build(**options):
  return module.PhysicalKVStorage(size=32,max_context_len=128,num_layers=2,
    num_heads=2,head_dim=8,device='cpu',page_size=16,**options)


def test_native_storage_constructs_only_kv_tensors():
  owner=build()
  forbidden={'token_allocator','request_pool','prefix_cache','kv_tier',
    'pinned_input_ids','pinned_decode_input_ids','pinned_req_pool_indices',
    'pinned_seq_lens','pinned_prefix_lens','pinned_extend_lens'}
  assert forbidden.isdisjoint(vars(owner))
  assert len(owner.storage.k_buffer)==2
  # Physical storage keeps the same sentinel and address convention.
  assert owner.storage.k_buffer[0].shape==(48,2,8)
  assert owner.storage.page_map is None
  assert owner.storage.get_kv_size_bytes()==2*2*48*2*8*2
  with pytest.raises(RuntimeError,match='native_block_table'):
    owner.get_page_table(SimpleNamespace(req_pool_indices=torch.tensor([0])),16)


def test_unified_views_and_state_ownership_are_preserved(monkeypatch):
  calls=[]
  state=object(); views=[object()]
  physical=object()
  monkeypatch.setattr(module,'MHAKVCacheStorage',lambda **kw:calls.append(kw) or physical)
  owner=build(state_pool=state,kv_views=views,kv_cache_dtype=torch.int8,kv_cache_scale=.125)
  assert owner.storage is physical and owner.state_pool is state
  assert calls[0]['kv_views'] is views
  assert calls[0]['kv_dtype'] is torch.int8 and calls[0]['kv_scale']==.125
  assert owner.dtype is torch.float16 and owner.kv_dtype is torch.int8
  owner.size=16
  assert owner.storage is physical  # Boundary bookkeeping never re-cuts tensors.


@pytest.mark.parametrize('physical',[False,True])
def test_storage_write_forwards_location_ownership_once(monkeypatch,physical):
  storage=SimpleNamespace(set_kv_buffer=Mock(),get_kv_buffer=Mock(return_value=('k','v')),
    get_kv_scales=Mock(return_value=None))
  monkeypatch.setattr(module,'MHAKVCacheStorage',lambda **kw:storage)
  owner=build(); loc,k,v=object(),object(),object()
  owner.set_kv_buffer(1,loc,k,v,loc_is_physical=physical)
  storage.set_kv_buffer.assert_called_once_with(1,loc,k,v,loc_is_physical=physical)
  assert owner.get_kv_buffer(1)==('k','v')
  assert owner.get_kv_scales(1)==(None,None)
  scales=(object(),object()); storage.get_kv_scales.return_value=scales
  assert owner.get_kv_scales(1) is scales


def test_capacity_hooks_are_execution_hooks_without_allocation(monkeypatch):
  monkeypatch.setattr(module,'MHAKVCacheStorage',lambda **kw:object())
  owner=build()
  callbacks=[Mock() for _ in range(3)]
  for field,callback in zip(['reclaim_hook','shrink_query','shrink_hook'],callbacks):
    assert getattr(owner,field) is None
    getattr(owner,'set_'+field)(callback)
    assert getattr(owner,field) is callback
    callback.assert_not_called()


@pytest.mark.parametrize('decode',[False,True])
@pytest.mark.parametrize('backend_name',['flashinfer','int8'])
def test_native_attention_metadata_never_uses_python_request_table(backend_name,decode):
  from miniinfer.scheduler.scheduler_batch import ForwardMode
  from miniinfer.layers.attention_backend.flashinfer_backend import FlashInferBackend
  from miniinfer.layers.attention_backend.int8_backend import Int8KVBackend
  owner=build()
  cls=FlashInferBackend if backend_name=='flashinfer' else Int8KVBackend
  backend=cls.__new__(cls);backend.kv_cache_mgr=owner;backend.device='cpu'
  backend.page_size=16;backend._metadata_epoch=0
  batch=SimpleNamespace(forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
    native_block_table=torch.tensor([[1],[2]],dtype=torch.int32),
    seq_lens=torch.tensor([5,9]),extend_seq_lens=torch.tensor([1,3]),max_seq_len=9,
    native_kv_indptr_cpu=torch.tensor([0,1,2],dtype=torch.int32),
    native_kv_indices=torch.tensor([1,2],dtype=torch.int32),
    native_kv_last_page_len_cpu=torch.tensor([5,9],dtype=torch.int32),
    native_qo_indptr_cpu=torch.tensor([0,1,4],dtype=torch.int32))
  backend.init_forward_metadata(batch)
  if backend_name=='flashinfer':
    assert backend.forward_metadata.paged_kv_indptr is batch.native_kv_indptr_cpu
    assert backend.forward_metadata.paged_kv_indices is batch.native_kv_indices
  else:
    assert backend.forward_metadata.page_table is batch.native_block_table
  assert not hasattr(owner,'request_pool')


@pytest.mark.parametrize('hybrid',[False,True])
@pytest.mark.parametrize('padded',[False,True])
def test_native_graph_replay_uses_physical_owner_without_python_request_table(hybrid,padded):
  from miniinfer.engine.hybrid_decode_graph import HybridDecodeGraphRunner
  from miniinfer.engine.cuda_graph_runner import CudaGraphRunner
  owner=build();bucket=2;actual=1 if padded else 2;calls=[]
  cls=HybridDecodeGraphRunner if hybrid else CudaGraphRunner
  runner=cls.__new__(cls);runner.kv_cache_mgr=owner;runner.page_size=16
  runner.capture_batch_sizes=[bucket];runner.pad_slot=2;runner.replays=0
  runner._get_padded_batch_size=lambda size:bucket
  runner.attn_backend=SimpleNamespace(
    update_native_cuda_graph_metadata=lambda batch,size:calls.append('metadata') or True,
    update_cuda_graph_metadata=Mock(side_effect=AssertionError('native update expected')))
  captured=SimpleNamespace(input_ids=torch.zeros(bucket,dtype=torch.int64),
    positions=torch.zeros(bucket,dtype=torch.int64),out_cache_loc=torch.zeros(bucket,dtype=torch.int64),
    req_pool_indices=torch.zeros(bucket,dtype=torch.int64),block_table=torch.zeros((bucket,2),dtype=torch.int32),
    cache_seqlens=torch.zeros(bucket,dtype=torch.int32),seq_lens_int64=torch.zeros(bucket,dtype=torch.int64),
    attn_metadata=object(),output_logits=torch.arange(bucket*3).reshape(bucket,3),
    graph=SimpleNamespace(replay=lambda:calls.append('replay')))
  runner.graphs={bucket:captured}
  batch=SimpleNamespace(batch_size=actual,input_ids=torch.arange(actual),positions=torch.full((actual,),4),
    out_cache_loc=torch.arange(actual)+16,req_pool_indices=torch.arange(actual) if hybrid else None,
    native_block_table=torch.ones((actual,1),dtype=torch.int32),seq_lens=torch.full((actual,),5),
    seq_lens_int32=torch.full((actual,),5,dtype=torch.int32),max_seq_len=5,cache_locs_are_physical=False,
    native_kv_indptr_cpu=torch.arange(actual+1,dtype=torch.int32))
  result=runner.replay(batch)
  assert result.logits.shape==(actual,3) and calls==['metadata','replay']
  assert not hasattr(owner,'request_pool')
