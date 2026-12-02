"""Pure preflight decisions must not allocate CUDA buffers or load weights."""
from dataclasses import FrozenInstanceError
from types import SimpleNamespace
import pytest
import torch
from miniinfer.config.engine.capabilities import (
  FLASHINFER, INT8, backend_for_storage, model_family, normalize_backend_name,
  resolve_execution,
  validate_engine_options, validate_runtime,
)


def config(**updates):
  values = dict(tensor_parallel_size=1, attention_backend='flashinfer',
    hf_config=SimpleNamespace(model_type='qwen3', architectures=['Qwen3ForCausalLM']),
    enforce_eager=False, dtype=torch.float16, kv_cache_scale=1.)
  values.update(updates)
  hf = values['hf_config']
  for name, default in [('num_attention_heads',8), ('num_key_value_heads',2),
                        ('head_dim',128), ('hidden_size',1024)]:
    if not hasattr(hf,name):setattr(hf,name,default)
  return SimpleNamespace(**values)


@pytest.mark.parametrize('name', ['flashinfer', 'flash_infer', 'flash-infer', ' FLASHINFER '])
def test_aliases_select_the_same_backend(name):
  assert normalize_backend_name(name) == 'flashinfer'
  assert backend_for_storage(name, torch.float16) is FLASHINFER


@pytest.mark.parametrize('dtype', [torch.float16, torch.int8])
@pytest.mark.parametrize('name', ['fa2', 'flash_attn', 'fa3', 'garbage', '', None])
def test_unknown_backend_is_not_hidden_by_int8(dtype, name):
  with pytest.raises(ValueError, match='Unsupported attention backend'):
    backend_for_storage(name, dtype)


def test_int8_requires_matching_storage_and_has_explicit_eager_capability():
  assert backend_for_storage('flashinfer', torch.int8) is INT8
  assert backend_for_storage('int8', torch.int8) is INT8
  with pytest.raises(ValueError, match='requires kv_cache_dtype'):
    backend_for_storage('int8', torch.float16)
  result = resolve_execution(config(), torch.int8, options={}, environment={'MINIINFER_UNIFIED_POOL':'1'})
  assert result.kv_dtype is torch.int8 and result.kv_layout == 'layer_major'
  assert result.graph_strategy == 'eager' and not result.unified_eligible
  assert result.notices
  with pytest.raises(FrozenInstanceError):result.graph_strategy = 'dense_decode'


@pytest.mark.parametrize('tp', [0, 2, -1, '1'])
def test_unsupported_parallelism_is_rejected(tp):
  with pytest.raises(NotImplementedError, match='tensor_parallel_size=1'):
    resolve_execution(config(tensor_parallel_size=tp), torch.float16, options={}, environment={})


def test_flash_tier_is_still_refused_before_loading():
  with pytest.raises(NotImplementedError, match='flash'):
    resolve_execution(config(), torch.float16, options={}, environment={'MINIINFER_TIER_FLASH':'cache.bin'})


def test_host_kv_tier_needs_an_explicit_page_budget():
  # Enabled without a budget is a request to pin "whatever fits", which is
  # exactly the silent degradation the tier must not do.
  with pytest.raises(ValueError, match='MINIINFER_TIER_KV_PAGES'):
    resolve_execution(config(), torch.float16, options={},
      environment={'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_EXPERIMENTAL':'1'})


def test_host_kv_tier_stays_closed_until_its_gate_passes():
  # Mechanism verified, end-to-end gate failed (a measured regression on the
  # real agent workload): the path must not open by flipping one flag.
  with pytest.raises(NotImplementedError, match='regression'):
    resolve_execution(config(), torch.float16, options={},
      environment={'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_PAGES':'64'})


def test_the_experimental_flag_is_the_only_way_in_and_keeps_the_layout_checks():
  accepted = resolve_execution(config(), torch.float16, options={},
    environment={'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_PAGES':'64',
                 'MINIINFER_TIER_KV_EXPERIMENTAL':'1'})
  assert accepted.kv_offload and not accepted.host_checkpoint_prefix
  assert accepted.kv_layout == 'page_major'
  with pytest.raises(ValueError, match='page_major'):
    resolve_execution(config(), torch.float16, options={},
      environment={'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_PAGES':'64',
                   'MINIINFER_TIER_KV_EXPERIMENTAL':'1',
                   'MINIINFER_KV_LAYOUT':'layer_major'})


def test_host_checkpoint_slots_only_exist_for_the_hybrid_family():
  # A dense model has no recurrent component to snapshot, so host checkpoint
  # slots there are a configuration error rather than an unimplemented feature.
  with pytest.raises(ValueError, match='qwen3_5'):
    resolve_execution(config(), torch.float16, options={},
      environment={'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_PAGES':'64',
                   'MINIINFER_TIER_KV_EXPERIMENTAL':'1',
                   'MINIINFER_HYBRID_HOST_STATE_SLOTS':'4'})
  # A hybrid model without host checkpoints cannot serve a hybrid prefix from a
  # KV-only tier, so that composition is still refused — with the reason naming
  # the missing half rather than a missing mechanism.
  with pytest.raises(NotImplementedError, match='needs its state half'):
    resolve_execution(config(hf_config=SimpleNamespace(model_type='qwen3_5')),
      torch.float16, options={},
      environment={'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_PAGES':'64',
                   'MINIINFER_TIER_KV_EXPERIMENTAL':'1'})


def test_the_hybrid_host_checkpoint_tier_is_admitted_for_a_hybrid_family():
  # `MINIINFER_HYBRID_HOST_STATE_SLOTS>0` is the native checkpoint tier
  # (`scheduler_host_state.rs`): the KV half stays device-resident and the
  # checkpoint may live in pinned host memory, so a hybrid family is admitted
  # here. The capability records that the run uses host checkpoint handles.
  hybrid = config(hf_config=SimpleNamespace(model_type='qwen3_5'))
  capability = resolve_execution(hybrid, torch.float16, options={},
    environment={'MINIINFER_HYBRID_HOST_STATE_SLOTS': '8'})
  assert capability.host_checkpoint_prefix


def test_the_joint_hybrid_host_tier_needs_its_state_half_and_then_is_admitted():
  # A hybrid prefix needs the paged KV *and* the recurrent checkpoint at the same
  # boundary. The joint path is implemented as "KV pages follow their state
  # checkpoint", so the composition is admitted only when the state half is
  # configured (and then the run is flagged as an offloading run).
  hybrid = config(hf_config=SimpleNamespace(model_type='qwen3_5'))
  with pytest.raises(NotImplementedError, match='needs its state half'):
    resolve_execution(hybrid, torch.float16, options={}, environment={
      'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_PAGES':'64',
      'MINIINFER_TIER_KV_EXPERIMENTAL':'1'})
  capability = resolve_execution(hybrid, torch.float16, options={}, environment={
    'MINIINFER_TIER_KV':'1', 'MINIINFER_TIER_KV_PAGES':'64',
    'MINIINFER_TIER_KV_EXPERIMENTAL':'1', 'MINIINFER_HYBRID_HOST_STATE_SLOTS':'4'})
  assert capability.kv_offload and capability.host_checkpoint_prefix
  # The dense tier with the experimental flag is admitted by the very same gate.
  assert resolve_execution(config(), torch.float16, options={},
    environment={'MINIINFER_TIER_KV':'1','MINIINFER_TIER_KV_PAGES':'64',
                 'MINIINFER_TIER_KV_EXPERIMENTAL':'1'}).kv_offload


@pytest.mark.parametrize('options', [{'physical_pages':8}, {'maintenance_policy':{}}])
@pytest.mark.parametrize('dtype,layout', [(torch.int8,'page_major'), (torch.float8_e4m3fn,'page_major'),
                                       (torch.float16,'layer_major')])
def test_incompatible_placement_is_refused(dtype, layout, options):
  with pytest.raises(ValueError, match='compact fp16/bf16 page_major'):
    resolve_execution(config(), dtype, options=options, environment={'MINIINFER_KV_LAYOUT':layout})


def test_hybrid_capability_reports_existing_split_and_static_unified_views():
  hybrid = config(hf_config=SimpleNamespace(model_type='qwen3_5', architectures=['Qwen3_5ForConditionalGeneration']))
  result = resolve_execution(hybrid, torch.bfloat16, options={}, environment={'MINIINFER_UNIFIED_POOL':'1'})
  assert result.mixed_execution == 'split_waves' and result.graph_strategy == 'hybrid_decode'
  assert result.state_capture == 'page_boundary' and result.unified_eligible
  assert not result.raw_active_state_dma and not result.attention.layer_ready_wait
  assert not result.logprobs and not result.speculative_decoding
  static = resolve_execution(hybrid, torch.float8_e4m3fn, options={},
    environment={'MINIINFER_UNIFIED_POOL':'1','MINIINFER_KV_LAYOUT':'layer_major'})
  assert static.unified_eligible and static.kv_layout == 'layer_major'


@pytest.mark.parametrize('family,architecture', [('qwen2','Qwen2ForCausalLM'),
  ('qwen3','Qwen3ForCausalLM'), ('qwen3_moe','Qwen3MoeForCausalLM'),
  ('qwen3_5','Qwen3_5ForConditionalGeneration')])
def test_model_identity_comes_from_metadata(family, architecture):
  assert model_family(SimpleNamespace(model_type=family, architectures=[architecture])) == family
  assert model_family(SimpleNamespace(architectures=[architecture])) == family


@pytest.mark.parametrize('metadata', [SimpleNamespace(model_type='llama'),
  SimpleNamespace(model_type='qwen3',architectures=['Qwen2ForCausalLM']),
  SimpleNamespace(architectures=['Qwen2ForCausalLM','Qwen3ForCausalLM']), SimpleNamespace()])
def test_unknown_and_conflicting_models_are_rejected(metadata):
  with pytest.raises(ValueError):model_family(metadata)


@pytest.mark.parametrize('option', ['pipeline_parallel_size', 'prefill_only_server',
  'max_model_len', 'max_num_batched_tokens', 'unknown_argument'])
def test_unknown_options_cannot_be_silently_ignored(option):
  with pytest.raises(TypeError, match=option):
    validate_engine_options({option:1}, {'max_context_len'})
  validate_engine_options({'max_context_len':32, 'debug':False, 'physical_pages':8}, {'max_context_len'})


@pytest.mark.parametrize('graph_available', [False, True])
def test_runtime_report_records_actual_graph_without_cuda_queries(graph_available):
  capability = resolve_execution(config(), torch.float16, options={}, environment={})
  runner = SimpleNamespace(attn_backend=SimpleNamespace(type=lambda:'flashinfer'), model=SimpleNamespace(),
    cuda_graph_runner=SimpleNamespace(is_available=lambda:graph_available), use_cuda_graph=True)
  storage = SimpleNamespace(kv_dtype=torch.float16, page_is_compact=lambda:True)
  actual = validate_runtime(capability, runner, storage, unified=False)
  assert actual.actual_graph_strategy == ('dense_decode' if graph_available else 'eager')
  assert actual.actual_unified_pool is False
  assert capability.actual_graph_strategy is None


@pytest.mark.parametrize('fault', ['dtype', 'backend', 'layout', 'unified'])
def test_runtime_mismatch_does_not_silently_change_execution(fault):
  capability = resolve_execution(config(), torch.float16, options={}, environment={})
  runner = SimpleNamespace(attn_backend=SimpleNamespace(type=lambda:'int8' if fault=='backend' else 'flashinfer'),
    model=SimpleNamespace(), cuda_graph_runner=None, use_cuda_graph=True)
  storage = SimpleNamespace(kv_dtype=torch.int8 if fault=='dtype' else torch.float16,
    page_is_compact=lambda:fault!='layout')
  with pytest.raises(RuntimeError):
    validate_runtime(capability, runner, storage, unified=fault=='unified')


def test_default_hybrid_unified_matches_current_engine_and_strips_flags():
  hybrid = config(hf_config=SimpleNamespace(model_type='qwen3_5'))
  default = resolve_execution(hybrid, torch.float16, options={}, environment={})
  assert default.unified_requested and default.unified_eligible
  disabled = resolve_execution(hybrid, torch.float16, options={},
    environment={'MINIINFER_UNIFIED_POOL':' false ', 'MINIINFER_TIER_KV':' off '})
  assert not disabled.unified_requested


@pytest.mark.parametrize('switch', ['MINIINFER_HYBRID_POOLED_DECODE','MINIINFER_HYBRID_DECODE_CG'])
def test_captured_hybrid_graph_can_be_disabled_by_policy(switch):
  capability = resolve_execution(config(hf_config=SimpleNamespace(model_type='qwen3_5')),
    torch.float16, options={}, environment={switch:' 0 '})
  runner = SimpleNamespace(attn_backend=SimpleNamespace(type=lambda:'flashinfer'),
    model=SimpleNamespace(_decode_graph_runner=SimpleNamespace(is_available=lambda:True),
      active_state_pool=object()))
  actual = validate_runtime(capability,runner,
    SimpleNamespace(kv_dtype=torch.float16,page_is_compact=lambda:True), unified=False)
  assert actual.graph_available and actual.actual_graph_strategy == 'eager'


def test_captured_dense_graph_is_not_reported_as_enabled_when_disabled():
  capability = resolve_execution(config(), torch.float16, options={}, environment={})
  runner = SimpleNamespace(attn_backend=SimpleNamespace(type=lambda:'flashinfer'), model=SimpleNamespace(),
    cuda_graph_runner=SimpleNamespace(is_available=lambda:True), use_cuda_graph=False)
  actual = validate_runtime(capability,runner,
    SimpleNamespace(kv_dtype=torch.float16,page_is_compact=lambda:True), unified=False)
  assert actual.graph_available and actual.actual_graph_strategy == 'eager'


@pytest.mark.parametrize('updates', [dict(dtype=torch.float32), dict(kv_cache_scale=0),
  dict(kv_cache_scale=float('nan')), dict(kv_cache_scale=float('inf'))])
def test_unsupported_activation_dtype_and_scale_fail_before_loading(updates):
  with pytest.raises(ValueError):
    resolve_execution(config(**updates), torch.int8, options={}, environment={})


@pytest.mark.parametrize('updates', [dict(head_dim=80), dict(num_attention_heads=7),
  dict(num_key_value_heads=0), dict(num_attention_heads=65536)])
def test_int8_kernel_geometry_is_checked_on_host(updates):
  hf = SimpleNamespace(model_type='qwen3',**updates)
  with pytest.raises(ValueError):
    resolve_execution(config(hf_config=hf), torch.int8, options={}, environment={})


def test_non_causal_architecture_is_not_hidden_by_a_known_family():
  with pytest.raises(ValueError, match='causal-LM'):
    model_family(SimpleNamespace(model_type='qwen3',architectures=['Qwen3ForSequenceClassification']))


@pytest.mark.parametrize('metadata',[
  {'use_sliding_window':True}, {'layer_types':['full_attention','sliding_attention']},
  {'rope_parameters':{'rope_type':'yarn','rope_theta':1e6}},
  {'rope_scaling':{'type':'linear','factor':2}},
])
def test_unimplemented_attention_variants_are_refused(metadata):
  hf=SimpleNamespace(model_type='qwen3',**metadata)
  with pytest.raises(NotImplementedError):
    resolve_execution(config(hf_config=hf),torch.float16,options={},environment={})
