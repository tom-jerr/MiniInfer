"""Allocation-free description and validation of the single-GPU execution seam.

This module performs no CUDA queries or model loading. A graph capability
permits capture; the existing hybrid runner can fall back after capture failure.
"""

import math
from dataclasses import dataclass, replace
from typing import Mapping

import torch


@dataclass(frozen=True)
class BackendCapability:
  name: str
  kv_dtypes: frozenset[torch.dtype]
  host_geometry: str
  decode_graph: bool
  chunk_continuation: bool = True
  prefill_graph: bool = False
  layer_ready_wait: bool = False


FLASHINFER = BackendCapability(
  "flashinfer", frozenset((torch.float16, torch.bfloat16, torch.float8_e4m3fn)), "cpu_csr", True
)
INT8 = BackendCapability("int8", frozenset((torch.int8,)), "block_table", False)

ENGINE_OPTIONS = frozenset(
  {
    "use_chat_template",
    "system_prompt",
    "debug",
    "vocab_mask_fn",
    "maintenance_policy",
    "physical_pages",
  }
)


def validate_engine_options(options: Mapping, config_fields: set[str]) -> None:
  unknown = set(options) - config_fields - ENGINE_OPTIONS
  if unknown:
    raise TypeError("Unsupported engine options: " + ", ".join(sorted(unknown)))


def environment_flag(environment: Mapping[str, str], name: str, default: bool) -> bool:
  value = environment.get(name, "1" if default else "0").strip().lower()
  if value in {"1", "true", "on", "yes"}:
    return True
  if value in {"0", "false", "off", "no"}:
    return False
  raise ValueError(f"Invalid boolean {name}={value!r}")


def normalize_backend_name(name: str) -> str:
  normalized = str(name).strip().lower()
  if normalized in {"flashinfer", "flash_infer", "flash-infer"}:
    return "flashinfer"
  if normalized == "int8":
    return "int8"
  raise ValueError(f"Unsupported attention backend: {name!r}")


def backend_for_storage(name: str, kv_dtype: torch.dtype) -> BackendCapability:
  # Validate names before int8's deliberate implementation selection. Invalid
  # names must not be hidden by a dtype-dependent fallback.
  requested = normalize_backend_name(name)
  backend = INT8 if kv_dtype == torch.int8 else FLASHINFER
  if requested == "int8" and kv_dtype != torch.int8:
    raise ValueError("attention_backend='int8' requires kv_cache_dtype='int8'")
  if kv_dtype not in backend.kv_dtypes:
    raise ValueError(f"{backend.name} does not support KV dtype {kv_dtype}")
  return backend


_MODEL_ARCHITECTURES = {
  "Qwen2ForCausalLM": "qwen2",
  "Qwen3ForCausalLM": "qwen3",
  "Qwen3MoeForCausalLM": "qwen3_moe",
  "Qwen3_5ForConditionalGeneration": "qwen3_5",
}


def model_family(hf_config) -> str:
  family = str(getattr(hf_config, "model_type", "") or "").strip().lower()
  architectures = getattr(hf_config, "architectures", None) or ()
  if any(a not in _MODEL_ARCHITECTURES for a in architectures):
    raise ValueError("Unsupported causal-LM architecture")
  declared = {_MODEL_ARCHITECTURES[a] for a in architectures if a in _MODEL_ARCHITECTURES}
  supported = set(_MODEL_ARCHITECTURES.values())
  if family:
    if family not in supported:
      raise ValueError(f"Unsupported model_type: {family!r}")
    if declared and declared != {family}:
      raise ValueError("model_type and architectures disagree")
    return family
  if len(declared) == 1:
    return declared.pop()
  raise ValueError("Unsupported or ambiguous model architecture")


def validate_model_geometry(config, kv_dtype: torch.dtype) -> None:
  """Known kernel constraints, independent of hardware/JIT availability."""
  if config.dtype not in (torch.float16, torch.bfloat16):
    raise ValueError("model activation dtype must be fp16 or bf16")
  text = getattr(config.hf_config, "text_config", None) or config.hf_config
  if getattr(text, "use_sliding_window", False) or "sliding_attention" in (
    getattr(text, "layer_types", None) or ()
  ):
    raise NotImplementedError("sliding-window attention is not implemented by the model adapter")
  rope = getattr(text, "rope_parameters", None) or getattr(text, "rope_scaling", None) or {}
  if rope.get("rope_type", rope.get("type", "default")) != "default":
    raise NotImplementedError("scaled RoPE is not implemented by the model adapter")
  q_heads = int(text.num_attention_heads)
  kv_heads = int(text.num_key_value_heads)
  if q_heads <= 0 or kv_heads <= 0 or q_heads % kv_heads:
    raise ValueError("query heads must be a positive multiple of KV heads")
  head_dim = getattr(text, "head_dim", None)
  if head_dim is None:
    if text.hidden_size <= 0 or text.hidden_size % q_heads:
      raise ValueError("hidden_size must be divisible by query heads")
    head_dim = text.hidden_size // q_heads
  if head_dim <= 0:
    raise ValueError("head_dim must be positive")
  if kv_dtype == torch.int8 and (head_dim not in (64, 128, 256) or q_heads > 65535):
    raise ValueError("int8 KV requires head_dim 64/128/256 and query heads <=65535")
  if kv_dtype.itemsize == 1 and (kv_heads * head_dim) % 16:
    raise ValueError("quantized KV rows must be 16-byte aligned")
  scale = float(config.kv_cache_scale)
  if not math.isfinite(scale) or scale <= 0:
    raise ValueError("kv_cache_scale must be finite and positive")


@dataclass(frozen=True)
class ExecutionCapability:
  model_family: str
  attention: BackendCapability
  kv_dtype: torch.dtype
  kv_layout: str
  mixed_execution: str
  graph_strategy: str
  state_capture: str
  unified_requested: bool
  unified_eligible: bool
  notices: tuple[str, ...] = ()
  grammar: str = "serialized_host_callback"
  logprobs: bool = False
  speculative_decoding: bool = False
  raw_active_state_dma: bool = False
  host_checkpoint_prefix: bool = False
  flash_checkpoint_prefix: bool = False
  kv_offload: bool = False
  pooled_decode: bool = True
  graph_available: bool = False
  actual_graph_strategy: str | None = None
  actual_unified_pool: bool | None = None


def resolve_execution(
  config, kv_dtype: torch.dtype, *, options: Mapping, environment: Mapping[str, str]
) -> ExecutionCapability:
  """Validate requested composition; storage/graph success must be checked later."""
  if config.tensor_parallel_size != 1:
    raise NotImplementedError("Rust production supports only tensor_parallel_size=1")
  if options.get("use_multiprocess", False):
    raise NotImplementedError("Rust production currently uses a single process")
  # Host L2 is opt-in and all-or-nothing. The bytes are pinned host DRAM, the
  # directory is native, and a request is only served when every page of the
  # prefix (and, for a hybrid model, the recurrent checkpoint at the same exact
  # boundary) is resident: a partial configuration silently degrading to a
  # smaller cache would change both the hit rate and the timing.
  if environment.get("MINIINFER_TIER_FLASH", ""):
    raise NotImplementedError("Rust flash (L3) checkpoint/KV prefix handles are not wired")
  tier_kv = environment_flag(environment, "MINIINFER_TIER_KV", False)
  try:
    tier_kv_pages = int(str(environment.get("MINIINFER_TIER_KV_PAGES", "0") or "0"))
    host_state_slots = int(str(environment.get("MINIINFER_HYBRID_HOST_STATE_SLOTS", "0") or "0"))
  except (TypeError, ValueError) as error:
    raise ValueError("tier budgets must be integers") from error
  if tier_kv_pages < 0 or host_state_slots < 0:
    raise ValueError("tier budgets must be non-negative")
  if tier_kv and not environment_flag(environment, "MINIINFER_TIER_KV_EXPERIMENTAL", False):
    # The mechanism is implemented and verified, but the pre-declared paired
    # gate measured a *regression* on the real agent workload (throughput ratio
    # median 0.871, 95% CI [0.858, 0.910]; TTFT p99 +28%, TPOT p50 +13%), so the
    # path stays closed until the policy is fixed and the gate passes. The
    # explicit experimental flag keeps the mechanism testable and re-measurable.
    raise NotImplementedError(
      "MINIINFER_TIER_KV=1 measured a regression on the real agent workload "
      "(results/host_ab_report.md §4.1): the host tier stays refused until the "
      "policy passes its pre-declared gate; set MINIINFER_TIER_KV_EXPERIMENTAL=1 "
      "to run it deliberately"
    )
  if tier_kv and tier_kv_pages <= 0:
    raise ValueError(
      "MINIINFER_TIER_KV=1 needs an explicit MINIINFER_TIER_KV_PAGES budget "
      "(pinned host pages); there is no default that would be honest here"
    )
  backend = backend_for_storage(config.attention_backend, kv_dtype)
  family = model_family(config.hf_config)
  if host_state_slots > 0 and family != "qwen3_5":
    raise ValueError("host checkpoint slots only exist for the hybrid (qwen3_5) family")
  if family == "qwen3_5" and tier_kv:
    # Joint hybrid tier: one arena carries KV page objects and state checkpoints.
    # The writer refuses a KV backup whose checkpoint is not host-resident yet
    # ("KV pages follow their state"), the reader only matches a *joint* boundary,
    # and the state region is pinned to the low end so its slots stay
    # `slot * stride`. It still needs the state side configured: a KV-only object
    # can never be served as a hybrid prefix.
    if host_state_slots <= 0:
      raise NotImplementedError(
        "the hybrid host KV tier needs its state half configured too "
        "(MINIINFER_HYBRID_HOST_STATE_SLOTS): a boundary is only reusable when the "
        "paged KV and the recurrent checkpoint are stored at the same depth. KV "
        "pages follow their checkpoint to host, so a KV-only host tier can never "
        "serve a hit"
      )
  validate_model_geometry(config, kv_dtype)
  requested_layout = environment.get("MINIINFER_KV_LAYOUT", "page_major").strip().lower()
  if requested_layout not in {"page_major", "layer_major"}:
    raise ValueError(f"Unsupported KV layout: {requested_layout!r}")
  notices = []
  layout = requested_layout if kv_dtype.itemsize == 2 else "layer_major"
  if layout != requested_layout:
    notices.append("quantized KV uses layer_major storage")
  if tier_kv and (layout != "page_major" or kv_dtype.itemsize != 2):
    raise ValueError("the host KV tier requires compact fp16/bf16 page_major KV")
  if host_state_slots > 0 and family != "qwen3_5":
    raise ValueError("host checkpoint slots only exist for the hybrid (qwen3_5) family")
  maintenance = options.get("maintenance_policy") is not None or bool(
    environment.get("MINIINFER_MAINTENANCE_POLICY")
  )
  if (maintenance or options.get("physical_pages") is not None) and (
    layout != "page_major" or kv_dtype.itemsize != 2
  ):
    raise ValueError("placement/maintenance requires compact fp16/bf16 page_major KV")
  unified = environment_flag(environment, "MINIINFER_UNIFIED_POOL", True)
  state_compress = str(environment.get("MINIINFER_HYBRID_STATE_COMPRESS", "") or "").strip().lower()
  if state_compress in ("packed6", "packed4") and unified:
    # The packed snapshot has a different per-slot geometry (uint8 stream + scale
    # plane); cutting those views in the unified buffer is C2 work, so the state
    # pool falls back to independent storage. State it instead of letting the
    # fallback warning be the only trace.
    notices.append(
      "packed state snapshots use the independent state pool "
      "(unified-pool views pending); capacity lending is off"
    )
  # Static layer-major unified views exist too; only compact page-major views
  # support capacity lending/placement. int8 additionally needs a scale plane.
  eligible = family == "qwen3_5" and kv_dtype != torch.int8
  if unified and not eligible:
    notices.append("requested unified pool uses independent storage for this model/layout/dtype")
  pooled = environment_flag(environment, "MINIINFER_HYBRID_POOLED_DECODE", True)
  hybrid_graph = environment_flag(environment, "MINIINFER_HYBRID_DECODE_CG", True)
  graph = (
    "eager"
    if (
      config.enforce_eager
      or not backend.decode_graph
      or family == "qwen3_5"
      and (not pooled or not hybrid_graph)
    )
    else ("hybrid_decode" if family == "qwen3_5" else "dense_decode")
  )
  return ExecutionCapability(
    family,
    backend,
    kv_dtype,
    layout,
    "split_waves" if family == "qwen3_5" else "single_wave",
    graph,
    "page_boundary" if family == "qwen3_5" else "none",
    unified,
    eligible,
    tuple(notices),
    pooled_decode=pooled,
    host_checkpoint_prefix=host_state_slots > 0,
    kv_offload=tier_kv,
  )


def validate_runtime(
  capability: ExecutionCapability, runner, storage, *, unified: bool
) -> ExecutionCapability:
  """Check the instantiated seam without reading device data or capturing work."""
  if storage.kv_dtype != capability.kv_dtype:
    raise RuntimeError("effective KV dtype disagrees with the execution capability")
  if runner.attn_backend.type() != capability.attention.name:
    raise RuntimeError("effective attention backend disagrees with the execution capability")
  compact = storage.page_is_compact()
  if compact != (capability.kv_layout == "page_major"):
    raise RuntimeError("effective KV layout disagrees with the execution capability")
  if unified and (not capability.unified_requested or not capability.unified_eligible):
    raise RuntimeError("unexpected unified pool for the execution capability")
  graph = (
    getattr(runner.model, "_decode_graph_runner", None)
    if capability.model_family == "qwen3_5"
    else getattr(runner, "cuda_graph_runner", None)
  )
  available = graph is not None and graph.is_available()
  if capability.model_family == "qwen3_5":
    inner = getattr(runner.model, "model", runner.model)
    enabled = capability.pooled_decode and getattr(inner, "active_state_pool", None) is not None
  else:
    enabled = runner.use_cuda_graph
  actual = capability.graph_strategy if available and enabled else "eager"
  notices = list(capability.notices)
  if actual != capability.graph_strategy:
    notices.append("decode graph unavailable; using eager execution")
  if capability.unified_requested and capability.unified_eligible and not unified:
    notices.append("unified pool allocation unavailable; using independent storage")
  return replace(
    capability,
    actual_graph_strategy=actual,
    actual_unified_pool=unified,
    graph_available=available,
    notices=tuple(notices),
  )
