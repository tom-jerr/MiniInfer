"""Host L2 (pinned host DRAM) tier: capacity, copy budgets and cache identity.

The tier is opt-in and all-or-nothing: it is enabled only when
``MINIINFER_TIER_KV=1`` asks for it, it pins an explicit page budget
(``MINIINFER_TIER_KV_PAGES``), and every budget is validated before any CUDA
allocation happens. There is deliberately no "best effort" mode — a tier that
silently pins less than asked, or serves a prefix whose identity does not match
the model, is worse than no tier at all.

Cache identity is what makes a host object hit-able: ``namespace`` fingerprints
the model revision, tokenizer, hash-chain version and KV/state geometry, and the
component layouts describe the exact plane shapes the bytes are copied from. A
mismatch must fail, not fall back (see `HostContentIdentity` in
`miniinfer-engine/src/cache_identity.rs`).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

#: Bump when the page-hash chain, the raw/envelope manifest or the identity rule
#: changes. Objects written under a different rule must never be served as if
#: their content were the same. v2 added the packed-state codec identity (a raw
#: and a packed object for the same tokens must not alias); v3 added the state
#: lineage depth (an approximate checkpoint must not alias the exact one).
HASH_CHAIN_VERSION = 4

#: Device layouts as the native side numbers them (`cache_identity::DeviceLayout`).
LAYOUT_LAYER_MAJOR = 0
LAYOUT_PAGE_MAJOR = 1
LAYOUT_RECURRENT_CONV = 2

#: Logical scalar types as the native side numbers them (`cache_identity::ScalarType`).
SCALAR_F16 = 0
SCALAR_BF16 = 1
SCALAR_U8 = 2
SCALAR_F32 = 4

#: KV component ids (`radix::Component`): full attention carries the paged KV.
COMPONENT_FULL = 0
COMPONENT_GDN = 2


class HostTierError(RuntimeError):
  """The requested host tier cannot be honoured exactly as asked."""


def _integer(environment: Mapping[str, str], name: str, default: int) -> int:
  raw = str(environment.get(name, "") or "").strip()
  if not raw:
    return int(default)
  try:
    return int(raw)
  except ValueError as error:
    raise HostTierError(f"{name} must be an integer, got {raw!r}") from error


def _ratio(environment: Mapping[str, str], name: str, default: float) -> float:
  raw = str(environment.get(name, "") or "").strip()
  if not raw:
    return float(default)
  try:
    value = float(raw)
  except ValueError as error:
    raise HostTierError(f"{name} must be a number, got {raw!r}") from error
  if not 0.0 < value < 1.0:
    raise HostTierError(f"{name} must lie strictly inside (0, 1), got {value}")
  return value


@dataclass(frozen=True)
class HostCopyBudgets:
  """One direction's admission budgets: pages, bytes and time per start window."""

  max_ops: int
  max_pages: int
  max_bytes: int
  time_us: int
  page_us: int

  def __post_init__(self):
    if min(self.max_ops, self.max_pages, self.max_bytes, self.time_us, self.page_us) <= 0:
      raise HostTierError(
        "host copy budgets must all be positive "
        f"(ops={self.max_ops} pages={self.max_pages} bytes={self.max_bytes} "
        f"time_us={self.time_us} page_us={self.page_us})"
      )


@dataclass(frozen=True)
class HostTierConfig:
  """Everything the production host tier needs, validated before allocation."""

  kv_pages: int
  page_bytes: int
  restore: HostCopyBudgets
  backup: HostCopyBudgets
  max_prepares: int
  max_subscribers: int
  max_starts: int
  state_slots: int
  state_low: int
  state_high: int
  cooldown_rounds: int
  page_us: int
  host_ratio: float
  #: Bytes of one host *checkpoint* slot when the hybrid state half shares this
  #: arena (0 = KV only); the ledger pins that region to the low end.
  state_slot_bytes: int = 0
  device_name: str = ""

  @property
  def capacity_bytes(self) -> int:
    return self.kv_pages * self.page_bytes + max(0, self.state_slots) * max(
      0, self.state_slot_bytes
    )

  def __post_init__(self):
    if self.kv_pages <= 0 or self.page_bytes <= 0:
      raise HostTierError("the host tier needs a positive page budget and geometry")
    for name, budget in (("restore", self.restore), ("backup", self.backup)):
      if budget.max_pages > self.kv_pages:
        raise HostTierError(
          f"{name} pages budget ({budget.max_pages}) exceeds the pinned capacity "
          f"({self.kv_pages} pages)"
        )
      if budget.max_bytes < budget.max_pages * self.page_bytes:
        raise HostTierError(
          f"{name} bytes budget ({budget.max_bytes}) cannot cover its own page "
          f"budget ({budget.max_pages} × {self.page_bytes} B)"
        )
    if min(self.max_prepares, self.max_subscribers, self.max_starts) <= 0:
      raise HostTierError("host prepare/subscriber/start credits must be positive")
    if self.state_slots < 0 or self.state_low < 0 or self.state_low >= self.state_high:
      raise HostTierError(
        f"host state slots need 0 <= low < high (slots={self.state_slots} "
        f"low={self.state_low} high={self.state_high})"
      )
    if self.cooldown_rounds < 0:
      raise HostTierError("host cooldown rounds must be nonnegative")

  @classmethod
  def from_environment(
    cls,
    environment: Mapping[str, str],
    *,
    page_bytes: int,
    max_num_seqs: int,
    host_free_bytes: int,
    state_slot_bytes: int = 0,
    device_name: str = "",
  ) -> HostTierConfig:
    """Read and validate the opt-in configuration.

    ``host_free_bytes`` is what the box can actually hand to a pinned allocation:
    exceeding it does not "fail later", it makes the *device* side slow (the
    driver starts migrating pages), so an over-budget request is refused here.

    ``state_slot_bytes`` is one host *checkpoint* slot when the hybrid state half
    is enabled on this same tier (0 = KV only). One arena carries both classes —
    the ledger pins the state region to its low end (`configure_host_states`) and
    KV extents allocate above it — so the capacity has to cover both, and the
    host budget check has to see the sum rather than the KV pages alone.
    """
    if page_bytes <= 0:
      raise HostTierError("page bytes must be positive before the host tier can be sized")
    kv_pages = _integer(environment, "MINIINFER_TIER_KV_PAGES", 0)
    if kv_pages <= 0:
      raise HostTierError("MINIINFER_TIER_KV_PAGES must be a positive page count")
    host_ratio = _ratio(environment, "MINIINFER_TIER_HOST_RATIO", 0.5)
    # `state_slot_bytes == 0` means "this caller has no hybrid spec": the reserve
    # is then zero and `enable_state_host` is the one that refuses an arena too
    # small to hold the requested checkpoints (it knows the real stride).
    state_slots = _integer(environment, "MINIINFER_HYBRID_HOST_STATE_SLOTS", 0)
    state_reserve = max(0, state_slots) * max(0, int(state_slot_bytes))
    if state_reserve and kv_pages * page_bytes < int(state_slot_bytes):
      raise HostTierError(
        f"a joint host arena holds checkpoints of {int(state_slot_bytes) / 2**20:.1f} MiB, "
        f"but its KV budget is only {kv_pages * page_bytes / 2**20:.1f} MiB "
        f"({kv_pages} pages): the state region sits at the low end and a checkpoint is "
        "allocated above it, so the KV part must be able to hold one. Raise "
        "MINIINFER_TIER_KV_PAGES"
      )
    capacity = kv_pages * page_bytes + state_reserve
    if host_free_bytes <= 0:
      raise HostTierError("the host has no free memory to pin a KV tier in")
    budget = int(host_free_bytes * host_ratio)
    if capacity > budget:
      raise HostTierError(
        f"MINIINFER_TIER_KV_PAGES={kv_pages}"
        + (f" + {state_slots} checkpoint slots" if state_reserve else "")
        + f" needs {capacity / 2**20:.0f} MiB pinned, "
        f"but only {budget / 2**20:.0f} MiB of the {host_free_bytes / 2**20:.0f} MiB "
        f"free host memory may be used (MINIINFER_TIER_HOST_RATIO={host_ratio}); "
        "lower the page budget or raise the ratio deliberately"
      )
    # Measured on this box (`benchmark/bench_placement_move.py`): one controlled
    # page move costs 0.28-0.94 ms including the reserve/ACK round trip, and a
    # batched drain is 0.12 ms/page. A measured completion raises this per
    # page-count bucket anyway (`host_copy_budget.rs` keeps the envelope
    # high-water mark), so the default only has to be the right order of
    # magnitude.
    page_us = _integer(environment, "MINIINFER_TIER_KV_PAGE_US", 200)
    # One operation may cover the whole pinned capacity: a real agent prompt is
    # ~1300 tokens (~81 pages), and a per-op cap of a few pages would mean the
    # tier can never back up a prefix that is worth backing up. What bounds the
    # optional work is the per-round window below (`time_us`, `max_starts`), not
    # an arbitrary page count.
    start_pages = min(_integer(environment, "MINIINFER_TIER_KV_BATCH_PAGES", kv_pages), kv_pages)
    copy_bytes = start_pages * page_bytes
    starts = _integer(environment, "MINIINFER_TIER_KV_MAX_STARTS", 2)
    # 50 ms of *estimated* copy work per start window: the D2H/H2D itself is
    # asynchronous, so this budget bounds memory/PCIe pressure per round, not a
    # foreground stall. Overshoots are counted from real CUDA events.
    time_us = _integer(environment, "MINIINFER_TIER_KV_TIME_US", 50000)
    prepare_credits = max(max_num_seqs, 1)
    if state_reserve:
      # One copy direction serves both classes, and the *first* configuration owns
      # its window (`HostCopyBudget::within`). A checkpoint is far bigger than a
      # page, so the window has to cover the state phase's own burst or the join
      # is refused ("host cache needs a valid immutable configuration...").
      state_ops = _integer(environment, "MINIINFER_HYBRID_HOST_STATE_OPS", 2)
      starts = max(starts, state_ops)
      copy_bytes = max(copy_bytes, state_ops * int(state_slot_bytes))
      time_us = max(time_us, _integer(environment, "MINIINFER_HYBRID_HOST_STATE_TIME_US", 5000))
      page_us = max(page_us, _integer(environment, "MINIINFER_HYBRID_HOST_STATE_SLOT_US", 2000))
    direction = {
      "max_ops": _integer(environment, "MINIINFER_TIER_KV_MAX_OPS", starts),
      "max_pages": start_pages,
      "max_bytes": copy_bytes,
      "time_us": time_us,
      "page_us": page_us,
    }
    return cls(
      kv_pages=kv_pages,
      page_bytes=page_bytes,
      restore=HostCopyBudgets(**direction),
      backup=HostCopyBudgets(**direction),
      max_prepares=_integer(environment, "MINIINFER_TIER_KV_MAX_PREPARES", prepare_credits),
      max_subscribers=_integer(environment, "MINIINFER_TIER_KV_MAX_SUBSCRIBERS", prepare_credits),
      max_starts=starts,
      state_slots=_integer(environment, "MINIINFER_HYBRID_HOST_STATE_SLOTS", 0),
      state_low=_integer(environment, "MINIINFER_HYBRID_HOST_STATE_LOW", 1),
      state_high=_integer(environment, "MINIINFER_HYBRID_HOST_STATE_HIGH", 2),
      cooldown_rounds=_integer(environment, "MINIINFER_TIER_KV_COOLDOWN_ROUNDS", 2),
      page_us=page_us,
      state_slot_bytes=int(state_slot_bytes),
      host_ratio=host_ratio,
      device_name=device_name,
    )


def host_free_bytes() -> int:
  """Host DRAM the tier may pin into.

  ``MemAvailable`` (what the kernel says it can hand out without swapping), not
  ``SC_AVPHYS_PAGES`` (free pages only, which excludes the page cache that a
  large pinned allocation is normally served from). A pinned buffer that cannot
  be satisfied makes the whole box swap, which slows exactly the kernels that
  first touch the pinned bytes.
  """
  try:
    with open("/proc/meminfo", encoding="ascii") as handle:
      for line in handle:
        if line.startswith("MemAvailable:"):
          return int(line.split()[1]) * 1024
  except (OSError, ValueError, IndexError):
    pass
  try:
    return max(int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE")), 0)
  except (OSError, ValueError):
    return 0


def _file_digest(path: Path, *, limit: int | None = None) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    data = handle.read() if limit is None else handle.read(limit)
  digest.update(data)
  return digest.hexdigest()


def model_revision(model_path: str) -> dict[str, Any]:
  """Cheap, deterministic identity of the checkpoint a namespace may be reused with.

  Whole-file weight hashes are gigabytes; the config, the weight index and every
  shard's name+size are enough to notice a swapped or resized checkpoint, and
  they cost a directory listing.
  """
  root = Path(model_path)
  revision: dict[str, Any] = {"path": str(root.resolve())}
  for name in (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
  ):
    path = root / name
    if path.is_file() and path.stat().st_size <= 1 << 20:
      revision[name] = _file_digest(path)
  index = root / "model.safetensors.index.json"
  if index.is_file():
    revision["weight_index"] = _file_digest(index)
  shards = sorted((path.name, path.stat().st_size) for path in root.glob("*.safetensors"))
  if shards:
    revision["shards"] = shards
  return revision


def cache_namespace(
  model_path: str,
  storage,
  *,
  hybrid_spec=None,
  kv_layout: str,
  hash_chain_version: int = HASH_CHAIN_VERSION,
) -> bytes:
  """32-byte namespace over everything that changes the meaning of the bytes.

  Two engines whose namespace differs must never share a host object, even in
  the same process: the bytes would be KV rows for a different model, layout or
  hash chain.
  """
  payload = {
    "hash_chain_version": int(hash_chain_version),
    "kv_layout": str(kv_layout),
    "page_size": int(storage.page_size),
    "page_envelope_bytes": int(storage.page_envelope_bytes()),
    "kv_dtype": str(storage.kv_dtype),
    "num_layers": int(storage.num_layers),
    "heads": int(storage.k_buffer[0].shape[1]),
    "head_dim": int(storage.k_buffer[0].shape[2]),
    "model": model_revision(model_path),
  }
  if hybrid_spec is not None:
    payload["hybrid_state"] = {
      "layers": int(hybrid_spec.num_layers),
      "value_heads": int(hybrid_spec.num_value_heads),
      "key_head_dim": int(hybrid_spec.key_head_dim),
      "value_head_dim": int(hybrid_spec.value_head_dim),
      "conv_dim": int(hybrid_spec.conv_dim),
      "conv_kernel": int(hybrid_spec.conv_kernel),
      "recurrent_dtype": str(hybrid_spec.recurrent_dtype),
      "conv_dtype": str(hybrid_spec.conv_dtype),
      "recurrent_store": str(hybrid_spec.recurrent_store),
    }
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
  return hashlib.sha256(encoded).digest()


def scalar_type(dtype) -> int:
  """Native scalar id for a torch dtype (only the three the tier can encode)."""
  import torch

  mapping = {
    torch.float16: SCALAR_F16,
    torch.bfloat16: SCALAR_BF16,
    torch.float32: SCALAR_F32,
    torch.uint8: SCALAR_U8,
  }
  try:
    return mapping[dtype]
  except KeyError as error:
    raise HostTierError(f"unsupported host scalar dtype {dtype}") from error


def kv_component_layout(storage) -> tuple:
  """The `(component, layout, layers, planes, codec)` tuple for the paged KV component."""
  if not storage.page_is_compact():
    raise HostTierError("the host KV tier needs the compact page-major envelope")
  heads = int(storage.k_buffer[0].shape[1])
  head_dim = int(storage.k_buffer[0].shape[2])
  layers = list(range(int(storage.num_layers)))
  plane = ([len(layers), heads, head_dim], scalar_type(storage.kv_dtype))
  return (COMPONENT_FULL, LAYOUT_PAGE_MAJOR, layers, [plane, plane], None)


def state_slot_bytes(spec) -> int:
  """Bytes of one host checkpoint slot.

  Exactly the sum of the registered layout's planes, i.e. the same number the
  Rust directory derives from the manifest. The two must agree to the byte: the
  data plane addresses host checkpoints by slot, so a stride that differs from
  the object size would make `offset / stride` wrong (the native
  `configure_host_states` refuses a mismatch rather than approximating).
  """
  _, _, _, planes, _codec = state_component_layout(spec)
  element_bytes = {SCALAR_F16: 2, SCALAR_BF16: 2, SCALAR_F32: 4, SCALAR_U8: 1}
  total = 0
  for shape, dtype in planes:
    elements = 1
    for dim in shape:
      elements *= int(dim)
    total += elements * element_bytes[dtype]
  return total


def state_component_layout(spec) -> tuple:
  """The `(component, layout, layers, planes, codec)` tuple for the GDN checkpoint.

  * raw (`recurrent_store='none'`): the recurrent state
    (`[layers, value_heads, key_dim, value_dim]`, fp32) then the conv window
    (`[layers, conv_dim, kernel]`), `codec=None`.
  * packed (`packed6`/`packed4`): the **code bitstream as a byte plane**
    (`[layers, rows, bytes_per_row]`, u8), the per-group scale plane
    (`[layers, rows, groups]`, state working dtype) and the conv window;
    `codec=(1, bits, group, transform)` makes the codec part of the content
    identity, so a raw and a packed object for the same tokens cannot alias and a
    bits/group/transform change invalidates old copies.
  """
  store = str(getattr(spec, "recurrent_store", "none"))
  layers = list(range(int(spec.num_layers)))
  conv = ([len(layers), int(spec.conv_dim), int(spec.conv_kernel)], scalar_type(spec.conv_dtype))
  if store == "none":
    recurrent = (
      [len(layers), int(spec.num_value_heads), int(spec.key_head_dim), int(spec.value_head_dim)],
      SCALAR_F32,
    )
    return (COMPONENT_GDN, LAYOUT_RECURRENT_CONV, layers, [recurrent, conv], None)
  if store == "int8":
    raise HostTierError(
      "host checkpoints do not implement the int8 recurrent store: host objects are "
      "either raw fp32 or a packed bitstream (packed6|packed4 with "
      "MINIINFER_HYBRID_STATE_TRANSFORM)"
    )
  layout = spec.packed_layout()
  if layout is None:
    raise HostTierError(f"unsupported recurrent_store {store!r} for a host checkpoint")
  transform = {"none": 0, "hadamard": 1}.get(str(getattr(spec, "recurrent_transform", "none")))
  if transform is None:
    raise HostTierError(f"unsupported state transform {spec.recurrent_transform!r}")
  if layout.get("mixed"):
    digest_hex = str(getattr(spec, "recurrent_codec_sha256", "") or "")
    try:
      digest = list(bytes.fromhex(digest_hex))
    except ValueError as error:
      raise HostTierError("mixed46 codec sha256 is not hexadecimal") from error
    if len(digest) != 32:
      raise HostTierError("mixed46 host identity needs the 32-byte artifact sha256")
    planes = []
    for layer in layout["layers"]:
      # Exact StatePool copy order: code, scale and conv for every layer.
      planes.extend(
        [
          ([int(layer["code_bytes"])], SCALAR_U8),
          ([int(layout["rows"]), int(layout["n_groups"])], scalar_type(spec.packed_scale_dtype)),
          ([int(spec.conv_dim), int(spec.conv_kernel)], scalar_type(spec.conv_dtype)),
        ]
      )
    codec = (2, 0, int(layout["group"]), transform, digest)
    return (COMPONENT_GDN, LAYOUT_RECURRENT_CONV, layers, planes, codec)
  codes = ([len(layers), int(layout["rows"]), int(layout["bytes_per_row"])], SCALAR_U8)
  scales = (
    [len(layers), int(layout["rows"]), int(layout["n_groups"])],
    scalar_type(spec.packed_scale_dtype),
  )
  codec = (1, int(layout["bits"]), int(layout["group"]), transform)
  return (COMPONENT_GDN, LAYOUT_RECURRENT_CONV, layers, [codes, scales, conv], codec)


__all__ = [
  "COMPONENT_FULL",
  "COMPONENT_GDN",
  "HASH_CHAIN_VERSION",
  "HostCopyBudgets",
  "HostTierConfig",
  "HostTierError",
  "cache_namespace",
  "host_free_bytes",
  "kv_component_layout",
  "model_revision",
  "scalar_type",
  "state_component_layout",
  "state_slot_bytes",
]
