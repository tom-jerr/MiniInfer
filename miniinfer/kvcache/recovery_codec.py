"""Load and validate a frozen recovery-aware GDN checkpoint codec artifact."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RecoveryCodecArtifact:
  path: str
  sha256: str
  group: int
  transform: str
  layer_bits: tuple[tuple[int, ...], ...]
  layer_clips: tuple[tuple[float, ...], ...]
  effective_bits: float


def _content_sha(payload: dict) -> str:
  encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
  return hashlib.sha256(encoded).hexdigest()


def load_recovery_codec(
  path: str | Path,
  *,
  linear_layer_ids: list[int] | tuple[int, ...],
  num_heads: int,
  expected_model: str | None = None,
) -> RecoveryCodecArtifact:
  """Load a v1 mixed 4/6-bit artifact and map model layer ids to pool ranks.

  The JSON checksum covers the complete calibration result.  Geometry, bit
  widths and clipping values are rejected before any device allocation, so an
  artifact from another model cannot silently reinterpret checkpoint bytes.
  """
  artifact_path = Path(path).expanduser().resolve()
  payload = json.loads(artifact_path.read_text())
  claimed = payload.pop("sha256", None)
  actual = _content_sha(payload)
  if claimed != actual:
    raise ValueError(
      f"recovery codec checksum mismatch for {artifact_path}: claimed={claimed!r} actual={actual}"
    )
  if payload.get("artifact_version") != 1:
    raise ValueError(f"unsupported recovery codec version {payload.get('artifact_version')!r}")
  if payload.get("method") != "recovery_trajectory_mixed_4_6":
    raise ValueError(
      f"artifact method {payload.get('method')!r} is not mixed 4/6 recovery quantization"
    )
  if expected_model is not None:
    artifact_model = str(Path(payload.get("model", "")).expanduser().resolve())
    expected = str(Path(expected_model).expanduser().resolve())
    if artifact_model != expected:
      raise ValueError(
        f"recovery codec model mismatch: artifact={artifact_model!r} runtime={expected!r}"
      )
  config = payload.get("config") or {}
  group = int(config.get("group", 0))
  transform = str(config.get("transform", ""))
  if group <= 0 or transform not in ("none", "hadamard"):
    raise ValueError("recovery codec has invalid group/transform")
  codecs = payload.get("trajectory_codecs") or {}
  layer_bits = []
  layer_clips = []
  for layer_id in linear_layer_ids:
    row = codecs.get(str(int(layer_id)))
    if not isinstance(row, dict):
      raise ValueError(f"recovery codec is missing GDN layer {layer_id}")
    bits = tuple(int(x) for x in row.get("bits", ()))
    clips = tuple(float(x) for x in row.get("scales", ()))
    if len(bits) != num_heads or len(clips) != num_heads:
      raise ValueError(
        f"layer {layer_id} codec has {len(bits)}/{len(clips)} heads, expected {num_heads}"
      )
    if any(bit not in (4, 6) for bit in bits):
      raise ValueError(f"layer {layer_id} contains a bit width outside 4/6")
    if any(clip <= 0 for clip in clips):
      raise ValueError(f"layer {layer_id} contains a non-positive clipping multiplier")
    layer_bits.append(bits)
    layer_clips.append(clips)
  effective_bits = float((payload.get("bytes") or {}).get("effective_bits", 0.0))
  if effective_bits <= 0:
    raise ValueError("recovery codec is missing effective byte accounting")
  return RecoveryCodecArtifact(
    path=str(artifact_path),
    sha256=actual,
    group=group,
    transform=transform,
    layer_bits=tuple(layer_bits),
    layer_clips=tuple(layer_clips),
    effective_bits=effective_bits,
  )


__all__ = ["RecoveryCodecArtifact", "load_recovery_codec"]
