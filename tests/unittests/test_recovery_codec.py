from __future__ import annotations

import hashlib
import json

import pytest

from miniinfer.kvcache.recovery_codec import load_recovery_codec


def _write(path, *, model="/models/qwen", tamper=False):
  payload = {
    "artifact_version": 1,
    "method": "recovery_trajectory_mixed_4_6",
    "model": model,
    "config": {"group": 8, "transform": "hadamard"},
    "trajectory_codecs": {
      "0": {"bits": [4, 6], "scales": [0.85, 1.0]},
      "2": {"bits": [6, 4], "scales": [0.7, 0.85]},
    },
    "bytes": {"effective_bits": 4.625},
  }
  canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
  payload["sha256"] = hashlib.sha256(canonical).hexdigest()
  if tamper:
    payload["trajectory_codecs"]["0"]["bits"][0] = 6
  path.write_text(json.dumps(payload))
  return path


def test_recovery_codec_validates_and_orders_model_layers(tmp_path) -> None:
  artifact = load_recovery_codec(
    _write(tmp_path / "codec.json"),
    linear_layer_ids=[0, 2],
    num_heads=2,
    expected_model="/models/qwen",
  )
  assert artifact.layer_bits == ((4, 6), (6, 4))
  assert artifact.layer_clips == ((0.85, 1.0), (0.7, 0.85))
  assert artifact.effective_bits == 4.625


def test_recovery_codec_rejects_tamper_and_wrong_model(tmp_path) -> None:
  with pytest.raises(ValueError, match="checksum mismatch"):
    load_recovery_codec(
      _write(tmp_path / "tampered.json", tamper=True), linear_layer_ids=[0, 2], num_heads=2
    )
  with pytest.raises(ValueError, match="model mismatch"):
    load_recovery_codec(
      _write(tmp_path / "wrong.json"),
      linear_layer_ids=[0, 2],
      num_heads=2,
      expected_model="/models/other",
    )
