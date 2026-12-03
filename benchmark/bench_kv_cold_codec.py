#!/usr/bin/env python3
"""Measure cold KV host codec bytes and synchronous materialization cost."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from miniinfer.kvcache.kv_tier import KvRunTier
from miniinfer.kvcache.memory_pool import MHAKVCacheStorage


def one(codec: str, repeats: int) -> dict:
  device = "cuda" if torch.cuda.is_available() else "cpu"
  storage = MHAKVCacheStorage(
    size=16 * 8,
    page_size=16,
    num_layers=6,
    num_heads=2,
    head_dim=256,
    dtype=torch.bfloat16,
    device=device,
  )
  storage.page_envelope(1).normal_(0, 0.5)
  tier = KvRunTier(storage, num_pages=8, codec=codec, quality_permitted=codec != "raw")
  offload_ms, restore_ms, errors = [], [], []
  for i in range(repeats):
    if torch.cuda.is_available():
      torch.cuda.synchronize()
    start = time.perf_counter()
    handle = tier.offload([1], [0x1000 + i], tokens=16)
    if torch.cuda.is_available():
      torch.cuda.synchronize()
    offload_ms.append((time.perf_counter() - start) * 1e3)
    original = storage.page_envelope(1).clone()
    storage.page_envelope(2).zero_()
    if torch.cuda.is_available():
      torch.cuda.synchronize()
    start = time.perf_counter()
    tier.restore(handle, [2])
    if torch.cuda.is_available():
      torch.cuda.synchronize()
    restore_ms.append((time.perf_counter() - start) * 1e3)
    errors.append(float((storage.page_envelope(2).float() - original.float()).abs().max()))
    tier.release(handle)
  raw = storage.page_envelope_bytes()
  stored = tier.bytes_per_page()
  return {
    "codec": codec,
    "raw_page_bytes": raw,
    "stored_page_bytes": stored,
    "compression": raw / stored,
    "offload_ms_median": statistics.median(offload_ms),
    "restore_ms_median": statistics.median(restore_ms),
    "max_abs_error": max(errors),
    "repeats": repeats,
    "device": device,
  }


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--repeats", type=int, default=20)
  p.add_argument("--output", default="results/kv_cold_codec_benchmark.json")
  args = p.parse_args()
  result = {
    "geometry": {
      "page_size": 16,
      "full_attention_layers": 6,
      "kv_heads": 2,
      "head_dim": 256,
      "dtype": "bfloat16",
    },
    "scope": "synchronous cold host storage -> original-dtype materialization; no active low-bit attention",
    "rows": [one(codec, args.repeats) for codec in ("raw", "int8", "int4")],
  }
  out = Path(args.output)
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result, indent=2))


if __name__ == "__main__":
  main()
