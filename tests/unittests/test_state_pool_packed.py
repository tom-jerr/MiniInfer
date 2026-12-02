"""StatePool packed snapshot contract (CPU).

The codec itself was validated in `experiments/quantization`; here the pool is
pinned to store/serve it correctly, and the byte figures the C1 report quotes are
shown to come from the same accounting the engine uses.
"""

from __future__ import annotations

import pytest
import torch

from miniinfer.kvcache import state_pool as sp


def _spec(store: str, *, transform: str = "none"):
  return sp.HybridStateSpec(
    num_layers=2, num_value_heads=2, key_head_dim=4, value_head_dim=8,
    conv_dim=6, conv_kernel=4, recurrent_dtype=torch.float32,
    conv_dtype=torch.bfloat16, recurrent_store=store, recurrent_group=8,
    recurrent_transform=transform,
  )


def _working(spec, seed: int = 0):
  g = torch.Generator().manual_seed(seed)
  return (
    [torch.randn(spec.num_value_heads, spec.key_head_dim, spec.value_head_dim,
                 generator=g) * 2 for _ in range(spec.num_layers)],
    [torch.randn(spec.conv_dim, spec.conv_kernel, generator=g).to(spec.conv_dtype)
     for _ in range(spec.num_layers)],
  )


def _mixed_spec():
  return sp.HybridStateSpec(
    num_layers=2, num_value_heads=2, key_head_dim=4, value_head_dim=8,
    conv_dim=6, conv_kernel=4, recurrent_dtype=torch.float32,
    conv_dtype=torch.bfloat16, recurrent_store="mixed46", recurrent_group=8,
    recurrent_transform="hadamard",
    recurrent_layer_bits=((4, 6), (6, 4)),
    recurrent_layer_clips=((0.85, 1.0), (0.7, 0.85)),
    recurrent_codec_sha256="ab" * 32,
    recurrent_scale_dtype=torch.float16,
  )


@pytest.mark.parametrize("store,expected_rel", [("packed6", 0.02), ("packed4", 0.10)])
def test_packed_snapshot_round_trip(store: str, expected_rel: float) -> None:
  spec = _spec(store)
  pool = sp.StatePool(spec, num_slots=2, device="cpu")
  rec, conv = _working(spec)
  pool.save(0, rec, conv)
  out_rec = [torch.zeros_like(t) for t in rec]
  out_conv = [torch.zeros_like(t) for t in conv]
  pool.load(0, out_rec, out_conv)

  err = max((a - b).abs().max().item() for a, b in zip(rec, out_rec))
  scale = max(a.abs().max().item() for a in rec)
  assert err / scale < expected_rel, (store, err / scale)
  # conv is stored verbatim in its own dtype (never quantized)
  for a, b in zip(conv, out_conv):
    assert torch.equal(a, b), "conv must round-trip bit-exactly"


def test_hadamard_keeps_the_round_trip_in_the_same_error_class() -> None:
  plain = _spec("packed4")
  rotated = _spec("packed4", transform="hadamard")
  outs = []
  for spec in (plain, rotated):
    pool = sp.StatePool(spec, num_slots=1, device="cpu")
    rec, conv = _working(spec, seed=3)
    pool.save(0, rec, conv)
    out = [torch.zeros_like(t) for t in rec]
    pool.load(0, out, [torch.zeros_like(t) for t in conv])
    outs.append(max((a - b).abs().max().item() for a, b in zip(rec, out)))
  # A rotation may not make it worse by an order of magnitude (it usually helps).
  assert outs[1] < outs[0] * 2.0, outs


def test_packed_bytes_are_smaller_and_honest() -> None:
  fp = _spec("none").bytes_per_snapshot()
  p6 = _spec("packed6").bytes_per_snapshot()
  p4 = _spec("packed4").bytes_per_snapshot()
  assert p4 < p6 < fp
  # The recurrent plane shrinks; conv (bf16) is identical in all three.
  conv_bytes = _spec("none").conv_elems * 2
  rec_fp = fp - conv_bytes
  rec_p6 = p6 - conv_bytes
  rec_p4 = p4 - conv_bytes
  assert rec_p4 < rec_p6 < rec_fp * 0.5
  # The 4-bit plane must be smaller than the 6-bit one but not by 4/6 (scale
  # metadata is counted per group and does not shrink with the payload).
  assert rec_p4 > rec_p6 * 0.6


def test_mixed46_round_trip_matches_the_calibration_codec() -> None:
  from experiments.quantization.qz.gdn_eval import GdnArmSpec, quantize_state

  spec = _mixed_spec()
  pool = sp.StatePool(spec, num_slots=1, device="cpu")
  rec, conv = _working(spec, seed=31)
  pool.save(0, rec, conv)
  restored = [torch.zeros_like(x) for x in rec]
  pool.load(0, restored, [torch.zeros_like(x) for x in conv])
  for layer in range(spec.num_layers):
    expected, _ = quantize_state(
      rec[layer],
      GdnArmSpec(
        name="mixed46",
        bits=list(spec.recurrent_layer_bits[layer]),
        group=spec.recurrent_group,
        transform=spec.recurrent_transform,
        amax_scale=list(spec.recurrent_layer_clips[layer]),
      ),
    )
    torch.testing.assert_close(restored[layer], expected, rtol=0, atol=0)


def test_mixed46_byte_account_matches_allocated_planes() -> None:
  spec = _mixed_spec()
  pool = sp.StatePool(spec, num_slots=1, device="cpu")
  allocated = 0
  for layer in range(spec.num_layers):
    allocated += pool.recurrent(0, layer).numel()
    allocated += pool.recurrent_scale(0, layer).numel() * 2
    allocated += pool.conv(0, layer).numel() * 2
  assert allocated == spec.bytes_per_snapshot() == 208


def test_packed_refuses_the_unified_pool_views() -> None:
  spec = _spec("packed6")
  with pytest.raises(ValueError, match="packed recurrent stores need the independent state pool"):
    sp.StatePool(spec, num_slots=1, device="cpu", views={"recurrent": [None], "conv": [None]})


def test_int8_path_is_untouched() -> None:
  spec = _spec("int8")
  pool = sp.StatePool(spec, num_slots=1, device="cpu")
  rec, conv = _working(spec, seed=5)
  pool.save(0, rec, conv)
  out = [torch.zeros_like(t) for t in rec]
  pool.load(0, out, [torch.zeros_like(t) for t in conv])
  err = max((a - b).abs().max().item() for a, b in zip(rec, out))
  assert err / max(a.abs().max().item() for a in rec) < 0.02


def test_lineage_depth_is_inherited_and_never_reset() -> None:
  """C2 lineage rule: a snapshot of a *restored* state is not an exact object.

  Storing a lossy state into a wider container must not reset its depth, or a
  later reader would treat approximate bytes as an exact anchor.
  """
  raw = sp.StatePool(_spec("none"), num_slots=3, device="cpu")
  rec, conv = _working(_spec("none"), seed=11)
  assert raw.codec_depth == 0
  slot = raw.snapshot(rec, conv)
  assert raw.lineage_depth(slot) == 0, "an exact store starts exact"
  out = [torch.zeros_like(t) for t in rec]
  assert raw.load(slot, out, [torch.zeros_like(t) for t in conv]) == 0
  deeper = raw.snapshot(rec, conv, source_depth=1)
  assert raw.lineage_depth(deeper) == 1, "a raw store cannot launder a lossy lineage"

  packed = sp.StatePool(_spec("packed6"), num_slots=3, device="cpu")
  assert packed.codec_depth == 1
  rec2, conv2 = _working(_spec("packed6"), seed=12)
  p1 = packed.snapshot(rec2, conv2)
  assert packed.lineage_depth(p1) == 1
  out2 = [torch.zeros_like(t) for t in rec2]
  assert packed.load(p1, out2, [torch.zeros_like(t) for t in conv2]) == 1
  p2 = packed.snapshot(out2, [t.clone() for t in conv2], source_depth=1)
  assert packed.lineage_depth(p2) == 1
  # observability: the tier reports the codec depth and the deepest live slot
  stats = packed.tier_stats()
  assert stats["codec_depth"] == 1 and stats["max_slot_depth"] == 1


def test_int8_store_is_also_a_lossy_lineage() -> None:
  spec = _spec("int8")
  pool = sp.StatePool(spec, num_slots=2, device="cpu")
  assert pool.codec_depth == 1
  rec, conv = _working(spec, seed=13)
  slot = pool.snapshot(rec, conv)
  assert pool.lineage_depth(slot) == 1


def test_the_pool_reports_lineage_to_its_sink() -> None:
  """C2-S4b: the engine points this sink at the ledger, so a checkpoint's host
  identity can say "this came from lossy storage"."""
  seen: list[tuple[int, int]] = []
  packed = sp.StatePool(_spec("packed6"), num_slots=2, device="cpu")
  packed.depth_sink = lambda slot, depth: seen.append((slot, depth))
  rec, conv = _working(_spec("packed6"), seed=21)
  slot = packed.snapshot(rec, conv)
  assert seen == [(slot, 1)], "a packed capture reports depth 1"
  out = [torch.zeros_like(t) for t in rec]
  packed.load(slot, out, [torch.zeros_like(t) for t in conv])
  assert seen[-1] == (slot, 1), "a restore re-reports the lineage it consumed"

  seen.clear()
  raw = sp.StatePool(_spec("none"), num_slots=2, device="cpu")
  raw.depth_sink = lambda slot, depth: seen.append((slot, depth))
  rec2, conv2 = _working(_spec("none"), seed=22)
  raw_slot = raw.snapshot(rec2, conv2)
  assert seen == [(raw_slot, 0)], "an exact store reports depth 0"
