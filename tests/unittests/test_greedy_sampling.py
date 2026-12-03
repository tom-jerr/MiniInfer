"""Invalid logits never become a valid receipt or an unsafe future input."""

from types import SimpleNamespace

import pytest
import torch

from miniinfer.engine.model_runner import ModelRunner
from miniinfer.layers.greedy_sampling import checked_argmax, scatter_future

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
def test_invalid_greedy_rows_return_failure_receipts(device):
  logits = torch.tensor(
    [
      [1.0, 2.0, 2.0],
      [-float("inf")] * 3,
      [1.0, float("nan"), 2.0],
      [1.0, float("inf"), 2.0],
      [-float("inf"), 2.0, 1.0],
    ],
    device=device,
  )
  batch = SimpleNamespace(logits_are_selected=True, sampling_all_greedy=True)
  runner = ModelRunner.__new__(ModelRunner)
  assert runner.sample(logits, batch).tolist() == [1, -1, -1, -1, 1]
  mask = torch.zeros_like(logits, dtype=torch.bool)
  assert runner.sample(logits, batch, vocab_mask=mask).tolist() == [-1] * 5


@cuda
@pytest.mark.parametrize("backend", ["default", "triton"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("vocab", [7, 4096, 4097, 151936])
def test_tiled_greedy_matches_argmax_and_preserves_lowest_tie(monkeypatch, backend, dtype, vocab):
  if backend == "triton":
    monkeypatch.setattr("miniinfer.layers.greedy_sampling._native", lambda: None)
  logits = torch.empty((4, vocab + 1), dtype=dtype, device="cuda")[:, :vocab]
  logits.copy_(torch.arange(vocab, device="cuda").float().remainder(137))
  logits[1].fill_(-float("inf"))
  logits[1, 0] = logits[1, vocab - 1] = 10
  logits[2].fill_(-float("inf"))
  logits[2, vocab - 1] = 11
  assert torch.equal(checked_argmax(logits), logits.argmax(-1))
  # Invalid values in a non-winning tile must invalidate the whole row.
  logits[0, 0] = float("nan")
  logits[3, 0] = float("inf")
  assert checked_argmax(logits).tolist() == [-1, 0, vocab - 1, -1]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("backend", ["default", "triton"])
def test_future_scatter_keeps_the_original_invalid_receipts(monkeypatch, backend, device):
  if backend == "triton":
    monkeypatch.setattr("miniinfer.layers.greedy_sampling._native", lambda: None)
  future = torch.full((5,), 99, device=device, dtype=torch.int64)
  slots = torch.tensor([2, 0, 4], device=device, dtype=torch.int64)
  sampled = torch.tensor([-1, 777, 7, 888, 101, 999], device=device, dtype=torch.int64)[::2]
  scatter_future(future, slots, sampled, 100)
  assert future.tolist() == [7, 99, 0, 99, 99]
  assert sampled.tolist() == [-1, 7, 101]


@cuda
def test_native_greedy_accepts_broadcast_rows_and_unaligned_logit_views():
  from miniinfer.layers.greedy_sampling import _native

  if _native() is None:
    pytest.skip("native sampler has not been built")
  values = torch.arange(4100, device="cuda", dtype=torch.float32)[1:4098]
  assert checked_argmax(values[None, :].expand(4, -1)).tolist() == [4096] * 4


@cuda
@pytest.mark.parametrize("backend", ["default", "triton"])
def test_future_scatter_never_writes_outside_its_storage(monkeypatch, backend):
  if backend == "triton":
    monkeypatch.setattr("miniinfer.layers.greedy_sampling._native", lambda: None)
  slots = torch.tensor([0, -1, 4096], device="cuda", dtype=torch.int64)
  tokens = torch.tensor([7, 8, 9], device="cuda", dtype=torch.int64)
  future = torch.full((2,), 99, device="cuda", dtype=torch.int64)
  scatter_future(future, slots, tokens, 100)
  assert future.tolist() == [7, 99]
  scatter_future(future[:0], slots, tokens, 100)
  torch.cuda.synchronize()


@cuda
@pytest.mark.parametrize(
  "failure", ["scratch_short", "scratch_unaligned", "output_dtype", "logits_dtype", "wrong_device"]
)
def test_native_greedy_validates_the_ffi_boundary_before_launch(failure):
  from miniinfer.layers.greedy_sampling import _native

  native = _native()
  if native is None:
    pytest.skip("native sampler has not been built")
  logits = torch.zeros((2, 4097), device="cuda")
  scratch = torch.empty(64, device="cuda", dtype=torch.uint8)
  output = torch.empty(2, device="cuda", dtype=torch.int64)
  if failure == "scratch_short":
    scratch = scratch[:63]
  elif failure == "scratch_unaligned":
    scratch = torch.empty(65, device="cuda", dtype=torch.uint8)[1:]
  elif failure == "output_dtype":
    output = output.int()
  elif failure == "logits_dtype":
    logits = logits.long()
  else:
    scratch = scratch.cpu()
  with pytest.raises((ValueError, TypeError)):
    native[0](logits, scratch, output)


def test_empty_token_subset_is_not_sampled():
  assert checked_argmax(torch.empty((0, 7))).tolist() == []
  with pytest.raises(ValueError, match="vocabulary"):
    checked_argmax(torch.empty((1, 0)))
  with pytest.raises(ValueError, match="vocabulary"):
    checked_argmax(torch.empty((0, 1 << 31), device="meta"))


@pytest.mark.parametrize(
  "failure", ["future_dtype", "token_dtype", "slot_dtype", "strided_future", "different_device"]
)
def test_future_scatter_rejects_bad_geometry_before_any_launch(failure):
  future = torch.zeros(4, dtype=torch.int64)
  slots = torch.tensor([1, 2])
  tokens = torch.tensor([-1, 7])
  if failure == "future_dtype":
    future = future.float()
  elif failure == "token_dtype":
    tokens = tokens.float()
  elif failure == "slot_dtype":
    slots = slots.float()
  elif failure == "strided_future":
    future = torch.zeros(8, dtype=torch.int64)[::2]
  else:
    tokens = torch.empty(2, dtype=torch.int64, device="meta")
  with pytest.raises(ValueError, match="colocated"):
    scatter_future(future, slots, tokens, 100)


@cuda
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("invalid", ["masked", "nan", "inf"])
def test_mixed_invalid_greedy_is_rejected_without_perturbing_a_random_peer(sparse, invalid):
  from miniinfer.layers.request_sampling import sample_key, sample_requests

  logits = torch.tensor([[-float("inf")] * 7, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]], device="cuda")
  if invalid != "masked":
    logits[0, 0] = float(invalid)
  temperatures = torch.tensor([0.0, 0.8], device="cuda")
  ps = torch.full((2,), 0.9, device="cuda")
  ks = torch.full((2,), 4, device="cuda", dtype=torch.int64)
  keys = torch.tensor([sample_key(42, 0, 1)] * 2, device="cuda", dtype=torch.uint64)
  options = dict(filtered=sparse, max_top_k=4 if sparse else None)
  values = sample_requests(logits, temperatures, ps, ks, keys, all_non_greedy=False, **options)
  peer = sample_requests(logits[1:], temperatures[1:], ps[1:], ks[1:], keys[1:], **options)
  assert values.tolist() == [-1, peer.item()]
