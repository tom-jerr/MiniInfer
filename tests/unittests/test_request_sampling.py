"""Request-local RNG, categorical distribution and mixed filtering contract."""

import pytest
import torch

from miniinfer.layers.request_sampling import sample_key, sample_requests
from miniinfer.utils.sampling_params import SamplingParams


def test_keys_use_seed_epoch_and_output_sequence_without_shared_state():
  keys = [sample_key(42, epoch, seq) for epoch in (1, 2) for seq in range(1, 100)]
  assert len(set(keys)) == len(keys)
  assert sample_key(42, 1, 7) == keys[6]
  assert sample_key(43, 1, 7) != keys[6]
  for arguments in [
    (-1, 1, 1),
    (1 << 64, 1, 1),
    (1, -1, 1),
    (1, 1 << 32, 1),
    (1, 1, 0),
    (1, 1, 1 << 32),
  ]:
    with pytest.raises(ValueError):
      sample_key(*arguments)


@pytest.mark.parametrize("seed", [-1, 1 << 64, 0.5, "42", True])
def test_invalid_user_seed_is_rejected_before_admission(seed):
  with pytest.raises(ValueError, match="seed"):
    SamplingParams(seed=seed)


@pytest.mark.parametrize(
  "temperature", [float("nan"), float("inf"), -float("inf"), 1e40, 1e-50, "1", True]
)
def test_invalid_temperature_is_rejected_before_admission(temperature):
  with pytest.raises(ValueError, match="temperature"):
    SamplingParams(temperature=temperature)


@pytest.mark.parametrize(
  "field, value",
  [
    ("top_k", 0.5),
    ("top_k", 1 << 63),
    ("top_k", True),
    ("max_tokens", 0.5),
    ("max_tokens", 1 << 32),
    ("max_tokens", True),
    ("top_p", float("nan")),
    ("top_p", 1e-50),
  ],
)
def test_sampling_scalars_fit_the_packet_and_gpu_metadata(field, value):
  with pytest.raises(ValueError, match=field):
    SamplingParams(**{field: value})


def keys(values):
  return torch.tensor(values, dtype=torch.uint64, device="cuda")


def params(n, temperature=1.0, top_k=0, top_p=1.0):
  return (
    torch.full((n,), temperature, device="cuda"),
    torch.full((n,), top_p, device="cuda"),
    torch.full((n,), top_k, device="cuda", dtype=torch.int64),
  )


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="request sampler uses CUDA")


@cuda
@pytest.mark.parametrize("sparse", [False, True])
def test_batch_order_subsets_and_canceled_draws_do_not_change_request_samples(sparse):
  logits = torch.arange(2065, device="cuda").float().mul(0.0001).expand(4, -1)
  values = [sample_key(seed, 1, 3) for seed in (0, 1, 2, 3)]

  def draw(inputs, values):
    return sample_requests(
      inputs,
      *params(len(values), top_k=8),
      keys(values),
      filtered=sparse,
      max_top_k=8 if sparse else None,
    )

  rng_before = torch.cuda.get_rng_state()
  expected = draw(logits, values)
  # The draw belonging to the canceled peer is deliberately different.
  draw(logits[:1], [sample_key(999, 1, 9)])
  subset = [3, 0, 2]
  actual = draw(logits[subset], [values[i] for i in subset])
  assert actual.tolist() == expected[subset].tolist()
  assert torch.equal(torch.cuda.get_rng_state(), rng_before)
  # Row-strided logits (LM-head slices) and tile boundary 1024 are legal.
  strided = torch.empty((4, 2066), device="cuda")[:, :2065]
  strided.copy_(logits)
  assert draw(strided, values).tolist() == expected.tolist()


@cuda
@pytest.mark.parametrize("sparse", [False, True])
def test_mixed_greedy_random_and_top_k_first_top_p_filtering(sparse):
  logits = torch.tensor(
    [[1.0, 1.0, 0.0, -1.0], [2.0, 0.0, 1.0, -1.0], [0.51, 0.30, 0.15, 0.04]], device="cuda"
  )
  logits[2].log_()
  temp, ps, ks = params(3)
  temp[0], ps[2], ks[1], ks[2] = 0.0, 0.6, 1, 2
  sampled = sample_requests(
    logits,
    temp,
    ps,
    ks,
    keys([sample_key(42, 1, i) for i in (1, 2, 3)]),
    filtered=True,
    max_top_k=2 if sparse else None,
    all_non_greedy=False,
  )
  assert sampled.tolist() == [0, 0, 0]


@cuda
@pytest.mark.parametrize("sparse", [False, True])
def test_empirical_distribution_matches_categorical_probabilities(sparse):
  n = 12000
  target = torch.tensor([0.05, 0.1, 0.2, 0.25, 0.4], device="cuda")
  logits = target.log().expand(n, -1)
  sampled = sample_requests(
    logits,
    *params(n, top_k=5),
    keys([sample_key(42, 1, i) for i in range(1, n + 1)]),
    filtered=sparse,
    max_top_k=5 if sparse else None,
  )
  observed = torch.bincount(sampled, minlength=5).float() / n
  assert torch.allclose(observed, target, atol=0.012, rtol=0), (observed, target)


@cuda
@pytest.mark.parametrize("sparse", [False, True])
def test_invalid_distribution_returns_a_failure_receipt(sparse):
  logits = torch.full((1, 7), -float("inf"), device="cuda")
  sampled = sample_requests(
    logits,
    *params(1, top_k=4),
    keys([sample_key(42, 1, 1)]),
    filtered=sparse,
    max_top_k=4 if sparse else None,
  )
  assert sampled.tolist() == [-1]


@cuda
def test_mixed_forward_rounding_can_change_a_stochastic_near_tie_with_the_same_key():
  # Measured dense peer, sequence 2: graph-decode versus mixed extend after a
  # peer retract. The same key is insufficient for bitwise output equivalence
  # when model logits themselves differ. Keep the rejected case explicit.
  ids = [323, 220, 279, 943, 1803, 829, 432, 714]
  values = [
    [11.59375, 11.171875, 11.0078125, 10.8828125, 10.578125, 10.46875, 10.453125, 10.359375],
    [11.609375, 11.1875, 11.03125, 10.890625, 10.5859375, 10.4765625, 10.46875, 10.375],
  ]
  logits = torch.full((2, 151936), -float("inf"), dtype=torch.float16, device="cuda")
  logits[:, ids] = torch.tensor(values, dtype=logits.dtype, device=logits.device)
  key = sample_key(42, 0, 2)
  sampled = sample_requests(
    logits,
    *params(2, temperature=0.8, top_k=8, top_p=0.9),
    keys([key, key]),
    filtered=True,
    max_top_k=8,
  )
  assert sampled.tolist() == [943, 279]


@cuda
@pytest.mark.parametrize(
  "top_k, top_p, target", [(1, 1.0, [0.5, 0.5, 0.0, 0.0]), (2, 0.1, [0.5, 0.5, 0.0, 0.0])]
)
def test_sparse_sampling_retains_all_cutoff_ties(top_k, top_p, target):
  n = 5000
  logits = torch.tensor([[2.0, 2.0, 1.0, 0.0]], device="cuda").expand(n, -1)
  sampled = sample_requests(
    logits,
    *params(n, top_k=top_k, top_p=top_p),
    keys([sample_key(42, 1, i) for i in range(1, n + 1)]),
    filtered=True,
    max_top_k=top_k,
  )
  observed = torch.bincount(sampled, minlength=4).float() / n
  assert torch.allclose(observed, torch.tensor(target, device="cuda"), atol=0.03, rtol=0)


@cuda
def test_sparse_cutoff_expands_an_arbitrarily_large_boundary_group():
  n = 5000
  logits = torch.tensor([[3.0, 2.0, 2.0, 2.0, 1.0]], device="cuda").expand(n, -1)
  sampled = sample_requests(
    logits,
    *params(n, top_k=2),
    keys([sample_key(42, 1, i) for i in range(1, n + 1)]),
    filtered=True,
    max_top_k=2,
  )
  target = torch.softmax(torch.tensor([3.0, 2.0, 2.0, 2.0], device="cuda"), -1)
  observed = torch.bincount(sampled, minlength=5).float() / n
  assert observed[4] == 0
  assert torch.allclose(observed[:4], target, atol=0.03, rtol=0)
