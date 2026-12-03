"""Request-local Philox sampling; batch order never advances another RNG.

The driver supplies one key for (request seed, logical RNG namespace, output sequence). NONE
rows have no key and canceled speculative outputs do not consume shared state.
Filtering keeps FlashInfer's top-k-first semantics; a tiled Gumbel reduction
samples each row without one Python/CUDA generator call per request.
"""

import flashinfer.sampling as sampling
import torch
import triton
import triton.language as tl


def sample_key(seed: int, epoch: int, sequence: int) -> int:
  """Mix a logical RNG namespace/sequence; epoch is NOT a compute incarnation.

  Serving uses namespace zero for the request's lifetime, including admission
  retries and future retracts. Compute epochs still tag native receipts.
  """
  mask = (1 << 64) - 1

  def mix(value):
    value = (value + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)

  if not 0 <= seed <= mask or not 0 <= epoch < 1 << 32 or not 1 <= sequence < 1 << 32:
    raise ValueError("sampling key is outside its seed/epoch/sequence namespace")
  return mix(seed ^ mix((epoch << 32) | sequence))


@triton.jit
def _sample_tiles(
  Logits,
  Probs,
  Temperatures,
  Keys,
  Scores,
  Tokens,
  V: tl.constexpr,
  LS: tl.constexpr,
  PS: tl.constexpr,
  TILES: tl.constexpr,
  BLOCK: tl.constexpr,
  FILTERED: tl.constexpr,
):
  row, tile = tl.program_id(0), tl.program_id(1)
  col = tile * BLOCK + tl.arange(0, BLOCK)
  valid = col < V
  temp = tl.load(Temperatures + row)
  logits = tl.load(Logits + row * LS + col, valid, other=-float("inf")).to(tl.float32)
  key = tl.load(Keys + row)
  uniform = tl.maximum(tl.rand(key, col), 4.6566128731e-10)
  if FILTERED:
    probs = tl.load(Probs + row * PS + col, valid, other=0.0)
    weight = tl.log(probs)
  else:
    weight = logits / tl.maximum(temp, 1.0e-5)
  random_score = weight - tl.log(-tl.log(uniform))
  score = tl.where(valid, tl.where(temp <= 0.0, logits, random_score), -float("inf"))
  best = tl.max(score, 0)
  bad = tl.sum(((logits != logits) | (logits == float("inf"))).to(tl.int32), 0) > 0
  legal_best = (best > -float("inf")) & (best < float("inf")) & ~bad
  token = tl.min(tl.where(valid & legal_best & (score == best), col, 2147483647), 0)
  tl.store(Scores + row * TILES + tile, tl.where(bad, float("inf"), best))
  tl.store(Tokens + row * TILES + tile, token)


@triton.jit
def _sample_reduce(
  Scores, Tokens, Output, V: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr
):
  row = tl.program_id(0)
  col = tl.arange(0, BLOCK)
  scores = tl.load(Scores + row * TILES + col, col < TILES, other=-float("inf"))
  tokens = tl.load(Tokens + row * TILES + col, col < TILES, other=2147483647)
  best = tl.max(scores, 0)
  token = tl.min(tl.where(scores == best, tokens, 2147483647), 0)
  # NaN/all-masked distributions must fail at the existing result boundary.
  tl.store(Output + row, tl.where(token < V, token, -1).to(tl.int64))


@triton.jit
def _sample_candidates(
  Values,
  Ids,
  Greedy,
  Temperatures,
  Ps,
  Ks,
  Keys,
  Output,
  Ties,
  Cutoffs,
  K: tl.constexpr,
  BLOCK: tl.constexpr,
  MIXED: tl.constexpr,
):
  row = tl.program_id(0)
  col = tl.arange(0, BLOCK)
  temperature = tl.load(Temperatures + row)
  limit = tl.minimum(tl.load(Ks + row), K)
  valid = (col < K) & (col < limit)
  values = tl.load(Values + row * K + col, col < K, other=-float("inf")).to(tl.float32)
  ids = tl.load(Ids + row * K + col, col < K, other=2147483647)
  cutoff = tl.sum(tl.where(col == limit - 1, values, 0.0), 0)
  following = tl.sum(tl.where(col == limit, values, 0.0), 0)
  tied = (
    (limit < K)
    & (cutoff == following)
    & (temperature > 0.0)
    & (cutoff > -float("inf"))
    & (cutoff < float("inf"))
  )
  tl.store(Ties + row, tied)
  tl.store(Cutoffs + row, cutoff)
  weight = values / tl.maximum(temperature, 1.0e-5)
  weight = tl.where(valid, weight, -float("inf"))
  exp = tl.exp(weight - tl.max(weight, 0))
  probs = exp / tl.sum(exp, 0)
  # Threshold filtering keeps all equal-probability tokens at the boundary.
  rank = tl.min(tl.where(valid & (tl.cumsum(probs, 0) >= tl.load(Ps + row)), col, 2147483647), 0)
  rank = tl.where(rank < 2147483647, rank, limit - 1)
  nucleus = tl.sum(tl.where(col == rank, values, 0.0), 0)
  keep = valid & (values >= nucleus)
  uniform = tl.maximum(tl.rand(tl.load(Keys + row), ids), 4.6566128731e-10)
  scores = tl.where(keep, weight - tl.log(-tl.log(uniform)), -float("inf"))
  best = tl.max(scores, 0)
  legal_best = (best > -float("inf")) & (best < float("inf"))
  token = tl.min(tl.where(keep & legal_best & (scores == best), ids, 2147483647), 0)
  token = tl.where(token < 2147483647, token, -1)
  if MIXED:
    token = tl.where(temperature <= 0.0, tl.load(Greedy + row), token)
  tl.store(Output + row, token.to(tl.int64))


@triton.jit
def _count_boundary_ties(
  Logits,
  Ties,
  Cutoffs,
  Counts,
  V: tl.constexpr,
  LS: tl.constexpr,
  TILES: tl.constexpr,
  BLOCK: tl.constexpr,
):
  row, tile = tl.program_id(0), tl.program_id(1)
  count = tl.full((), 0, tl.int32)
  if tl.load(Ties + row):
    col = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Logits + row * LS + col, col < V, other=-float("inf")).to(tl.float32)
    count = tl.sum(((col < V) & (values == tl.load(Cutoffs + row))).to(tl.int32), 0)
  tl.store(Counts + row * TILES + tile, count)


@triton.jit
def _expanded_nucleus(
  Values,
  Ties,
  Cutoffs,
  Counts,
  Temperatures,
  Ps,
  Output,
  K: tl.constexpr,
  TILES: tl.constexpr,
  BLOCK: tl.constexpr,
):
  row = tl.program_id(0)
  if tl.load(Ties + row):
    col = tl.arange(0, BLOCK)
    count = tl.sum(tl.load(Counts + row * TILES + col, col < TILES, other=0), 0)
    values = tl.load(Values + row * K + col, col < K, other=-float("inf")).to(tl.float32)
    cutoff = tl.load(Cutoffs + row)
    temp = tl.load(Temperatures + row)
    maximum = tl.max(values, 0)
    above = (col < K) & (values > cutoff)
    weights = tl.where(above, tl.exp((values - maximum) / temp), 0.0)
    total = tl.sum(weights, 0) + count * tl.exp((cutoff - maximum) / temp)
    rank = tl.min(
      tl.where(above & (tl.cumsum(weights, 0) >= tl.load(Ps + row) * total), col, 2147483647), 0
    )
    threshold = tl.sum(tl.where(col == rank, values, 0.0), 0)
    threshold = tl.where(rank < 2147483647, threshold, cutoff)
    tl.store(Output + row, threshold)


@triton.jit
def _sample_tied_tiles(
  Logits,
  Ties,
  Nucleus,
  Temperatures,
  Keys,
  Scores,
  Tokens,
  V: tl.constexpr,
  LS: tl.constexpr,
  TILES: tl.constexpr,
  BLOCK: tl.constexpr,
):
  row, tile = tl.program_id(0), tl.program_id(1)
  if tl.load(Ties + row):
    col = tile * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Logits + row * LS + col, col < V, other=-float("inf")).to(tl.float32)
    valid = (col < V) & (values >= tl.load(Nucleus + row))
    uniform = tl.maximum(tl.rand(tl.load(Keys + row), col), 4.6566128731e-10)
    scores = tl.where(
      valid, values / tl.load(Temperatures + row) - tl.log(-tl.log(uniform)), -float("inf")
    )
    best = tl.max(scores, 0)
    legal_best = (best > -float("inf")) & (best < float("inf"))
    token = tl.min(tl.where(valid & legal_best & (scores == best), col, 2147483647), 0)
    tl.store(Scores + row * TILES + tile, best)
    tl.store(Tokens + row * TILES + tile, token)


@triton.jit
def _reduce_tied_tiles(
  Scores, Tokens, Ties, Output, V: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr
):
  row = tl.program_id(0)
  if tl.load(Ties + row):
    col = tl.arange(0, BLOCK)
    scores = tl.load(Scores + row * TILES + col, col < TILES, other=-float("inf"))
    tokens = tl.load(Tokens + row * TILES + col, col < TILES, other=2147483647)
    token = tl.min(tl.where(scores == tl.max(scores, 0), tokens, 2147483647), 0)
    tl.store(Output + row, tl.where(token < V, token, -1).to(tl.int64))


def sample_requests(
  logits, temperatures, top_ps, top_ks, keys, *, filtered, max_top_k=None, all_non_greedy=True
):
  """One key per TOKEN row, mixed greedy/random with explicit filters."""
  if logits.ndim != 2 or logits.shape[1] == 0 or logits.stride(1) != 1 or not logits.is_cuda:
    raise ValueError("request sampling requires CUDA row-contiguous logits")
  n, vocab = logits.shape
  for tensor in (temperatures, top_ps, top_ks, keys):
    if tensor.shape != (n,) or tensor.device != logits.device or not tensor.is_contiguous():
      raise ValueError("request sampling tensors must match the TOKEN subset")
  if keys.dtype != torch.uint64:
    raise ValueError("request Philox keys must be uint64")
  if not n:
    return torch.empty(0, dtype=torch.int64, device=logits.device)
  if filtered and max_top_k is not None:
    # CPU capability: every random row has 1 <= top_k <= 128. Greedy rows
    # need their original argmax, independently of the candidate truncation.
    k = min(max_top_k, vocab)
    if not 1 <= k <= 128:
      raise ValueError("invalid sparse sampling capability")
    k = min(k + 1, vocab)  # one lookahead diagnoses cutoff ties on GPU
    values, ids = torch.topk(logits, k, dim=-1, sorted=True)
    if not all_non_greedy:
      from .greedy_sampling import checked_argmax

      greedy = checked_argmax(logits)
    else:
      greedy = logits
    output = torch.empty(n, dtype=torch.int64, device=logits.device)
    tied = torch.empty(n, dtype=torch.bool, device=logits.device)
    cutoff = torch.empty(n, dtype=torch.float32, device=logits.device)
    _sample_candidates[(n,)](
      values,
      ids,
      greedy,
      temperatures,
      top_ps,
      top_ks,
      keys,
      output,
      tied,
      cutoff,
      k,
      triton.next_power_of_2(k),
      not all_non_greedy,
    )
    # Rare cutoff ties expand on GPU. All kernels skip vocabulary reads for
    # untied rows; there is no device->host branch or per-request generator.
    tiles = triton.cdiv(vocab, 1024)
    counts = torch.empty((n, tiles), dtype=torch.int32, device=logits.device)
    scores = torch.empty((n, tiles), dtype=torch.float32, device=logits.device)
    tokens = torch.empty((n, tiles), dtype=torch.int32, device=logits.device)
    nucleus = torch.empty_like(cutoff)
    _count_boundary_ties[(n, tiles)](
      logits, tied, cutoff, counts, vocab, logits.stride(0), tiles, 1024
    )
    _expanded_nucleus[(n,)](
      values,
      tied,
      cutoff,
      counts,
      temperatures,
      top_ps,
      nucleus,
      k,
      tiles,
      triton.next_power_of_2(max(k, tiles)),
    )
    _sample_tied_tiles[(n, tiles)](
      logits,
      tied,
      nucleus,
      temperatures,
      keys,
      scores,
      tokens,
      vocab,
      logits.stride(0),
      tiles,
      1024,
    )
    _reduce_tied_tiles[(n,)](
      scores, tokens, tied, output, vocab, tiles, triton.next_power_of_2(tiles)
    )
    return output
  probs = logits
  if filtered:
    probs = sampling.softmax(logits.contiguous(), temperatures)
    ks = torch.where(top_ks > 0, top_ks.clamp_max(vocab), torch.full_like(top_ks, vocab))
    probs = sampling.top_k_renorm_probs(probs, ks)
    probs = sampling.top_p_renorm_probs(probs, top_ps)
  tiles = triton.cdiv(vocab, 1024)
  scores = torch.empty((n, tiles), dtype=torch.float32, device=logits.device)
  tokens = torch.empty((n, tiles), dtype=torch.int32, device=logits.device)
  output = torch.empty(n, dtype=torch.int64, device=logits.device)
  _sample_tiles[(n, tiles)](
    logits,
    probs,
    temperatures,
    keys,
    scores,
    tokens,
    vocab,
    logits.stride(0),
    probs.stride(0),
    tiles,
    1024,
    filtered,
  )
  _sample_reduce[(n,)](scores, tokens, output, vocab, tiles, triton.next_power_of_2(tiles))
  return output
