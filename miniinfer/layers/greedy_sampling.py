"""Greedy reduction and future scatter with a device-side invalid receipt.

Masked -inf is legal, but NaN/+inf or no finite candidate returns -1. The
sampling result stays unchanged; a speculative embedding sees a safe token.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _native():
  from kernels._ffi import is_available, load_kernels

  if is_available():
    library = load_kernels()
    greedy = getattr(library, "checked_greedy", None)
    scatter = getattr(library, "safe_scatter_future", None)
    if greedy is not None and scatter is not None:
      return greedy, scatter
  return None


@triton.jit
def _greedy_tiles(
  Logits,
  Scores,
  Tokens,
  Output,
  V: tl.constexpr,
  STRIDE: tl.constexpr,
  TILES: tl.constexpr,
  BLOCK: tl.constexpr,
):
  row, tile = tl.program_id(0), tl.program_id(1)
  col = tile * BLOCK + tl.arange(0, BLOCK)
  valid = col < V
  values = tl.load(Logits + row * STRIDE + col, valid, other=-float("inf")).to(tl.float32)
  bad = tl.sum(((values != values) | (values == float("inf"))).to(tl.int32), 0) > 0
  maximum = tl.max(tl.where(values != values, -float("inf"), values), 0)
  token = tl.min(tl.where(valid & (values == maximum), col, 2147483647), 0)
  if TILES == 1:
    legal = ~bad & (maximum > -float("inf")) & (maximum < float("inf"))
    tl.store(Output + row, tl.where(legal, token, -1).to(tl.int64))
  else:
    tl.store(Scores + row * TILES + tile, tl.where(bad, float("inf"), maximum))
    tl.store(Tokens + row * TILES + tile, token)


@triton.jit
def _greedy_reduce(Scores, Tokens, Output, TILES: tl.constexpr, BLOCK: tl.constexpr):
  row = tl.program_id(0)
  col = tl.arange(0, BLOCK)
  scores = tl.load(Scores + row * TILES + col, col < TILES, other=-float("inf"))
  tokens = tl.load(Tokens + row * TILES + col, col < TILES, other=2147483647)
  maximum = tl.max(scores, 0)
  token = tl.min(tl.where(scores == maximum, tokens, 2147483647), 0)
  legal = (maximum > -float("inf")) & (maximum < float("inf"))
  tl.store(Output + row, tl.where(legal, token, -1).to(tl.int64))


def checked_argmax(logits):
  """Lowest-index maximum, with invalid rows reported at the result boundary."""
  if logits.ndim != 2 or not 0 < logits.shape[1] < 1 << 31 or logits.stride(1) != 1:
    raise ValueError("greedy sampling requires row-contiguous nonempty vocabulary logits")
  if not logits.is_cuda or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
    maximum, indices = logits.max(-1)
    return torch.where(torch.isfinite(maximum), indices, -1)
  n, vocab = logits.shape
  output = torch.empty(n, dtype=torch.int64, device=logits.device)
  if not n:
    return output
  tiles = triton.cdiv(vocab, 4096)
  native = _native()
  if native is not None:
    scratch = torch.empty(n * tiles * 16, dtype=torch.uint8, device=logits.device)
    native[0](logits, scratch, output)
    return output
  scores = (
    torch.empty((n, tiles), dtype=torch.float32, device=logits.device) if tiles > 1 else output
  )
  tokens = torch.empty((n, tiles), dtype=torch.int32, device=logits.device) if tiles > 1 else output
  _greedy_tiles[(n, tiles)](
    logits,
    scores,
    tokens,
    output,
    vocab,
    logits.stride(0),
    tiles,
    min(4096, triton.next_power_of_2(vocab)),
  )
  if tiles > 1:
    _greedy_reduce[(n,)](scores, tokens, output, tiles, triton.next_power_of_2(tiles))
  return output


@triton.jit
def _scatter_future(
  Future,
  Slots,
  Tokens,
  N: tl.constexpr,
  STRIDE: tl.constexpr,
  VOCAB: tl.constexpr,
  SIZE: tl.constexpr,
  BLOCK: tl.constexpr,
):
  col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
  valid = col < N
  slot = tl.load(Slots + col, valid, other=0)
  token = tl.load(Tokens + col * STRIDE, valid, other=0)
  tl.store(
    Future + slot, tl.minimum(tl.maximum(token, 0), VOCAB - 1), valid & (slot >= 0) & (slot < SIZE)
  )


def scatter_future(future, slots, sampled, vocab):
  """Preserve the error receipt; only the speculative embedding is bounded."""
  if sampled.ndim != 1 or slots.shape != sampled.shape or vocab <= 0:
    raise ValueError("future scatter requires one sampled token per slot and a positive vocabulary")
  if (
    future.ndim != 1
    or not future.is_contiguous()
    or future.device != slots.device
    or future.device != sampled.device
    or future.dtype != torch.int64
    or sampled.dtype != torch.int64
    or slots.dtype not in (torch.int32, torch.int64)
  ):
    raise ValueError("future scatter requires colocated int64 future/tokens and int32/int64 slots")
  if not future.is_cuda:
    future.index_copy_(0, slots.long(), sampled.clamp(0, vocab - 1))
  elif sampled.numel():
    native = _native()
    if native is not None:
      native[1](future, slots, sampled, vocab)
    else:
      _scatter_future[(triton.cdiv(sampled.numel(), 128),)](
        future, slots, sampled, sampled.numel(), sampled.stride(0), vocab, future.numel(), 128
      )
