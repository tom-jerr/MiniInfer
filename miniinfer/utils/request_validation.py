"""Host preflight shared by the public API and direct Rust plane submission."""

from dataclasses import replace
from numbers import Integral

from .sampling_params import SamplingParams


def validate_request(prompt, params, max_context_len, vocab_size=None):
  if not isinstance(params, SamplingParams):
    raise ValueError("sampling_params must be SamplingParams")
  # Revalidate mutable caller parameters and own a snapshot before admission.
  params = replace(params)
  tokens = list(prompt)
  if not tokens:
    raise ValueError("a prompt must have at least one token")
  limit = (1 << 32) if vocab_size is None else min(int(vocab_size), 1 << 32)
  if any(
    isinstance(token, bool) or not isinstance(token, Integral) or not 0 <= token < limit
    for token in tokens
  ):
    raise ValueError(
      "prompt contains a token outside the model vocabulary or uint32 token namespace"
    )
  if len(tokens) + max(params.max_tokens - 1, 0) > max_context_len:
    raise ValueError("prompt plus generated context exceeds max_context_len")
  return [int(token) for token in tokens], params
