__all__ = [
  "apply_activation",
  "get_activation",
  "get_attention",
  "causal_mask",
  "AttentionImpl",
  "AttentionBackend",
  "VocabEmbedding",
  "LMHead",
  "linear",
  "softmax",
  "RMSNorm",
  "RotaryEmbedding",
  "Sampler",
]


def __getattr__(name: str):
  if name in {"apply_activation", "get_activation"}:
    from .activation import apply_activation, get_activation

    return {
      "apply_activation": apply_activation,
      "get_activation": get_activation,
    }[name]
  if name in {"get_attention", "causal_mask", "AttentionImpl"}:
    from .attention import AttentionImpl, causal_mask, get_attention

    return {
      "get_attention": get_attention,
      "causal_mask": causal_mask,
      "AttentionImpl": AttentionImpl,
    }[name]
  if name == "AttentionBackend":
    from .attention_backend import AttentionBackend

    return AttentionBackend
  if name in {"VocabEmbedding", "LMHead"}:
    from .embedding import LMHead, VocabEmbedding

    return {
      "VocabEmbedding": VocabEmbedding,
      "LMHead": LMHead,
    }[name]
  if name == "RMSNorm":
    from .layernorm import RMSNorm

    return RMSNorm
  if name in {"linear", "softmax"}:
    from .linear import linear, softmax

    return {
      "linear": linear,
      "softmax": softmax,
    }[name]
  if name == "RotaryEmbedding":
    from .position_encoding import RotaryEmbedding

    return RotaryEmbedding
  if name == "Sampler":
    from .sample import Sampler

    return Sampler
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
