"""Attention backends that implement the native block-table contract."""

from .base_backend import AttentionBackend

__all__ = [
  "AttentionBackend",
  "FlashInferBackend",
  "FlashInferMetadata",
  "Int8KVBackend",
  "Int8KVMetadata",
]


def __getattr__(name):
  if name in {"FlashInferBackend", "FlashInferMetadata"}:
    from .flashinfer_backend import FlashInferBackend, FlashInferMetadata

    return locals()[name]
  if name in {"Int8KVBackend", "Int8KVMetadata"}:
    from .int8_backend import Int8KVBackend, Int8KVMetadata

    return locals()[name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
