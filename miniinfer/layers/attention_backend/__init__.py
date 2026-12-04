"""Attention backends that implement the native block-table contract."""

from .base_backend import AttentionBackend

__all__ = [
  "AttentionBackend",
  "FlashInferBackend",
  "FlashInferMetadata",
]


def __getattr__(name):
  if name in {"FlashInferBackend", "FlashInferMetadata"}:
    from .flashinfer_backend import FlashInferBackend, FlashInferMetadata

    return locals()[name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
