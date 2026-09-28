"""Lazy loader for the TVM-FFI kernel module."""

import os
from functools import lru_cache
from pathlib import Path


def _library_path() -> Path:
  override = os.environ.get("MINIINFER_KERNELS_LIBRARY")
  if override:
    return Path(override).expanduser().resolve()
  return Path(__file__).resolve().parent / "lib" / "libminiinfer_kernels.so"


@lru_cache(maxsize=1)
def load_kernels():
  try:
    import tvm_ffi
  except ImportError as exc:
    raise RuntimeError(
      "MiniInfer CUDA kernels require apache-tvm-ffi. Install the project dependencies first."
    ) from exc

  library = _library_path()
  if not library.is_file():
    raise RuntimeError(
      f"MiniInfer CUDA kernel library was not found at {library}. "
      "Build it with: ./kernels/csrc/build.sh"
    )
  return tvm_ffi.load_module(library)


def is_available() -> bool:
  """Return whether the TVM-FFI runtime and compiled kernel library are present."""
  try:
    import tvm_ffi  # noqa: F401
  except ImportError:
    return False
  return _library_path().is_file()
