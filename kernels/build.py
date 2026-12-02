"""Build MiniInfer's framework-neutral TVM-FFI CUDA kernel library.

The kernels live in ``kernels/csrc`` and are exported as plain TVM-FFI functions
(no torch extension, no pybind11), so the same ``.so`` can be driven from the
PyTorch engine, the Rust-driven path and the unit tests.  CuTe-based ops need a
CUTLASS checkout; it is resolved in this order:

1. ``$MINIINFER_CUTLASS_DIR`` (the directory that contains ``include/cutlass``),
2. ``third_party/cutlass`` next to this repository,
3. a CUTLASS checkout inside the CUDA-learn workspace, if one is present.

Only the common ``cute`` headers are used, so any CUTLASS 3.x/4.x checkout works.
"""

import argparse
import os
import shutil
from pathlib import Path

import tvm_ffi.cpp

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "kernels" / "csrc"
OUTPUT_DIR = ROOT / "kernels" / "lib"
BUILD_DIR = ROOT / "build" / "tvm_ffi_kernels"

#: Ops that make up the module.  ``rope`` and ``store_kv_cache`` pick their
#: kernels from a table of template instantiations keyed by shape; see the
#: dispatch notes in each ``.cu``.
SOURCES = [
  "ops/gemm.cu",
  "ops/gemm_int8.cu",
  "ops/gemm_w8a8.cu",
  "ops/gemm_dequant.cu",
  "ops/rope.cu",
  "ops/store_kv_cache.cu",
  "ops/vector_add.cu",
  "ops/kv_int8.cu",
  "ops/greedy_sampling.cu",
]

CUTLASS_CANDIDATES = [
  ROOT / "third_party" / "cutlass",
  Path("/home/lzy/cuda_learn/third_party/cutlass"),
  Path.home() / "cuda_learn" / "third_party" / "cutlass",
]


def cutlass_include_dir() -> Path:
  """Directory to add as ``-I`` so that ``<cute/tensor.hpp>`` resolves."""
  override = os.environ.get("MINIINFER_CUTLASS_DIR")
  candidates = [Path(override).expanduser()] if override else []
  candidates += CUTLASS_CANDIDATES
  for candidate in candidates:
    include = candidate / "include"
    if (include / "cute" / "tensor.hpp").is_file():
      return include
  searched = "\n  ".join(str(c / "include") for c in candidates)
  raise RuntimeError(
    "CUTLASS was not found; the CuTe kernels need a CUTLASS checkout.\n"
    "  git submodule add https://github.com/NVIDIA/cutlass third_party/cutlass\n"
    "or point MINIINFER_CUTLASS_DIR at an existing checkout.  Searched:\n  " + searched
  )


def compute_capability() -> str:
  """``sm_XY`` for the visible GPU, defaulting to sm_89 (Ada) for cross-builds."""
  try:
    import torch
  except ImportError:
    return "89"
  if not torch.cuda.is_available():
    return "89"
  try:
    major, minor = torch.cuda.get_device_capability()
  except (RuntimeError, AssertionError):  # driver/device query hiccup
    return "89"
  return f"{major}{minor}"


def build(verbose: bool = True) -> Path:
  """Compile all CUDA sources into the module loaded by ``kernels``."""
  include = cutlass_include_dir()
  arch = compute_capability()
  built_library = Path(
    tvm_ffi.cpp.build(
      name="miniinfer_kernels",
      sources=[str(CSRC / source) for source in SOURCES],
      extra_cuda_cflags=[
        "-O3",
        "-lineinfo",
        "-std=c++17",
        "--expt-relaxed-constexpr",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
      ],
      extra_include_paths=[str(CSRC), str(include)],
      build_directory=str(BUILD_DIR),
      output="libminiinfer_kernels.so",
    )
  ).resolve()
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  output = OUTPUT_DIR / built_library.name
  shutil.copy2(built_library, output)
  if verbose:
    print(f"Built MiniInfer TVM-FFI kernels: {output} (cutlass={include}, sm_{arch})")
  return output


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.parse_args()
  build()


if __name__ == "__main__":
  main()
