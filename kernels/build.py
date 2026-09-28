"""Build MiniInfer's framework-neutral TVM-FFI CUDA kernel library."""

import argparse
import shutil
from pathlib import Path

import tvm_ffi.cpp

ROOT = Path(__file__).resolve().parents[1]
CSRC = ROOT / "kernels" / "csrc"
OUTPUT_DIR = ROOT / "kernels" / "lib"
BUILD_DIR = ROOT / "build" / "tvm_ffi_kernels"


def build(verbose: bool = True) -> Path:
  """Compile all CUDA sources into the module loaded by ``miniinfer.kernels``."""
  built_library = Path(
    tvm_ffi.cpp.build(
      name="miniinfer_kernels",
      sources=[
        str(CSRC / "ops" / "store_kv_cache.cu"),
        str(CSRC / "ops" / "vector_add.cu"),
      ],
      extra_cuda_cflags=["-O3", "-lineinfo"],
      extra_include_paths=[str(CSRC)],
      build_directory=str(BUILD_DIR),
      output="libminiinfer_kernels.so",
    )
  ).resolve()
  OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
  output = OUTPUT_DIR / built_library.name
  shutil.copy2(built_library, output)
  if verbose:
    print(f"Built MiniInfer TVM-FFI kernels: {output}")
  return output


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.parse_args()
  build()


if __name__ == "__main__":
  main()
