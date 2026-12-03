#!/usr/bin/env bash
# Local CI/CD test runner for MiniInfer (C++20 control plane + Python data plane).
# Usage:
#   bash scripts/ci_local.sh [--fast | --gpu | --all]
#
# Tiers:
#   --fast (default): Hygiene gates + C++20 ASAN/UBSAN tests + CPU pybind11 tests (~10s)
#   --gpu           : Real CUDA GPU end-to-end tests + zero-sync debug gate (~40s)
#   --all           : Both --fast and --gpu

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_BIN="${MINIINFER_VENV_BIN:-$ROOT/.venv/bin}"
PYTHON="${PYTHON:-$VENV_BIN/python}"
PYTEST="${PYTEST:-$VENV_BIN/pytest}"
RUFF="${RUFF:-$VENV_BIN/ruff}"
BUILD_DIR="${MINIINFER_CPP_BUILD_DIR:-$ROOT/build/cpp}"

MODE="${1:---fast}"
case "$MODE" in
  --fast|--gpu|--all) ;;
  -h|--help)
    sed -n '2,10p' "$0"
    exit 0
    ;;
  *)
    echo "Unknown mode: $MODE (expected --fast, --gpu, or --all)" >&2
    exit 2
    ;;
esac

step() {
  echo
  echo "============================================================"
  echo "[CI] $1"
  echo "============================================================"
}

run_fast() {
  step "Gate 1/3: Static hygiene & architecture invariants"
  for forbidden in miniinfer-engine rust miniinfer_engine.so; do
    if [[ -e "$ROOT/$forbidden" ]]; then
      echo "FAIL: forbidden Rust artifact still exists: $forbidden" >&2
      exit 1
    fi
  done

  if grep -rnE "rust_control_plane|rust_binding|miniinfer_engine" \
      "$ROOT/miniinfer" "$ROOT/tests" \
      --include="*.py" \
      --exclude="test_cpp_scheduler.py" >/dev/null 2>&1; then
    echo "FAIL: leftover Rust control-plane references found:" >&2
    grep -rnE "rust_control_plane|rust_binding|miniinfer_engine" \
      "$ROOT/miniinfer" "$ROOT/tests" \
      --include="*.py" \
      --exclude="test_cpp_scheduler.py" >&2
    exit 1
  fi

  if grep -rn "page_size" "$ROOT/csrc/scheduler" --exclude-dir=tests \
      | grep -vE ':[0-9]+:[[:space:]]*//' >/dev/null 2>&1; then
    echo "FAIL: csrc/scheduler/ must remain page_size-agnostic (BlockPool operates in block units):" >&2
    grep -rn "page_size" "$ROOT/csrc/scheduler" --exclude-dir=tests \
      | grep -vE ':[0-9]+:[[:space:]]*//' >&2
    exit 1
  fi

  if [[ -x "$RUFF" ]]; then
    "$RUFF" check \
      "$ROOT/miniinfer/engine/cpp_control_plane.py" \
      "$ROOT/miniinfer/engine/cpp_detokenizer.py" \
      "$ROOT/miniinfer/server/cpp_http_server.py" \
      "$ROOT/miniinfer/server/cpp_frontend.py" \
      "$ROOT/tests/csrc/test_cpp_scheduler.py" \
      "$ROOT/tests/csrc/test_cpp_tokenizer_and_server.py" \
      "$ROOT/tests/csrc/test_cpp_frontend.py" \
      "$ROOT/tests/csrc/test_cpp_engine_e2e.py"
  fi
  echo "OK: hygiene gates passed."

  step "Gate 2/3: C++20 build + zero-libtorch check + ASAN/UBSAN unit & fuzz suite"
  CXX_COMPILER="${CXX:-$(command -v clang++ || command -v g++)}"
  cmake -S "$ROOT/csrc" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$CXX_COMPILER" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DPython3_EXECUTABLE="$PYTHON" >/dev/null
  cmake --build "$BUILD_DIR" --parallel "${MINIINFER_BUILD_JOBS:-4}"
  ln -sf "$BUILD_DIR/compile_commands.json" "$ROOT/compile_commands.json"

  MODS=(miniinfer_scheduler miniinfer_tokenizer miniinfer_server miniinfer_frontend)
  for mod in "${MODS[@]}"; do
    SO_FILE="$(ls "$BUILD_DIR"/${mod}*.so | head -n 1)"
    if [[ -z "$SO_FILE" ]]; then
      echo "FAIL: ${mod}*.so not built in $BUILD_DIR" >&2
      exit 1
    fi
    if ldd "$SO_FILE" | grep -i "libtorch" >/dev/null 2>&1; then
      echo "FAIL: $SO_FILE must NOT link libtorch.so!" >&2
      ldd "$SO_FILE" | grep -i "libtorch" >&2
      exit 1
    fi
    echo "OK: $(basename "$SO_FILE") has zero libtorch linkage."
  done

  for bin in miniinfer_scheduler_tests miniinfer_tokenizer_tests miniinfer_server_tests miniinfer_frontend_tests; do
    ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
    UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
      "$BUILD_DIR/$bin"
  done

  step "Gate 3/3: Python pybind11 binding & control-plane contract tests (CPU)"
  PYTESTS=(
    "$ROOT/tests/csrc/test_cpp_scheduler.py"
    "$ROOT/tests/csrc/test_cpp_tokenizer_and_server.py"
    "$ROOT/tests/csrc/test_cpp_frontend.py"
  )
  "$PYTEST" -q "${PYTESTS[@]}"
}

run_gpu() {
  step "Gate 4/4: Real GPU end-to-end + prefix reuse + namespace + zero-sync guard"
  "$PYTEST" -v "$ROOT/tests/test_cpp_engine_e2e.py"
}

if [[ "$MODE" == "--fast" || "$MODE" == "--all" ]]; then
  run_fast
fi
if [[ "$MODE" == "--gpu" || "$MODE" == "--all" ]]; then
  run_gpu
fi

echo
echo "[CI] ALL REQUESTED GATES PASSED ($MODE)."
