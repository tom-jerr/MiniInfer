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
BUILD_DIR="${MINIINFER_CPP_BUILD_DIR:-$ROOT/build/cpp_scheduler}"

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
      "$ROOT/tests/test_cpp_scheduler.py" \
      "$ROOT/tests/test_cpp_engine_e2e.py"
  fi
  echo "OK: hygiene gates passed."

  step "Gate 2/3: C++20 build + zero-libtorch check + ASAN/UBSAN unit & fuzz suite"
  cmake -S "$ROOT/csrc/scheduler" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DPython3_EXECUTABLE="$PYTHON" >/dev/null
  cmake --build "$BUILD_DIR"

  SO_FILE="$(ls "$BUILD_DIR"/miniinfer_scheduler*.so | head -n 1)"
  if [[ -z "$SO_FILE" ]]; then
    echo "FAIL: miniinfer_scheduler*.so not built in $BUILD_DIR" >&2
    exit 1
  fi
  if ldd "$SO_FILE" | grep -i "libtorch" >/dev/null 2>&1; then
    echo "FAIL: $SO_FILE must NOT link libtorch.so!" >&2
    ldd "$SO_FILE" | grep -i "libtorch" >&2
    exit 1
  fi
  echo "OK: $(basename "$SO_FILE") has zero libtorch linkage."

  ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
  UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    "$BUILD_DIR/miniinfer_scheduler_tests"

  step "Gate 3/3: Python pybind11 binding & control-plane contract tests (CPU)"
  "$PYTEST" -q "$ROOT/tests/test_cpp_scheduler.py"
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
