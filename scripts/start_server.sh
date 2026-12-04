#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-${MINIINFER_MODEL:-/home/lzy/models/Qwen3-0.6B}}"
PORT="${2:-8000}"
HOST="${MINIINFER_HOST:-0.0.0.0}"

PYTHON="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

# Build C++ extensions automatically if missing.
if ! ls "${ROOT_DIR}/build/cpp"/miniinfer_server*.so >/dev/null 2>&1; then
  echo "[start_server] Building C++20 extensions..."
  cmake -S "${ROOT_DIR}/csrc" -B "${ROOT_DIR}/build/cpp" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ \
    -DPython3_EXECUTABLE="${PYTHON}"
  cmake --build "${ROOT_DIR}/build/cpp" --parallel 4
fi

exec "${PYTHON}" "${ROOT_DIR}/scripts/serve.py" \
  --model "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  "${@:3}"
