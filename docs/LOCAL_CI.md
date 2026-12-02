# MiniInfer Local CI/CD Test Scheme

Local tiered CI/CD pipeline for the pure C++20 control plane (`csrc/scheduler/`) and Python/CUDA data plane (`miniinfer/engine/`).

## Quick Commands

```bash
# Default fast gate (~10s, CPU-only — safe for every commit / pre-push)
bash scripts/ci_local.sh --fast

# Real GPU end-to-end gate (~40s, requires CUDA + local model)
bash scripts/ci_local.sh --gpu

# Full local CI (all 4 gates)
bash scripts/ci_local.sh --all
```

## Gate Matrix

| Gate | Tier | Target | What It Verifies |
| :--- | :--- | :--- | :--- |
| **1. Static Hygiene** | `--fast` | `miniinfer/`, `tests/`, `csrc/scheduler/` | No Rust leftovers (`miniinfer-engine/`, `rust/`, `rust_control_plane`), zero `page_size` assumptions inside `csrc/scheduler/`, `ruff check` clean on the C++ control plane seam. |
| **2. C++20 ASAN/UBSAN** | `--fast` | `csrc/scheduler/` → `build/cpp_scheduler/` | Incremental CMake+Ninja build, `ldd` verifies **zero `libtorch.so` linkage** on `miniinfer_scheduler*.so`, and runs `miniinfer_scheduler_tests` (20 unit tests + 20,000-step `BlockPool`/`PrefixIndex` fuzz + 2,000-step multi-group hybrid fuzz under ASAN+UBSAN with leak detection). |
| **3. Python Seam (CPU)** | `--fast` | `tests/test_cpp_scheduler.py` | `pybind11` `ExecutionPlan` lifetime (`keep_alive`), pure-Python `upload_packed`, SWA `replayable` window boundary, `repos` atomic single-step moves, lazy soft TTL, and namespace isolation. |
| **4. Real GPU E2E** | `--gpu` | `tests/test_cpp_engine_e2e.py` | Real `LLMEngine` + `Qwen3-0.6B` on CUDA: cold vs warm 48-token prefix reuse with greedy token-exactness, cross-namespace isolation, concurrent batch + mid-flight cancel with zero leaked slots, and `MINIINFER_DATA_PLANE_SYNC_DEBUG=error` steady-state zero implicit CUDA sync guard. |

## Environment Variables

- `MINIINFER_TEST_MODEL`: local HF model path for Gate 4 (default: `/home/lzy/models/Qwen3-0.6B`).
- `MINIINFER_DATA_PLANE_SYNC_DEBUG`: `off` (default) | `warn` | `error` — arms `torch.cuda.set_sync_debug_mode` around steady-state `ModelRunner.forward` calls.
- `MINIINFER_VENV_BIN`: override virtualenv bin directory (default: `.venv/bin`).
- `MINIINFER_CPP_BUILD_DIR`: override CMake build directory (default: `build/cpp_scheduler`).

## Optional Git Hook (`pre-push`)

To run the fast CPU + ASAN/UBSAN gate automatically before every `git push`:

```bash
cat <<'EOF' > .git/hooks/pre-push
#!/usr/bin/env bash
exec bash scripts/ci_local.sh --fast
EOF
chmod +x .git/hooks/pre-push
```
