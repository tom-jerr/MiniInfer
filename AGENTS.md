# MiniInfer engineering context

MiniInfer is a readable, performance-oriented LLM inference engine used to study and implement serving ideas. Preserve correctness and explain the measured cost of an optimization. The numbers in `README.md` describe particular models, hardware, backends and workloads; do not treat them as universal performance claims.

## Current paths and migration state

- The existing Python engine enters through `miniinfer/engine/llm_engine.py`. It owns the production-style single-process path, optional ZMQ multi-process path, batching, PyTorch model runner, CUDA graphs, overlap executor and GPU KV storage. Trace the actual call path before changing its behavior.
- `miniinfer-engine/` is an in-progress Rust control plane. `fsm.rs`, `scheduler.rs`, `kv.rs` and `radix.rs` own request state, scheduling decisions, logical page accounting and the prefix index. `arena.rs` and `py.rs` expose a versioned byte packet through pyo3.
- `miniinfer/engine/rust_binding.py` reads the Rust packet layout from the extension. `rust_control_plane.py` drives the existing `ModelRunner` from that packet. This seam is exercised by tests, but the ordinary `LLMEngine` entry point has not been replaced with it.
- `rust_control_plane.py` also owns the overlap seam: a device-resident `future_input_map` (sampled tokens scatter into it, the next step's decode inputs gather from it), one pinned result slot + CUDA event per arena, a `(in_flight_depth + 1)`-slot arena ring, and `in_flight_depth` (0 = strictly synchronous, 1 = plan/launch step N+1 before committing N). Rust stages logically-free pages behind `Engine.enable_device_fence()` / `Engine.device_fence(batch_id)`; only the data plane can confirm the device is done with a page.
- **Physical placement is the implemented first slice of the unified-pool rent plan** (`miniinfer-engine/src/placement.rs`, packet ABI v2; design `docs/统一池_Rust_Python协同与Overlap实施方案.md`). A fixed virtual page namespace sits above an independent physical frame frontier, so a capacity change never moves a page id or a tensor view. `Engine.enable_placement(physical_pages, span_pages)` (pyo3; only when `RustControlPlane.over(..., physical_pages=N)` is asked) hands Python a fixed-size `page_map` mirror; `PlacementExecutor` executes the packet's `action_bind`/`action_move` sections on the ordered forward stream, and the driver only ACKs a move after the copy's event fires (`RustControlPlane.step` commits action-only packets, `move_page`, `shrink_physical`). `PhysicalPlacement::drain_batch` / `drain_step` → `KvPool::reserve_drain_batch` → `Engine.reserve_drain_batch` is the reverse-lending primitive (bytes going back to the state side): a page above the target moves into a free frame below it, a batch of up to `max_running·max_pages + 1` moves shares one packet (one device round trip, but still one ACK per op), and a page with a live owner, radix lock or transfer lease is reported `blocked` rather than destroyed — a full low end therefore shrinks honestly instead of corrupting a prefix. `RustControlPlane.shrink_physical(target, batch=16)` drives it and commits `resize_physical` only once the tail is empty. **Capacity moves both ways**, driven by the ledger: with placement enabled the *virtual namespace* is sized from the tensor span while the *physical frontier* is the capacity, so (a) a frame shortage calls `kv_cache_mgr.reclaim_hook` (the unified pool's `_unified_reclaim_kv`), which hands *unreferenced boundary-side* state slots to KV, and the frontier grows over the lent bytes (`tests/test_rust_gpu_e2e_hybrid_yield.py`; `StatePool` fills slots from the low end so that tail stays free — with the old order the first snapshot landed on the highest slot and pinned the boundary); (b) a starved checkpoint pool (`free_slots == 0`) first drains the free high frames (`shrink_physical`) and then `kv_cache_mgr.shrink_hook` (`LLMEngine._unified_lend_to_state`) hands that byte range back as checkpoint slots — `StatePool.reclaim_tail_slots` no longer truncates the views, it only moves the usable limit, so `restore_tail_slots` returns the same addresses (`tests/test_rust_gpu_e2e_hybrid_both_ways.py`). A drain's movable set is now decided **per page** (`UnifiedRadixIndex::locked_page_ids`): a running request protects only the pages on its own locked path, so cached pages can still be compacted inside a live session (the old `lock_count() != 0` gate refused every drain while any request ran; `placement_ledger.rs::a_drain_moves_cached_pages_while_another_request_holds_a_lock`). Limits: a drain needs free frames *below* its target (the allocator fills low-first), so the reverse lend only fires when the frontier has slack, and the byte/slot arithmetic is rounded up to whole pages. Both directions are opt-in (`RustControlPlane(..., state_lend=True)`, needs physical placement; default off = fixed partition, like every other capacity policy here). `benchmark/bench_hybrid_rust_multiturn.py` reports the Rust plane's own multi-turn numbers from the packet rows (page hit = `prefix_len`, state hit = the row's checkpoint handle) under `MINIINFER_UNIFIED_POOL` × `state_lend`. Measured on the 0.8B (`benchmark/bench_state_lend.py`, 4 sessions × 3 concurrent turns, 48-token prompts, frontier 8 or 16 frames): `state_lend=0` completes **0/12** requests (`KvOutOfPages`, the honest answer for a 16-page live set in 7–15 frames), `state_lend=1` completes **12/12** after lending one checkpoint slot (+1616 tokens ≈ 101 pages, frontier 8→109 / 16→117) at 24–25 tok/s and 884–1088 ms per concurrent turn. `physical_pages` counts the sentinel (frame 0), so `enable_placement(3, ..)` means two usable frames. Tests: `cargo test` (placement unit + proptest + ledger), `pytest -q tests/test_rust_placement_seam.py` (packet/executor/drain with real byte comparison), `pytest -q tests/test_rust_gpu_e2e_placement.py --model <0.6B>` (dense model, depth 0/1, tight frontier, moves, drain, shrink/grow, token equality). Measured move cost (`benchmark/bench_placement_move.py`, 0.6B dense, page_size 16, 1.75 MiB envelope): one controlled `move_page` = 0.28–0.94 ms median across processes (4–13 GB/s effective, both directions, including the reserve/ACK round trip and its stream sync); an 8-page drain = 2.8–4.8 ms per-page (`batch=1`, median 3.42 ms) vs **0.72–1.83 ms batched (median 0.94 ms, 0.12 ms/page) — 3.6× median**, so a hundred-page capacity transfer is a ~10 ms maintenance window rather than a per-page sync. Both are well under re-prefilling the 16 tokens a page holds (~2–4 ms at this batch), which is the inequality a borrow decision rests on. The storage's `page_map` belongs to the plane for its lifetime: `enable_placement` refuses a storage that already has a mapping owner, and a later Python-path run over the same storage must not inherit a map whose frames the ledger no longer maintains (`tests/test_rust_gpu_e2e_placement.py` resets it explicitly and turns the Python prefix cache off so the reference recomputes instead of reading bytes the plane has overwritten).
- **Admission is all-or-nothing per step.** `Scheduler::step` unadmits every request it admitted *after* the one whose `prepare` failed — those hold no pages, and leaving them `Running` built a step with an empty page ledger (`PageLedgerMismatch: request N holds 0 pages but this step needs 2`, reproducible with three 2-page prompts against a 3-frame frontier). Preempted requests go back to the queue head in FIFO order; a fence can always advance because `RustControlPlane.step()` commits even an empty packet.
- **The Rust control plane drives the hybrid (Qwen3.5) model** (`manages_own_state`) as of this round: the packet's spare row u32s carry the state handle (`r_state_slot` = `slot + 1`, `r_state_generation`), the ledger clamps every prefix match to the deepest page boundary whose node holds a checkpoint (`Scheduler::set_hybrid`, `UnifiedRadixIndex::state_boundary`, `RadixNode.state`), and `action_free_state` gives a dropped checkpoint's pool reference back to the driver (`RustControlPlane._apply_state_releases`, which skips stale generations instead of freeing the slot's new occupant). The driver owns the active slot pool (`req_pool_indices` addresses `pad_slot()` rows via `_wire_hybrid_state`), attaches each captured `(slot, seq_len)` after the step's tokens reach the ledger — the node takes its own `state_pool.acquire` and the driver releases the capture reference, without which the pool hands a live checkpoint to the next capture — and `set_hybrid` makes admission wait for a homogeneous step, because the hybrid forward refuses MIXED. Scope: device-tier snapshots, separate prefill/decode, and both eager and the model's own decode CUDA graph (`tests/test_rust_gpu_e2e_hybrid_graph.py` observes replays and matches the oracle); a hybrid host/flash state tier (`MINIINFER_HYBRID_HOST_STATE_SLOTS`) is refused loudly, because a spilled checkpoint lives off-device and the packet has no field to say so. Tests: `cargo test --test hybrid_state` (clamp, no-checkpoint, eviction release, no-mixed, dense still mixes), `pytest -q tests/test_rust_placement_seam.py` (the handle in the packet), `pytest -q tests/test_rust_gpu_e2e_hybrid.py` (HF oracle: cold prompt, second turn reuses the boundary, third turn reuses 64 deterministically, early stop does not leak, `in_flight_depth=1` overlap driver), `pytest -q tests/test_rust_gpu_e2e_hybrid_smallpool.py` (a 1-slot checkpoint pool degrades reuse and leaves the tokens unchanged), `pytest -q tests/test_rust_gpu_e2e_hybrid_graph.py` (`enforce_eager=False`; the decode graph replays and the tokens match). A third-turn near-tie diverges from HF under **both** drivers (the Python engine emits the same token the plane does), so that test asserts the join + determinism rather than the oracle.
- **Unified pool state views must not alias across slots.** `LLMEngine._build_unified_state_views` accumulated the within-slot offset across slots (`off` was not reset per slot), so slot `s`'s views resolved to `total − slot_bytes + off` and all 12 device state slots shared slot 0's bytes. One live checkpoint hides it (the hybrid e2e reuses a single boundary), but two checkpoints — a second warm run, two sessions, a longer turn chain — silently overwrite each other and a restore returns the wrong state: first token right, later ones drift, and only with the unified pool (`MINIINFER_UNIFIED_POOL=0` makes it disappear; it is why the Rust-driven hybrid diverged on a repeated warm prompt while the Python engine looked fine). Fixed and regressed by `tests/unittests/test_unified_pool.py::test_unified_state_views_do_not_alias_across_slots` (per-slot ranges disjoint, writing slot 1 leaves slot 0 at zero).
- The per-step host cost inside the runner, not the seam, was what starved the device: `benchmark/profile_rust_overlap.py` showed ~12% GPU utilisation with ~61 `cudaStreamSynchronize` per forward, all from flashinfer `plan()`/`begin_forward()` being called **per layer**. It is now issued once per step (`flashinfer_backend.py`, key = metadata epoch + wrapper + heads), and `CudaGraphRunner.replay` accepts a batch without `req_pool_indices`, so the Rust plane can drive graph decode. Result on the 0.6B fixture (GSM8K 100): GPU utilisation 12% → 70%, 316.6 → 1161.5 tok/s, accuracy unchanged, and `in_flight_depth = 1` vs `0` is within noise — the gap the overlap driver can hide is now under 1 ms/step.
- `kernels/` is a framework-neutral CUDA subproject exported through TVM-FFI (`kernels/build.py` → `kernels/lib/libminiinfer_kernels.so`, loaded by `kernels/_ffi.py`, wrapped in `kernels/ops.py`). Ops pick template instantiations by shape: `store_kv_cache` has a CuTe row-width table over the uint4/byte fallbacks, `rope` dispatches on (dtype, head_dim, NeoX/GPT-J, index type), and `gemm` splits on rows (streaming GEMV for decode-sized batches, CUTLASS 3.x collective with residue tiles above). CuTe needs CUTLASS: `$MINIINFER_CUTLASS_DIR` → `third_party/cutlass` → `~/cuda_learn/third_party/cutlass`; the arch comes from `torch.cuda.get_device_capability()`. `MINIINFER_DISABLE_CUDA_ROPE=1` falls back to the triton/torch RoPE for A/B.
- `miniinfer/layers/linear.py` is the single GEMM entry point for the dense path (LM head, attention and MLP projections all funnel through `linear`). `MINIINFER_GEMM_BACKEND` picks the backend: `auto` (default) uses the CuTe GEMM above `MINIINFER_GEMM_MIN_ROWS` rows and cuBLAS below, `cuda` always uses ours, `torch` never does, `int8` keeps weights as int8 + per-channel scales and runs the W8A16 GEMV for decode-sized batches (`MINIINFER_GEMM_INT8_MAX_ROWS`, default 64; prefill stays on fp16 because the int8 GEMV is 0.06–0.08× there). It is not a free win: the tensor-core path reaches 0.83–0.92× of cuBLAS at prefill sizes and the hand-written GEMV is 2–10× slower than cuBLAS at decode sizes, so `auto` deliberately keeps cuBLAS on the decode hot path. The benefit boundary of every op (rope / store_kv_cache / gemm, against the triton, torch and cuBLAS baselines) is measured by `benchmark/bench_cuda_ops.py` and written up in `docs/推理引擎性能优化_从接缝到Roofline.md`. Attention runs through flashinfer: a hand-written paged decode+extend kernel existed briefly and was deleted because it was 2.3× / 16.5× slower than flashinfer (no tensor cores, no split-K); redoing it means QK/PV through `SM80_16x8x16` mma plus split-K for decode.
- Qwen3.5 (`qwen3_5`) is a **hybrid** model: 24 of 32 layers are gated DeltaNet linear attention (`linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,conv1d,out_proj}` + fp32 recurrent state `(b, Hv, Dk, Dv)`), 8 are full attention (`head_dim=256`, q_proj emits per-head interleaved `[q|gate]`, partial RoPE 0.25, GQA). `miniinfer/config/model/qwen3_5.py` + `miniinfer/models/fused_qwen3_5.py` implement the **text tower** as a torch reference (against HF `transformers` 5.16.1 on the 0.8B checkpoint: greedy 32 tokens identical; `tests/unittests/test_qwen35_parity.py`). As of 2026-10-07 that test's **logits** assertion is red in this environment (`max(step_diffs)=0.719` vs the frozen `0.5` buffer) while the token-equality assertion above it still passes — the buffer is an old measurement of a torch/CUDA combination, not a tier-side regression. It **is** wired into the engine as of this round (`LLMEngine` → `Qwen35ForCausalLMWithState.forward_engine`): the 8 full-attention layers run through flashinfer + the engine's paged KV (`AttentionImpl` with `layer_id` = rank among full-attention layers, so the KV storage only allocates those layers), while the conv/recurrent state stays per request and is snapshotted into a `StatePool` at page boundaries. Prefix reuse needs both: `KVCacheManager.prefix_for_waiting_req` clamps the match to the deepest state boundary (`state_boundary_node`), truncating `prefix_indices`/`cache_protected_len` there, and `StepOutput` carries `prefill_state_hit_lens`/`prefill_page_hit_lens` next to the reused length. Knobs: `MINIINFER_HYBRID_STATE_SLOTS` (pool slots, default 8), `MINIINFER_HYBRID_SNAPSHOT_STRIDE_PAGES`, `MINIINFER_HYBRID_SNAPSHOT_KEEP` (default 2). Verified on the 0.8B: `tests/unittests/test_qwen35_engine_e2e.py` is token-exact against HF greedy with `enable_prefix_cache=True`, and the second turn of a session reuses 48/64 tokens (`hit == page_aligned(len-1)`). Note the memory shape of this family: text weights are 4.20 B params (8.4 GB fp16, 4.2 GB int8) and the recurrent state costs 2.1 MB per layer per sequence (49.5 MB/seq fp32) — for hybrid models the state, not the KV cache, dominates.
- `benchmark/bench_agent_multiturn.py` (dataset `benchmark/data/agent_multiturn/tau_bench_airline.jsonl`, real τ-bench trajectories; report `benchmark/data/agent_multiturn_report.md`) measures prefix-cache behaviour on multi-turn agent traffic. It reads the engine's existing `StepOutput.prefill_prefix_lens` / `prefill_extend_lens`, so no engine change was needed. Measured (8 sessions × 3 turns): hit rate 0.632 (per-turn 0.000/0.946/0.862), prefill tokens −63%, later-turn TTFT 90.4 ms vs 629.1 ms (6.96×), decode tok/s unchanged.
- `benchmark/build_l2l3_dataset.py` → `benchmark/data/agent_l2l3_32x6/` is the **constructed** workload that makes L2/L3 engage (the real τ-bench set does not: §5 of `docs/KV外置_tier_manager_方案与执行计划.md`). 32 sessions × 6 turns, one shared 2133-token system prompt, ~292 tokens/turn, byte-reproducible. Measured on the 0.8B / 8 GB box (`bench/bench_agent_multiturn.py` via the diag wrapper, waves of 6): state hit **0.238 → 0.511 (L2, 16 host slots) → 0.783 (L2+L3, 4 GiB flash)**, page hit flat at 0.887, later-turn TTFT median 7446/10225 → 7111/7506 → 5919 ms. L3 is not free: 218 writes (4.3 GB) + 134 reads (2.6 GB) cost wall time (87.5 s vs ~75 s for L2-only), and at `flash_full=384` the 4 GiB budget is entirely node-pinned (`flash_pinned=218`, `flash_evicted=0`) so further writes are honestly refused.
- `miniinfer/kvcache/transfer.py` is the H2D/D2H layer, aligned with SGLang's `L2Transfer` (local mirror: `.research/sglang/python/sglang/srt/mem_cache/l2_transfer.py:36-198` + `managers/cache_controller.py:53-97`): two dedicated streams (`d2h_stream`/`h2d_stream`), a `TransferTicket` with start/finish events, `poll/wait/sync` as the ack-queue drain, `record_stream` **after** the copy is enqueued, and a fence recorded on the **producer** stream (`producer_stream` = `overlap_executor.forward_stream` when overlap is on; the current stream otherwise) that D2H *and* H2D wait on. `MINIINFER_TIER_ASYNC=1` enables it (default off ⇒ sync copies, unchanged behaviour): the state-pool `spill()` admits `Writing`, submits the D2H, defers `commit` to `poll_commits()` and **holds a device-pool reference on the source slot until the bytes land**; the KV-page `offload()` defers `token_allocator.free(node.value)` to `poll_kv_tier()` — which is what lets `kv_tier_available()` drop its overlap ban. Both tiers wait on an in-flight handle in the read path (`commit_waits`) and skip it in `batch_exists`/`lookup`; `LLMEngine.poll_tier_transfers()` drains per step. Tests: `tests/unittests/test_tier_transfer.py` (7) plus async cases in `test_state_pool.py` / `test_kv_run_tier.py` / `test_kv_cache_state_boundary.py`, and `test_qwen35_host_tier.py` proves sync and async spill+hit deliver the *same greedy tokens*. Spec table + wiring: `docs/KV外置_tier_manager_方案与执行计划.md` §8.
- Two real bugs surfaced by the L3 experiment (fixed + regressed, §8.5 of that doc): (1) a full L3 raised `ValueError: tier full on Flash` **inside the forward** (killed a 32-session run at record 218); the flash admit path now reclaims through `TierDir.evict_candidates` (unpinned only) or returns `None` honestly, and registers *before* `flash.append` so a full budget leaves no orphan record; (2) an L2 snapshot and an L3 record of the *same* prefix shared one directory key, so recycling the L2 slot deleted a node-pinned L3 object (`ValueError: object 1 is pinned`); L3 keys are now salted (`_FLASH_KEY_SALT`), node-held L3 handles are pinned (`acquire_flash`), `prune_by_plan` skips pinned objects, and `has_flash()` lets the boundary lookup treat a dead handle as "no state".
- Two known failure modes when memory is tight (both pre-existing, both hit while validating int8/multi-engine runs): (1) the module-level quant registry (`_QUANT_WEIGHTS` in `miniinfer/layers/linear.py`) keeps the first engine's fp16 weights + int8 copies alive for the whole process, so a *second* engine built in the same process (e.g. the ON/OFF phases of `benchmark/bench_agent_multiturn.py`) gets a much smaller KV pool unless the registry is cleared; (2) with a small pool the scheduler retracts requests (`scheduler.py:_check_decode_mem`), and a retracted request that re-enters `running_batch` without a sampled token makes `prepare_for_decode` raise `IndexError: list index out of range` on `req.output_ids[-1]` (repro: `MINIINFER_GEMM_BACKEND=quant python benchmark/bench_agent_multiturn.py --model /home/lzy/models/Qwen3-0.6B`, 8 sessions; `--sessions 4` or `--gpu-util 0.97` avoids it). The hybrid path fails loudly instead (state-continuity check in `_forward_engine`).
- `MINIINFER_GEMM_BACKEND=int8|quant` is now also a **quantized-weight load path**: after `load_weights`, `quantize_weight_in_place_()` (`miniinfer/layers/linear.py`) re-quantizes every projection to int8 + per-channel scale tensor by tensor (`torch.cuda.empty_cache()` afterwards so the KV budget probe sees the real footprint), and `linear()` dispatches an int8 `weight` to `gemm_dequant` (W8A16, decode/qkv/head) or `gemm_w8a8` (int8 tensor cores, prefill dense). `Qwen35ForCausalLMWithState.quantize_weights()` does the same for the hybrid tower while keeping the (possibly tied) embedding in fp16 and giving `lm_head` its own int8 copy. Measured on the 4B text tower: 9.0 GB bf16 → 5.10 GB allocated (saved 3.91 GB), which is what makes it fit an 8 GB card (~0.4 GB left for a ~10k-token KV pool at `gpu_memory_utilization=0.95`). Measured: GSM8K-100 = 0.76 (76/100, `--max-seqs 1`, 10.4 tok/s decode, 2454 s). The older per-call path (`int8` with lazy quantization inside `linear`) still exists: it stores nn.Linear weights as int8 + per-channel scales on first use and runs the `gemm_int8` W8A16 GEMV for decode-sized batches (`MINIINFER_GEMM_INT8_MAX_ROWS`, default 64; prefill stays fp16 because that kernel is 0.06–0.08× there). It buys capacity (a 4.20 B text tower fits 8 GB only quantized) and batch-1 bandwidth (1.3–3.6× vs the fp16 GEMV, slightly ahead of cuBLAS on lm_head), not general speed: at batch 16 it is ~0.7× and GSM8K-100 moved 38→36 with it.
- `results/llama_cpp_vs_miniinfer_agent.md` is the measured llama.cpp-vs-MiniInfer comparison on the agent dataset (same models/GPU/config, `benchmark/bench_llama_cpp_agent.py` harness, commit `a4cb4c61`): reuse per turn (llama.cpp stateful slots 0.998 vs our radix 0.87/0.95), wall/throughput, KV-q8_0 and `-nkvo` (host-resident KV: decode −12.4×), and the 4B capacity gap (Q4_K_M 8 sessions vs our int8 1–2). Raw JSONs in `results/`.
- `results/论文构思_EdgeAgent-KV_端侧Agent推理加速.md` (v2) is the paper-shaped design on top of this repo: two state-object classes (KV page groups + recurrent-state snapshots), a copy-schedule-first tier manager, and quantization folded into the load-vs-recompute inequality, guarded by the reuse-working-set condition (EfficientAgent) and foreground-QoS/MC-pressure constraints. v2 folds in the corrections from the review in `local://paste-1.md` (SparKV retracted and dropped, KVSwap=MobiSys'26, Pensieve predates CachedAttention, CORE=MLSys'26 for the DVFS claim) and adds the 2026 agent-KV works (CacheScout/KVTether/EfficientAgent), a precise definition of the recursive-state snapshot (§4.1.1), and §8.9 master's/PhD theses. It builds on the thesis proposal `面向Agent场景的长上下文边缘设备大模型推理优化研究 - 副本.docx` in the repo root.
- `docs/混合模型_prefix_cache_对比_SGLang_vLLM_MiniInfer.md` compares how SGLang (main, commit `b87a241a`), vLLM (v0.30.0) and this repo implement hybrid prefix caching: per-component radix slots + deferred COW + branching repair vs. a shared block pool with per-block mamba state vs. our `snapshot_id` + fixed slot pool with explicit page truncation, plus the trade-offs of the sparse-snapshot/K=2/synchronous-copy choice. Upstream citations are `path:line` (SGLang local mirror) and `github.com/vllm-project/vllm/blob/v0.30.0/...`.
- `docs/混合模型_KV与递归状态共存的缓存设计.md` specifies the hybrid cache: a state pool of per-layer recurrent+conv snapshots, a `snapshot_id` on every radix node, and the rule that a prefix is reusable only when both the paged KV and a state snapshot exist at that boundary (otherwise fall back to the deepest snapshot boundary). It mirrors SGLang's `ComponentType.FULL`/`MAMBA` split in `.research/sglang/`.
- `docs/Rust_边界设计_TokenSpeed_SGLang对齐.md` explains the intended Rust/Python boundary. Some historical filenames and milestone descriptions there predate the current tree. For implementation status, use current source and tests as the authority.
- `docs/推理引擎性能优化_从接缝到Roofline.md` is the performance map for this round: every optimisation, its profile evidence, the measured roofline comparisons (1k/1k, 2k/1k, 20k) and the negative results. `benchmark/profile_rust_overlap.py` is the tool that produced them (`--no-profile` for true step time; its profiler inflates many-kernel steps).
- int8 KV cache is now an **engine path behind `MINIINFER_KV_DTYPE=int8`** (experimental): `attention_kv_int8_extend` (new; causal multi-row extend, 12–24 `(row, head)` pairs share one K/V pass per tile, pure SIMT) + `attention_kv_int8` (decode) + `store_kv_cache_int8`; `miniinfer/layers/attention_backend/int8_backend.py` selects it and `MHAKVCacheStorage` grows int8 K/V plus fp32 `[slots, kv_heads]` scale planes (capacity = `2·L·H·(D+4)` bytes/token). Constraints: independent pools only (the unified pool has no scale plane → auto-fallback with a log), layer-major layout, CUDA graphs off (eager), and `q`/`key`/`value` may be row-strided (fused-qkv splits) while `out` stays compact. Measured: 0.8B hybrid GSM8K-100 0.29 (fp16 KV 0.31), 0.6B dense 0.41 (0.38), agent multi-turn hit rate unchanged (0.609 / 0.632); the extend kernel is the cost (5.42 ms at T=prefix=1024, 8 q_heads/2 kv_heads, head_dim 128) and decode bandwidth/2× capacity is the payoff. Details: `kernels/csrc/README.md` (µbench) and `docs/KV量化_int方案与堆栈适配评估.md` (engine section).
- KV offload tiers, quantized KV and fully overlapped Rust-driven execution remain design directions. The device-resident `future_input_map` and the depth-1 overlap driver exist in the Rust path; `LLMEngine`'s own graph/overlap path is separate from them, and the Rust path only pays off once the runner's per-step host work is gone (see above).

## Ownership and correctness invariants

- Keep one authority for a running path's page IDs, generations, ownership and prefix index. In the Rust-driven path that authority is `KvPool` / `UnifiedRadixIndex`; the Python KV manager supplies physical tensors and must not independently make the same allocation decision.
- Rust plans contain CPU values, page IDs and host bytes. Python/PyTorch owns CUDA tensors, context, streams, events, model forward and sampling. Do not pass CUDA pointers or Python objects into Rust page policy to save a conversion without first redesigning the lifetime contract.
- Page 0 is a sentinel. A `(page_id, generation)` pair must not silently alias a reused page. Prefix matching and allocation must retain the appropriate request ownership and radix lock. Eviction must skip locked or otherwise live pages; an honest out-of-pages result is preferable to deleting a prefix that frees no usable page.
- A logical release decision is not proof that a CUDA read, write, D2H or H2D transfer has completed. Reuse device or pinned host storage only after its stream/event dependency is satisfied. If adding overlap, each in-flight packet arena needs a clear completion fence before reuse.
- For mixed or hybrid cache layouts, a prefix is usable only when every component required by the model and attention backend is present at the needed extent. Keep page size, layout, dtype, scale metadata and block-table interpretation consistent across scheduler, bridge and kernel.
- Preserve the packet ABI contract: layout and version come from `miniinfer-engine/src/arena.rs`, are advertised through `py.rs`, and are validated by `rust_binding.py`. Avoid per-step JSON or implicit independent offset definitions.

- Unified pool (`MINIINFER_UNIFIED_POOL=1`, off by default): Full KV and GDN state share one
  `uint8` buffer; `state_start` is the single capacity authority (KV tensors stay at fixed
  addresses, so the *boundary* changes, not the tensors). Capacity may be transferred between
  the two sides only by reclaiming **unreferenced tail** state slots (`StatePool.live_slots()`
  counts references only — every slot in a unified pool is "in use"), then re-cutting the state
  views and **invalidating the hybrid decode graph** (its inputs froze those addresses).
- **Budget headroom is not optional.** A pool that consumes the whole `available`
  (`gpu_util*total - used`) leaves nothing for prefill temporaries (conv-join `torch.cat` outputs,
  int8 GEMM outputs, activations); the process then rides the physical ceiling and the WSL2/Windows
  driver starts migrating pages, which slows exactly the kernels that first touch those fresh buffers
  (measured: `aten::cat` 281 → 9573 ms, effective copy bandwidth 56 → 1.7 GB/s, W8A8 621 → 5486 ms,
  while steady-state decode kernels are unchanged, and call sites/shapes/element counts are identical).
  The unified pool must therefore reserve the same `reserved_ratio=0.20` as `calc_max_total_tokens`
  (`MINIINFER_UNIFIED_RESERVED_RATIO`), and its byte budget must stay 16-byte aligned — an unaligned
  `total_bytes` makes `state_start` non-multiple-of-4 and fp32 state views fail with
  `storage_offset must be divisible by 4`, silently falling back to the independent pools.
- State snapshot slots are **derived from concurrency** (`LLMEngine.plan_state_slots`:
  `ratio(default 3) × max_num_seqs`, capped at 25% of available VRAM / `MINIINFER_HYBRID_STATE_MAX_MB`,
  overridable with `MINIINFER_HYBRID_STATE_SLOTS`) — matching SGLang's `max_mamba_cache_size` basis
  (1 working state + 2 kept snapshots per running request). Measured on the agent bench: hit rate
  0.602 → 0.628 and later-turn TTFT 346 → 300 ms against a fixed 8-slot pool, throughput not worse.
- **Both directions exist on both paths.** The Rust ledger drives them with its own frontier (`shrink_physical` + `StatePool.shrink_hook`); the ordinary engine's KV capacity is the paged allocator, so it uses `PagedTokenAllocator.shrink_capacity` — hand back the *highest* page ids, refusing unless the whole top range is unallocated (the free list is unsorted, freed ids are appended) — and `LLMEngine._unified_lend_slots_to_state`, which is chained *after* the radix's evict hook: dropping a cached state is cheaper than moving bytes, so nothing is moved while anything is droppable. `tests/unittests/test_qwen35_unified_lend.py` forces the fall-through with two concurrent sessions (both boundary nodes locked) and checks tokens against HF.

One-directional capacity yield (state → KV) is implemented for the page-major unified pool: the KV
  view span is **over-committed** (`available − one state slot`, pool flag `compact_kv=True` allows
  span > `state_start`) while the *capacity* stays bounded by the current boundary, and
  `LLMEngine._unified_reclaim_kv` (wired through `KVCacheManager.set_reclaim_hook`) turns free
  **boundary-side** state slots into KV capacity at runtime. Slot addresses are anchored to the right
  end, so dropping the highest-index free slots moves nothing else — no view re-cut, no CUDA-graph
  invalidation. The conversion is page-aligned on both the accounting and the allocator
  (`PagedTokenAllocator.grow_capacity` appends page ids only), and a slot that cannot buy a full page
  is left alone. The other direction (KV → state) still needs a virtual→physical table plus page
  relocation.
- Two conventions that silently bite when wiring the KV capacity path: (1) `PagedTokenAllocator`
  page ids are **1-based** (`clear()` seeds `arange(1, num_pages+1)`; page 0 is the padding sentinel),
  so any capacity growth must append from `num_pages+1` — re-issuing the current top page collides
  with the free list and trips `alloc_extend`'s uniqueness assert; (2) the engine attribute is
  `self.kv_cache_mgr` (not `kv_cache_manager`) — a typo there makes the yield bookkeeping log success
  while the allocator never grows. Admission must also count the yieldable bytes
  (`KVCacheManager.available_tokens()` adds `yield_query()`): without it the scheduler never submits a
  batch when physical pages are short, so the shortage hook never fires and the request starves.
- Upper layers hold *virtual* page ids only; translation lives in `MHAKVCacheStorage.translate_pages/translate_locs`
  (`page_map=None` = identity, zero cost) and must run before both the KV store and the attention
  block table. Negative locs (`-1` padding / null block) must survive translation untouched —
  `-1 // page_size` and `-1 % page_size` would turn padding into a valid location that attention
  then fails to mask.
- Unified pool is **on by default** (`MINIINFER_UNIFIED_POOL=0` to fall back). Geometry: Full KV grows
  left-to-right from byte 0, GDN state slots are anchored **right-to-left** (`slot 0` at the very right),
  and `state_start = total − num_slots·slot_bytes` is the moving boundary. Slot addresses depend only on
  `(total, slot_bytes, index)`, so releasing boundary-side slots moves nothing else (no view re-cut, no
  CUDA-graph invalidation). The KV tensor **span must stay ≤ `state_start`** (enforced at construction).
  History: with the old layer-major layout a span crossing the boundary buried the last layers' slices
  inside the state region, so writing a snapshot silently overwrote those KV rows and the next decode
  read NaN (first token correct, then token 0 forever; postmortem
  `docs/统一池_前缀复用NaN_定位与修复.md`). Page-major K/V removed that aliasing class by construction;
  runtime byte transfer between the two sides is still not wired (it needs the virtual→physical table +
  page relocation on top of page-major) — a KV shortage falls back to prefix eviction.
- Unified pool is **on by default** (`MINIINFER_UNIFIED_POOL=0` to fall back). Its KV tensor span must be
  sized from the KV budget (`kv_bytes`), never from the whole `available` budget: the span covers every
  layer's K/V slice, so a span reaching past `state_start` puts the last layers' slices inside the state
  region — writing a snapshot then silently overwrites those KV rows and the next decode reads NaN
  (symptom: first token correct, then token 0 forever). `UnifiedMemoryPool` now rejects an overlapping
  span at construction, and the state-yield path caps allocator growth by the tensor span. Postmortem:
  `docs/统一池_前缀复用NaN_定位与修复.md`.
- Measurement discipline on this box (WSL2 + laptop GPU, 8 GB, desktop holds ~0.5 GB): back-to-back
  A/B comparisons are systematically biased toward the *first* run, for two reasons — (a) the previous
  process's GPU memory is reclaimed with a multi-second lag (observed `Available for KV Cache`
  bouncing 4.52 → 0.44 → 2.40 → 0.05 GB in 11 s, and pools sized at 1824/3296 tokens), which hits the
  *second* engine in a process (the benchmark's `cache_off` half); (b) the pool size chosen at build
  time decides how close to the ceiling the whole run rides, so identical configs can differ 3–6×.
  Gate on `nvidia-smi` memory before starting a run, interleave repetitions, compare medians, and
  corroborate with device-side counters (`torch.profiler` CUDA activity), never with wall time alone.
- The same box can make the KV budget probe itself read 0 free bytes in a *fresh* process: after
  loading and int8-quantizing the 4B tower the caching allocator holds `allocated 5.21 / reserved
  7.67 GiB` with `inactive_split_bytes ≈ 2.46 GiB`, and `mem_get_info` keeps reporting `free 0.00`
  until the process exits — `gc.collect() + torch.cuda.empty_cache()` does not move it (measured).
  The allocator can still serve KV from that pool, so pin the budget explicitly:
  `LLMEngine(..., max_total_tokens=N)` / `benchmark/bench_gsm8k.py --max-total-tokens N`; the 4B
  int8 record uses 1632 tokens (the value the original probe happened to pick).
- 4B (hybrid) int8 accuracy is **session-dependent at the near-tie level**: the recorded GSM8K-100
  0.76 (`benchmark/results/gsm8k_4b_int8_100.json`, 16-题 0.75) was not reproduced by reruns of the
  same nominal config on this box — 0.71 on 100 questions, and three 16-question configs (KV pool
  1632/10112 × page/layer-major layout) that agreed with each other but gave 0.5625. Divergence
  appears at generated step 0–1 with both continuations coherent (" Janet has 16 - 3" vs
  " Janet eats 3+4"), and the record stores neither dtype nor env ⇒ keep the invocation (dtype + all
  `MINIINFER_*`) with the numbers, and treat a single-run GSM8K threshold on the hybrid path as
  ±5-point noise (dense paths reproduce exactly: 0.6B fp16 0.38, lazy W8A16 0.36). Separate finding:
  `MINIINFER_HYBRID_FLA=0` (torch delta-rule fallback) crashes with
  `TypeError: unsupported operand type(s) for +: 'Tensor' and 'NoneType'` in `_mlp_block`.

- KV layout is **page-major by default** (`MINIINFER_KV_LAYOUT=layer_major` to compare): one token's
  2L rows are contiguous (layers interleaved inside the token), so a page is a compact
  `page_size·2L·row_bytes` envelope that can be relocated as a unit. `store_kv_cache` derives the
  destination block stride from the tensor's `stride(0)` (rows must stay contiguous *within* a row;
  the CuTe fast path requires a packed destination, strided destinations take the vectorized/byte
  path, which measured faster at T=1/16/512), and flashinfer addresses K/V by stride (verified
  token-identical). Used KV bytes therefore grow compactly from the left.
## How to work in this tree

1. Identify the active execution path and its producer/consumer boundaries. Distinguish the Python engine, Rust-driven seam and future design before editing.
2. For changes to scheduling, KV, overlap, CUDA graphs or quantization, write down state ownership, transitions, completion points and the failure/rollback path. Check shared-prefix, page-boundary, memory-pressure and mixed prefill/decode cases.
3. For performance work, record the baseline workload, GPU, model, backend, shape, batch/concurrency, cache hit state and measurement method. Report TTFT, inter-token latency/TPOT, throughput and relevant p50/p99 or kernel counters according to the change. Do not infer end-to-end gains from one kernel timing.
4. Follow the smallest relevant validation path. Rust ledger/scheduler: `cd miniinfer-engine && cargo test`. Packet seam: `pytest -q tests/test_rust_binding_seam.py`; placement/drain/hybrid-handle seam: `pytest -q tests/test_rust_placement_seam.py`. GPU execution on a machine with the model fixture and CUDA: `pytest -q tests/test_rust_gpu_e2e.py --model <0.6B>` (dense eager), `... tests/test_rust_gpu_e2e_graph.py` (dense graph), `... tests/test_rust_gpu_e2e_placement.py` (moves/drain), `... tests/test_rust_gpu_e2e_hybrid.py` (Qwen3.5, HF oracle), `... tests/test_rust_gpu_e2e_hybrid_smallpool.py` (checkpoint pressure), `... tests/test_rust_gpu_e2e_hybrid_yield.py` (KV shortage borrows state bytes), `... tests/test_rust_gpu_e2e_hybrid_both_ways.py` (and gives them back). Existing Python/CUDA changes should use the matching tests under `tests/` and a comparable benchmark from `benchmark/`.
5. Inspect `git status` before editing and preserve unrelated local changes. This checkout can contain an active Rust migration; do not clean, reset or rewrite that work as part of another task.

When a task needs architecture research, use the project `system-design` skill. For KV offload or quantization, use `kv-cache`; for kernels, streams or graph performance, use `cuda-performance`. The project OMP agents are in `.omp/agents/`.


## 2026-10-08 production migration update

This section supersedes historical path descriptions above. `LLMEngine` now
uses `RustControlPlane` as its default and only production control plane.
`KVCacheManager(storage_only=True)` provides physical CUDA storage without a
Python page allocator or radix. Python Scheduler and OverlapExecutor are fully
commented references, explicitly reconstructed only by benchmark/python_reference.py.
Do not instantiate a second placement owner over a production runner.

The packet ABI remains v2. Each arena owns a pinned/device metadata envelope;
the driver packs it once and uploads it with one nonblocking H2D. Native CSR
host indptr/last-page lengths go directly to FlashInfer plan; padded graph
buckets retain the generic metadata path. Captured hybrid snapshots belong to
their launch's completion event. Cancellation drains preserve other outputs.

Capacity uses complete boundary pages minus the sentinel; tail slot reclaim
invalidates the old payload but retains views. Without a maintenance policy,
automatic reverse lending defers while any forward is in flight. Explicit
shrink retains the coarse global frontier/fence and maintenance-only packets.
The opt-in phase-2 maintenance stream uses Rust LeaseBook byte ranges shared
with TransferEngine and pinned host extents. Only cached pages without owner,
radix lock or in-flight reader/writer/copy can move; destinations are leased
until move_done ACK, and forward consumers wait that event. Background pending
permits decode but defers new admission; keep two free frames per running decode
for depth 0/1. Producer events are immutable, not reused arena result events.
Policies require pages/bytes/time admission limits, separate urgent counters,
low/high state-slot hysteresis and local hardware/geometry calibration. CUDA
copies cannot be preempted: count actual time overshoots and cool down. Never
substitute record_stream for a unified-buffer subregion lease.
Chunked prefill, multi-process serving and Rust host/flash checkpoint prefix
handles remain refused before weights load; low-level physical transfer leases
do not imply that L2/L3 serving is ported. Do not restore a silent Python fallback.
Source/test/benchmark map: docs/独立维护流_物理Lease与性能验收.md.

Measured scope, commands, support limits and source links:
docs/Rust默认生产路径_迁移与性能验收.md; results/rust_migration/summary.json.
Dense A/B +12.0%, hybrid +5.4% on the stated RTX 4060 workloads; these are not
universal claims. GSM8K-16 token streams are identical (5/16 on both paths).

## 2026-10-09 chunked execution update

This section supersedes the older ABI/chunk descriptions above. Production
uses ABI5 tagged request/future/sample receipts and a native-advertised pinned
SoA metadata protocol v1. Chunked dense and hybrid execution, NONE rows,
prefill-only, request-local RNG and controlled drained retract are implemented.
Hybrid mixed packets currently execute ordered decode/prefill waves; persistent
GPU ReqTable/delta, single-wave hybrid execution, layer-first restore and Rust
HiCache L2/L3 serving remain unfinished. Host/flash production options still
fail preflight; never add a silent Python fallback.

Planning reserves scheduled work; enqueue ACK advances enqueued; actual device
completion advances completed; validated tagged results advance accepted.
Ready prefix publication uses completed pages and known content keys. An
accepted output token alone does not prove its KV exists. Computation epoch
changes must not select a different logical request RNG stream.

Failed/unfinished execution closes through actual forward, maintenance and
transfer drain before native discard and resource release. Discard never
invents enqueue/completion/sample/publication. Preserve owners after a failed
synchronization and allow close retry. Native FreeStateSlot references remain
journaled until Python ACK; consume capture/node/move references exactly once.
Transfer tickets must survive partial enqueue, and unrecorded CUDA events are
never completion proof. Safe shutdown is distinct from a still-pending
reservation rollback transaction or recovery from a lost CUDA context.

Current source status, remaining P0–P7/C01–C40 scope and per-slice frozen
validation: docs/Rust_ChunkedPrefill_Overlap_HiCache_重构进度.md. Performance
claims require the exact corresponding source/command manifest and workload;
short-request no-regression evidence does not establish the full P7 gate.

Reservation/arena slice (2026-10-09) is frozen separately in
`results/chunked_refactor/reservation_verification.json`: exact 192-file baseline,
169 native, 295 Python/CUDA and 155 real-model cases. Never-submitted rollback
preserves N completion/acceptance and journals terminal redelivery; idle includes
pending retirements; cancellation can suppress a terminal delivery idempotently.
Arena capacity is fixed and host batch owners last through commit. Placement
execution exceptions fail-stop through real drain; do not assume ACK False can
recover a possibly published map. Invalid legacy workers/FA2/FA3/prefill graph
interfaces were deleted. Public 0.6B 16-concurrent graph+overlap cold workload:
5 process pairs x 20 rounds, Rust vs archived Python wall -6.48%, TPOT -7.06%,
p99 -11.85%, exact tokens and confidence intervals in the report. Rust/Rust short
200-pair test is no-regression only, not stable acceleration. Next edits must use
the frozen reservation manifest as baseline and retain remaining P0-P7 scope.

## Placement retirement-index freeze (2026-10-09)
`results/chunked_refactor/retirement_index_verification.json`: 193-file freeze,
170 native / 295 Python-CUDA / 53 affected real-model cases. Binding remains
identity and lease authority; retiring BTreeSet only indexes candidates. Archive
SHA256 39ab834e61676afaffe6f2dfcd1e27eb1c0cdd50c29f5ae4c9cf388542396a5a.
Ten-process 200-pair dense Rust/Rust gate passed all four 3% no-regression CIs;
no stable end-to-end acceleration. Next runtime edits use this freeze as parent.

## Automatic pressure / ragged continuation freeze (2026-10-09)
`results/chunked_refactor/pressure_verification.json`: 197-file freeze,
179 native / 342 Python-CUDA / 175 real-model cases. Archive SHA256
1445365752937bdae36aba48cc8297166ac310b791a9113f1962e7460a1202fa.
All 400 paired short Rust/Rust samples pooled (initial 200 TTFT inconclusive
retained) pass the four 3% no-regression CIs, without stable acceleration.
Public Rust/Python 100 rounds: wall -6.74%, TPOT -7.29%, observed p99 -10.33%,
exact tokens, stated 0.6B 16-concurrent cold graph+overlap workload only.
Capacity failures authorize drained retract; survivor hold prevents immediate
readmission. Ragged hybrid segments never insert zeros ahead of real history.
Next edits use this freeze as parent. Global unrelated-copy pressure wait and
all listed P2-P7 requirements remain unfinished; never call the full goal done.

## 2026-10-13 cleanup round: capability gate, dead-code purge, interface hardening

This section records the "按新语义重构" cleanup pass (P7-style: delete old interfaces and
redundant structures). It supersedes stale paths in older sections above.

**Production entry (Python)**
- `LLMEngine.__init__` now runs the capability preflight from `miniinfer/config/engine/capabilities.py`:
  `validate_engine_options` (unknown kwargs raise `TypeError`, no silent ignore), `resolve_execution`
  (refuses TP>1, multiprocess, host/flash checkpoint handles, KV offload, unknown model family,
  scaled RoPE / sliding window, KV geometry violations - before any weight load) and, after the
  graph/state-pool init, `validate_runtime` (records the *actual* seam; requested-vs-actual graph or
  unified-pool differences are logged as notices, never silently change execution). The
  `use_multiprocess` parameter is gone.
- `MINIINFER_GEMM_BACKEND=auto` (default) now always uses cuBLAS: the CuTe collective measured equal
  at M≈512 and 0-17% slower above it, so it is opt-in via `cuda` (tests updated; `int8`/`quant`
  dispatch unchanged).

**Frozen Python reference lives outside the package**
- `miniinfer/scheduler/scheduler.py`, `miniinfer/engine/overlap_executor.py`,
  `miniinfer/engine/future_map.py`, `miniinfer/scheduler/prefill_adder.py`,
  `miniinfer/utils/crash_logger.py` are now `docs/reference/python_*.py` (fully commented, SHA256 in
  the header, historical module names registered by `benchmark/python_reference.py` before the entry
  point loads). No production module contains a Python control plane.

**Deleted (zero live call sites, evidence in the census):** `miniinfer/utils/{crash_logger,model_utils,quantize}.py`,
`miniinfer/kernels/*`, `miniinfer/models/{qwen2,qwen3}.py`, `miniinfer/engine/{future_map,breakable_cuda_graph}.py`,
`miniinfer/scheduler/prefill_adder.py`, and 17 stale tests/benchmarks that drove the removed
Python scheduler/overlap path or the old top-level `layers`/`scheduler` packages. Two claims in the original
census text are wrong and must not be repeated: `miniinfer/utils/exception_utils.py` never existed in this
history, and `main.py` is **still tracked and present** (only its old scheduling path is dead). `pyproject.toml`
pins `testpaths = ["tests"]` so `results/` is never collected.

**Rust purge + hardening (`miniinfer-engine`)**
- Removed dead items: `PacketRef`/`packet_len`/`write_packet`, `RadixNode::child_count`,
  `UnifiedRadixIndex::lru_len`, `FutureSlots::capacity`, `evict_node_with_state`,
  `Engine/Scheduler/KvPool::region_reusable` (singular), `end_insert`/`InsertCursor::inserted`/
  `evict_candidate`, `StepResult.free_pages`/`preempted`, `Engine.page_size`/`mapping_epoch`/
  `reserve_drain`, `OutputKind::Score`; `Region::overlaps` is the single overlap predicate.
- `EventFsm` reclaims terminal records on drain and keeps a bounded 1024-id recognition ring, so late
  `finish`/`abort`/`accept_outputs`/`device_fence` answer exactly as a resident record did while
  per-step CPU no longer grows with the total admitted requests (regressions in fsm/scheduler tests).
- `PhysicalPlacement.completed` is windowed (4096 ids); `LeaseBook.execution` is documented
  process-lifetime by design.
- `rust_binding.py` requires `TierDir` at import and checks a fixed `EXPECTED_ABI_VERSION`; the
  `PyTierDir` Python mirror is deleted (`tier.create` raises when the extension lacks it). Integration
  tests share `miniinfer_engine::testkit` (feature `testkit` + self dev-dependency) instead of
  duplicating helpers.
- Timing fixes in `RustControlPlane`: the fail-stop hold and `_plan`'s failure recorders catch
  `BaseException` (CancelledError/KeyboardInterrupt can no longer leak an unowned in-flight batch with
  a claimed arena), and `shrink_physical`'s fenced retry queues its `DataPlaneStep` instead of
  dropping accepted tokens. Three-ledger layering (page id → frame placement → byte-range lease) and
  its "release is not completion" rule are now stated in the module headers - do not merge them into
  one structure without redesigning frame-reuse timing.

**Docs/evidence**
- Stale historical docs are archived under `docs/archive/` (index + rationale in `docs/archive/README.md`).
- Perf verdicts (continue/park/revert) with their results files: `docs/性能优化裁决_继续_停用与冻结.md`.
  240 `host_request_fused` is a **terminal negative** (10/32 endpoints failed non-inferiority) and is not
  merged; the HiCache/tier machinery stays as the P4 contract behind the preflight refusal.
- `.research/README.md` documents the evidence directories (candidates/baselines are frozen parents -
  per-version pass counts must not be summed).

**Validation (2026-10-13):** `cargo test --no-fail-fast` 20 targets green (186 native tests), `cargo build
--release --features python` warning-free; CPU pytest suite (one process, `tests/`) 927 passed / 112 skipped
/ 5 failed / 5 errors, where 1 failure is the documented-red `test_qwen35_parity` logits buffer and the
other 9 are the known same-process multi-engine memory contention (`test_qwen35_engine_e2e`,
`test_qwen35_unified_lend`, `test_unified_pool`, `test_tier_transfer` - each green in its own process:
6/6, 1/1, 17/17, 12/12). GPU gates each in its own process: dense e2e 67 passed, decode-graph 3/3,
hybrid e2e 12/12, placement 10/10, hybrid smallpool 1/1. Two engines in one process still exhaust the
8 GB box - run the model tests per file, not concatenated.

## 2026-10-13 agent-vs-llama.cpp round: corrected baselines, two fixes, one measured policy lever

- **Two harness defects fixed** (both made earlier comparisons wrong): `bench_agent_multiturn.py` now accounts
  multi-step prefill correctly (`hit + Σextend == prompt`, `first(prefix)`); `bench_llama_cpp_agent.py` now feeds
  the *same* prompt for turn>=1 (`history + segment + gen_prompt` — the old code dropped the segment and the
  generation prompt, so llama.cpp ran a different task and its 0.998 later-turn hit / 20 ms TTFT were artifacts).
  Corrected (dense 0.6B / hybrid 0.8B, 8 sessions x 3 turns, greedy 32/turn): MiniInfer+graph wall
  **1.72 s / 2.80 s** vs llama.cpp **3.64 s / 4.61 s**; hit T1/T2 **0.945 / 0.864** vs **0.949 / 0.866**.
  Full report + profiles: `results/llama_cpp_vs_miniinfer_agent_2026-10-13.md`.
- **Cold-start JIT fixed**: `_warmup_fla_kernels` failed at engine init (no active state pool, wrong decode
  shape, shapes that never matched production), so a cold Triton cache paid the JIT on the first request —
  measured first-step **15,935 ms -> 854 ms**; warm hybrid agent run 3.26 s -> **2.74 s** wall, 274 -> 280.6 tok/s,
  T0 TTFT 1036 -> 874 ms. The warmup now sizes its buffers from the pool spec when the active pool does not exist yet
  (do NOT move the pool allocation earlier: the KV budget probe reads `mem_get_info` and a tighter accounting makes
  low-utilization configs fail), runs the production ragged shapes, and calls `torch.cuda.empty_cache()` at the end -
  the warmup peak otherwise starves the next engine in the same process (A/B: warmup on = 1 failed + 5 errors in
  `test_qwen35_engine_e2e.py`, `MINIINFER_HYBRID_FLA_WARMUP=0` = 6 passed, with `empty_cache()` = 6 passed).
  hybrid e2e HF-oracle gate 12/12.
- **Measured policy lever (no kernel work)**: `max_extend_len` 8192 -> 2048 serializes admission so later
  sessions hit the shared system prompt: dense hit **0.667 -> 0.848**, wall **1.72 -> 1.27 s**, T0 TTFT
  **485 -> 170 ms**; token streams identical across budgets (`benchmark/check_budget_tokens.py`).

  **Correction (2026-10-15): the token-identity half of that claim does not reproduce.** Re-running the
  two budgets under the production entry point (bf16, page 16, max-context 8192, graph, the same
  workload and flags: `benchmark/check_config_tokens.py --data-dir benchmark/data/agent_multiturn
  --turns 3 --max-extend-len 8192|2048`) diverges **5 of 24 request streams** (first difference at
  tokens 13-28 of later turns), and on `agent_l2l3_32x6` 2 of 8. A 12-block ABBA gate
  (`results/host_ab_budget/`) also fails non-inferiority: TPOT p50 **1.543**, wall 1.036, throughput
  0.966 (that gate also carries `MINIINFER_TIER_KV=1` on its candidate arm, so its endpoints are
  tier+budget; the 12-block `t0_ttft 0.825` and `hit +1.0 pp` are the budget's own signature, since the
  tier alone measured hit-flat and wall 1.148). The lever is therefore **refused as a default**: it changes which tokens are computed in one
  step (batch composition), and near-tie samples flip. Its hit gain (+1.0 pp on the 32x6 set) is real
  but not shippable without a numerical-equivalence argument. Hybrid gains
  nothing: state snapshots exist only when the step's final `seq_len` is a page multiple
  (`benchmark/diag_snapshot_capture.py` captured only {1328, 1360} for prompts 1323..1359), so cross-request
  reuse at turn 0 stays 0 — top item in `docs/论文创新性评估与可加入的创新.md` (N6).
- **Novelty + addable innovations**: `docs/论文创新性评估与可加入的创新.md`. Strongest implemented claims:
  two state-object classes (KV page groups + recurrent-state snapshots) under one ownership model, and two-way
  KV<->state capacity lending (`benchmark/bench_state_lend.py`: 0/12 -> 12/12). Weakest: no "split policies lose"
  control experiment. Quantization is a capacity lever, not a speed lever: `MINIINFER_HYBRID_STATE_COMPRESS=int8`
  makes snapshots 18.84 -> 5.48 MiB with identical tokens but costs 2.5% wall when there is no capacity pressure.
- New tools: `benchmark/profile_agent_turns.py`, `benchmark/diag_snapshot_capture.py`,
  `benchmark/check_budget_tokens.py`.

## 2026-10-13 (cont.) N6 mechanism verified: chunk boundary at the shared prefix

- With the existing `chunked_prefill_size` pinned to the shared-prefix length (1264 = 79 pages) **and** a small
  step budget serializing admission, hybrid cross-session reuse engages: T0 hit **0 -> 0.711**, overall hit
  **0.632 -> 0.844**, wall **2.74 -> 2.10 s** (-25%), T0 TTFT **896 -> 387 ms**, aggregate **280.6 -> 364.9 tok/s**
  (8 sessions x 3 turns, graph). Neither half alone works (boundary only, budget 8192: hit 0.118).
- Numerical cost, measured: chunk-off vs single-chunk(8192) = 8/8 token-identical (the chunked code path is
  equivalent); chunk-off vs two-chunk(1264) = **3/8 sessions diverge** (positions 1/9/21, deterministic across
  reruns) - the fp accumulation order across the chunk boundary. Any production default needs a token gate.
  The candidate remedy is a shadow pass over `[0, P)` that materializes the checkpoint while the main forward
  stays a single call (N6b, **not implemented**): "numerically safe" there is an **unverified design
  assumption** - it must pass the same token-diff gate (`benchmark/check_config_tokens.py`) before anyone
  claims numerical equivalence.
- The general form is still open: let the Rust admission pick the boundary from the waiting set's deepest shared
  page prefix (it already matches every request against the tree) instead of a hand-tuned chunk size, then add
  N3's shared-prefix grouping. Tools: `benchmark/check_config_tokens.py` (token identity across engine configs),
  `bench_agent_multiturn.py --enable-chunked-prefill --chunked-prefill-size N`.

## 2026-10-14 host L2 (pinned host DRAM) landed for dense; hybrid joint still refused

- The Rust-authoritative host tier is now **in the tree and behind an opt-in** (`MINIINFER_TIER_KV=1` plus a
  mandatory `MINIINFER_TIER_KV_PAGES`): native host extent directory with first-fit/coalescing
  (`tier_extent.rs`), content+geometry identity (`cache_identity.rs`), exact-boundary backup/restore with
  private device targets (`scheduler_host_spill.rs`, `scheduler_host_load.rs`, `kv_load.rs`), the
  `PrefixPreparation::{Unresolved,LoadPending,Ready}` admission split in `fsm.rs`, host residency on radix
  nodes (`radix_host.rs`), the copy-budget ledger (`host_copy_budget.rs`) and the transform protocol that
  replaced in-place `relocate`/`set_quant` (`tier_transform.rs`). Python side: `kvcache/engine_host_storage.py`,
  `host_{copy,load,spill,transform}_executor.py`, `config/engine/host_tier.py`, and the production wiring in
  `LLMEngine._init_host_tier` / `tier_stats()`.
- Provenance: ported from the frozen candidates `maintenance_receipt_guard` (239) + `hybrid_host_boundary`
  (242) with the metadata-v3 / plan-staging / decode-seed / 240-fusion seams **excluded** on purpose
  (ABI5 forward packet + native SoA metadata v1 unchanged; `native.boundary_version()==5`).
- Verified: `cargo test --no-fail-fast` 29 targets / 337 pass; host-tier CPU suites 438 pass;
  `tests/test_rust_gpu_e2e_host_tier.py` 6/6 (cold -> backup -> demote -> host restore -> device-preferred,
  HF-greedy token identity, eager/graph x depth 0/1, over-budget refusal at startup); dense e2e/graph/placement
  regression 32 pass.
- **Measured a regression, so the preflight is closed again.** Real 8x3 agent group, 20 ABBA paired blocks
  (the run was SIGKILLed at block 20 with the GPU at 100% utilisation and no process of ours on it):
  output-token throughput ratio **0.871 CI[0.858,0.910]**, TPOT p50 **1.126 CI[1.100,1.150]**,
  TTFT p99 **1.278 CI[1.202,1.316]**, wall **1.148 CI[1.107,1.168]** - every one of the six endpoints fails
  the pre-declared 3% non-inferiority bound, while the token streams and completion counts are identical and
  the hit rate does not improve. The constructed 32x6 group never restores at all
  (`attempts 1151 / no_boundary 964 / capacity 134 / scheduled 0`: three first-come backups fill the 896 MiB
  pinned budget, and a stored boundary then has no free frames to restore into).
  `MINIINFER_TIER_KV=1` alone is **refused by preflight**; `MINIINFER_TIER_KV_EXPERIMENTAL=1` is required to
  enter the path for measurement. `MINIINFER_TIER_KV` defaults to 0. Open work is policy only
  (host-side eviction, reuse-value selection, frame slack for restores).
  Evidence and method: `results/host_ab_report.md`, `benchmark/run_host_ab.py`, `benchmark/analyze_host_ab.py`,
  datasets `benchmark/data/agent_multiturn` + `agent_l2l3_32x6`, environment record
  `results/host_tier_baseline_environment.json`.
- The analysis rule itself was corrected this round: latencies/wall are gated on the **upper** bound of the
  paired ratio CI (<1.03) and throughput on the **lower** bound (>0.97); the first version gated latency on
  the lower bound and would have accepted an interval straddling the threshold
  (`tests/test_host_ab_analysis.py::test_an_interval_straddling_the_threshold_is_not_non_inferior`).
- **Superseded (2026-10-15)**: the hybrid host tier is now implemented as a *native* checkpoint tier
  (`scheduler_host_state.rs`); `test_qwen35_host_tier.py` drove the removed Python `StateHostPool` path
  (`prefix_cache`/`spill_one_state`/`host.restores`) and was deleted in favour of
  `tests/test_rust_gpu_e2e_hybrid_host_state.py`. `qwen3_5` + `MINIINFER_TIER_KV` is still refused (host
  *KV pages* for a hybrid model would serve half a prefix).

## 2026-10-15 profile round: phase profiler, and the token gate rules out scheduling-shaped optimisations

- New production-path profiler `benchmark/profile_phases.py` (prefill / decode / chunked prefill /
  overlap depth, with GPU busy-idle, host phase split and a CPU-parent attribution of one-time compile
  costs). Measured on 0.6B dense: prefill 8x512 costs 329 ms at 76.7% utilisation when warm and
  **986 ms at 24.9% when cold** (709 ms of GPU idle = cuBLAS per-shape module loading + flashinfer
  kernel setup); decode 4x(64->96) with graphs runs 984 ms at 82.0%, and **84% of its GPU time is two
  tiny-M GEMMs** (so decode throughput is a rows-per-step question, not a kernel-choice one);
  chunked prefill with chunk 256 beats a single 8192 chunk by 7.8% wall at +5.5pp utilisation.
- **The token-identity gate eliminates the whole scheduling-shaped class on this model.** Measured:
  a request-based runtime warmup flips near-ties in *every* block (so it is not shipped), the
  admission budget (`max_extend_len` 8192->2048: hit +1.0pp, T0 TTFT 0.825, but TPOT p50 1.543) is
  refused, and chunk-size 4096 vs 256 diverges 2 of 8 requests at tokens 13/28. Only changes that
  keep *what* is computed (overlap ordering) keep tokens identical.
- Overlap depth 1 measured as a **TTFT-for-TPOT trade**: TPOT p50 0.966 CI[0.957,0.985] (12 blocks) and
  0.961 CI[0.951,0.967] (20 blocks) with identical tokens, wall/throughput non-inferior, but TTFT
  +5.5..7.9%. A "commit prefill batches first" variant did not remove the cost and changed the
  documented `advance()` contract (`test_rust_reservation.py`), so it was reverted; overlap stays opt-in.
- Host-tier restore now makes room for itself: `reserve_host_load_with_credit` evicts a bounded number
  of *cached* (unowned, unlocked) prefixes when the free list cannot hold the private targets
  (`HOST_LOAD_EVICTION_LIMIT`, counter `evicted_for_restore`, native test in
  `tests/host_load_budget.rs`). Measured on the 32x6 group: restores 0 -> 4, H2D 1.0 GB, but the group
  is still +1.7% wall, so the tier stays closed (`MINIINFER_TIER_KV_EXPERIMENTAL=1` to enter).
- Measurement-instrument fixes (both were producing wrong verdicts): the agent bench now accounts a
  retracted request's re-prefill per *incarnation* (`StepOutput.prefill_cold_ids`, `recomputed_tokens`),
  and `--max-total-tokens` pins the KV budget so both A/B arms cannot differ by retract behaviour.
- Design and evidence: `docs/prefill_decode_chunked_Profile与优化设计.md` (incl. the eliminated-lever
  table and the open P-C/P-D/P-E items), `results/host_ab_report.md`, `results/profile_phases.json`,
  `results/host_ab_{budget,cold,cold_eager,overlap,overlap2,overlap3,policy,tiny,placement}/`.

## 2026-10-15 (cont.) graph buckets: a measured -9.2% TPOT lever, opt-in because bucket sets are numeric policy

- The decode profile's lever (84% of decode GPU time in two tiny-M GEMMs, "#rows per step") has a half that
  does **not** touch admission: the replay bucket. Both decode graph runners captured powers of two plus
  `max_num_seqs` and padded upward, so a 12-row batch under `max_seqs=16` replayed the 16-row graph and
  paid ~33% padded work. `miniinfer/engine/graph_buckets.py` is now the single policy
  (`graph_bucket_sizes` / `padded_bucket`, used by `CudaGraphRunner` and `HybridDecodeGraph`):
  `MINIINFER_GRAPH_BUCKET_STEP` (default 0 = powers of two, unchanged) adds a finer step above 8 rows,
  bounded by `MAX_BUCKETS=20` and `MAX_BUCKET_ROWS=768` (~0.29 MiB of bf16 logits per padded row, so the
  set also gates its own static-buffer cost), and the fine set is adopted **only when it pads better than
  powers of two** (at max 256 it does not, and the default set is kept). Unit tests:
  `tests/unittests/test_graph_buckets.py`.
- Measured (16 ABBA blocks, `benchmark/run_host_ab.py --group dense_wide --extra-env-on
  MINIINFER_GRAPH_BUCKET_STEP=4`, 12 sessions x 3 turns, `--max-seqs 16`, both arms pinned to 32768 KV
  tokens; the candidate arm logs `Captured 6 graphs` vs `Captured 5`): TPOT p50 **0.908 CI[0.884,0.958]**,
  TPOT p99 0.901, wall **0.937 CI[0.934,0.985]**, output tok/s **1.067 CI[1.019,1.072]**, TTFT p50 0.989
  (CI upper 1.039 - prefill does not use graphs, the spread is step scheduling), hit rate unchanged.
  Evidence: `results/host_ab_buckets/`.
- **It is opt-in because a bucket set is a numerical policy, not a transparent optimisation.** A
  12-row batch decoded in the 12-row graph vs the 16-row graph differs in kernel choice/reduction order:
  5 of 36 streams diverge in the gate (same 5 in every block) and 1 of 12 in a single-turn,
  no-eviction, no-scheduling-variation check. More importantly this is a **pre-existing property**:
  comparing `--max-seqs 12` against `--max-seqs 16` under the *default* bucket set also diverges 1 of 12.
  So cross-config A/B comparisons must hold the bucket set fixed, and `benchmark/check_config_tokens.py`
  now records `graph_bucket_step` / `kv_slots` (and takes `--max-total-tokens`) so a retract-budget or
  bucket difference cannot hide inside a token comparison.
- Verified with the fine step enabled end-to-end: dense decode graph 3/3, hybrid decode graph 2/2
  (HF-oracle test), host-tier CPU battery green, analyzer gate tests green.

## 2026-10-15 (cont. 2) hybrid host checkpoints: Phase 4 landed without placement

- **The blocked half is implemented, in a cheaper shape than the design proposed.** The design's §5 joint
  transaction reserved *device targets* for a host KV page group *and* a state snapshot; the shipped tier
  keeps the **KV half device-resident** (hybrid *KV host pages* stay refused) and makes the **checkpoint**
  the host object: a device checkpoint beyond `keep` is D2H'd into a pinned host region and H2D'd back into
  a device slot when a later request hits the same exact boundary. No device target reservation, so **no
  physical placement and none of the per-step bind/lease cost that made the dense tier net-negative**
  (`results/host_ab_report.md` §4). A hybrid prefix is still served only at one exact `P`: the boundary
  walk (`UnifiedRadixIndex::state_boundary_candidates`) prefers a device handle, else accepts a *published
  GDN host binding at that node's depth whose stored one-page witness equals the query's tokens*; a stale
  generation falls through to a shorter boundary rather than manufacturing one.
- Native: `miniinfer-engine/src/scheduler_host_state.rs` (extent allocation with a slot-stride check,
  identity = page-hash chain + witnesses + GDN geometry, generations, `Writing→Serving` tagged ACK, reader
  pins held until the step that read them completed, LRU spill beyond `keep`, and refusal counters
  `no_candidate`/`refused_states`/`refused_locked`/`refused_readers`). Spill candidates use the same
  predicate as the device relief (`state_readers == 0`) — page locks include the *producer's* own cursor and
  a checkpoint is an immutable copy, so requiring them to be free would make a busy tree unspillable.
  `Scheduler::configure_host_state_store` creates a store with **no device lease domain** (the one real
  cost driver of the dense path is gone), and `configure_host_states` refuses a `bytes_per_slot` that does
  not equal the manifest's object size (the data plane addresses host checkpoints by slot).
- **Packet ABI 5 → 6**: two row fields, `r_state_tier` (0 = the model reads `r_state_slot`, 1 = the data
  plane must copy host slot `r_state_host_slot` first) and `r_state_host_slot` (slot 0 is valid; the old
  `>0` sentinel would have made it unparseable). `rust_binding.py::EXPECTED_ABI_VERSION = 6` and
  `HOST_PROTOCOL_VERSIONS` gains `state: 1`.
- Python: `RustControlPlane.enable_state_host(slots, model_path=..., keep=..., ...)` pins the region, checks
  the host protocol versions and configures the ledger; a restore is enqueued **on the forward stream**
  (order, not an ACK, is what makes the bytes visible — the ledger's reader pin is what keeps them alive),
  a spill goes through a dedicated `TransferEngine` and is ACKed when its event fires; the transient
  restore slot is released once the request stops restoring. `LLMEngine._init_hybrid_state_host` reads the
  knobs (`MINIINFER_HYBRID_HOST_STATE_SLOTS` required, `_KEEP` default 2, `_OPS`/`_TIME_US`/`_SLOT_US`) and
  refuses a pinned region above `MINIINFER_TIER_HOST_RATIO` of free host RAM. The preflight now admits
  hybrid + host checkpoints (`host_checkpoint_prefix=True`) and still refuses hybrid + `MINIINFER_TIER_KV`.
- Verified: native `cargo test` **30 targets / 343 pass** (`tests/host_state.rs`: spill→host stays
  reusable, a not-enqueued spill leaves the device checkpoint alone, a duplicate ACK is idempotent, and a
  deeper page match is clamped to the stored checkpoint); GPU in its own process
  `tests/test_rust_gpu_e2e_hybrid_host_state.py` (one device slot + `keep=0`, so turn 2 *must* restore from
  host: HF-greedy token identity, `~spills>=1`, `~restores>=1`, both directions moved bytes, no pending
  ACK); `tests/test_execution_capabilities.py` updated to the new contract.
- Measured cost (`benchmark/bench_state_host_copy.py`, this box): 49.5 MiB H2D 4.13 ms (12.55 GB/s), a
  0.8B snapshot (18.84 MiB) ≈ 1.57 ms, D2H 3.99 ms; the recompute it replaces at the repo's 1264-token
  restore boundary is 210 ms (6000 tok/s calibration) to 281 ms (measured torch forward) — **50–180×**.
  The copy is on the first step's critical path, and a second concurrent copy does not overlap (serialized).
- **Measured on the real workload: no hit gain, so it stays opt-in.** 12 ABBA blocks on the 8x3 tau-bench
  trace (`results/host_ab_state_host3/`; both arms `MINIINFER_HYBRID_STATE_SLOTS=2` + `STRIDE_PAGES=1`,
  candidate adds `MINIINFER_HYBRID_HOST_STATE_SLOTS=16`): `host_state_actually_worked` passes (2 spills /
  1 restore per run, D2H 39.5 MB, H2D 19.8 MB) but the hit rate is **identical (0.15242)** and TPOT p50 is
  1.015 CI[0.997,1.018]; one token stream diverges (reuse-vs-recompute bits). Profiling the *workload*
  says why: (a) with the default stride the device pool (2 slots) is never starved and the tier does not
  even engage; (b) on the constructed 32x6 set — shared 2133-token system prompt — **both arms hit 0.0**,
  because the hybrid capture policy only materialises step-end boundaries, so the shared page boundary has
  no checkpoint to hit (the N6 gap, not a capacity gap). The tier's value is therefore gated on N6, and
  the switch has no default.
- **Policy: a checkpoint is spilled only after it proved a reuse** (`RadixNode.state_hits`, the same hit
  input the dense `write_filter` uses) and only when no *live* request is restoring from it
  (`fsm.state_restore_holders()`; page locks are deliberately not consulted — a drained-but-unswept
  request still holds its publication cursor, which made a just-finished request look like a reader).
  Measured effect of the gate: spill publications 16 -> 1 and D2H 316 MB -> 39.5 MB for the same restored
  hit. Two real defects were found while validating it: an un-ACKed spill at shutdown kept the host
  directory non-idle (now `close_host_state_spills` gives each live op the outcome its own event
  justifies), and a fenced async D2H **deadlocks** on this path (the producer is the legacy default
  stream, `cuda_stream=0x0`; the copy stream's wait on its event never completes and `cudaSynchronize`
  hangs) — spills now copy on the forward stream, where ordering needs no fence (~1.6 ms per 18.8 MiB,
  and only when a proven checkpoint meets pool pressure).
- Still open: hybrid **KV host pages** (needs the joint device-target reservation), L3/flash, compressed
  checkpoints (refused by `state_component_layout`), and the N6 shadow-checkpoint / adaptive shared bound.

## 2026-10-15 (cont. 3) N6 for hybrid: the shared opening becomes a real hit

- **Root cause, measured, not assumed.** The hybrid model captures a state checkpoint only when a *step's*
  final `seq_len` lands on the snapshot grid (`miniinfer/models/fused_qwen3_5.py:1893-1896`), so a long
  shared opening (a system prompt that no step ends on) never gets one: on the constructed 32x6 set **both
  arms hit 0.0** and every session recomputes the whole prompt. Device capacity was not the limit — that was
  the wrong hypothesis; the *reuse structure* was.
- **Fix (N6), scheduling-level, no ABI change.** The ledger already computes the one combination that means
  "almost reusable": pages matched, no checkpoint at that boundary (hybrid clamps the match to zero there).
  `Scheduler::note_materialize_candidate` records a *sighting*; the data plane replays that boundary once as
  a **prefill-only request**, whose own prefill materialises the checkpoint, and the next request with the
  same opening hits it. The queue is deliberately **not** part of the host tier (`MaterializeQueue` on the
  `Scheduler`), so it works with a plain device state pool.
- Policy: a boundary is queued only after `MINIINFER_HYBRID_MATERIALIZE_SIGHTINGS` (default 3) sightings and
  only above `MINIINFER_HYBRID_MATERIALIZE_PAGES` (default 16; 0 disables). `state_hits`/sighting thresholds
  are the reuse-value signal — the dense `write_filter` idea, applied to checkpoints.
- The shadow is submitted **by the engine** (`LLMEngine._submit_materialize` via
  `plane.materialize_submit`), so it gets the same `_client_of`/`_rust_of`/`_req_by_id` bookkeeping as a user
  request; `max_tokens=0` makes it prefill-only. It runs only when **no prefill is in flight**
  (`Scheduler::prefill_in_flight`): a hybrid step is homogeneous, so sharing a step or its token budget with
  a live *prefill* would chunk it — and a chunked prefill changes that request's own tokens (measured: the
  triggering session's stream flipped in the first version). Decode may overlap (ordered waves). A full
  device pool first takes the existing `relieve_state_pressure()` (drop the LRU unlocked checkpoint), which
  is what frees the slot for the shadow's own capture.
- **Measured on the hybrid 32x6 set (`results/host_ab_n6b/`, 6 ABBA blocks, both arms `TIER_KV=0`,
  candidate adds `MATERIALIZE_PAGES=16` + `SIGHTINGS=3`): hit rate delta +11.3 pp, TTFT p50 0.894
  CI[0.866,0.898], TPOT p50 0.894 CI[0.842,0.907], wall 0.936 CI[0.933,0.947], output tok/s 1.068
  CI[1.056,1.071], T0 TTFT 1.001 CI[0.995,1.014], tokens identical — and one 2144-token shadow prefill
  per run (hit tokens 343k; a single-run probe went 73.6 s -> 41.4 s wall).**
  `TPOT p99` is the one failing endpoint: median 1.001, CI upper 1.107 — the shadow's prefill has to land in
  *some* step, and p99 absorbs it. The first version gated the shadow on a fully idle plane, which removed
  the tail but cost T0 TTFT (1.010, upper 1.108) and flipped one token stream; the shipped gate trades that
  back. Next lever for the tail: bound the shadow's own step size (its last chunk must still end exactly on
  the target boundary) or place it in a GPU-idle window.
- The real 8x3 tau-bench trace is **unchanged** by it (hit 0.6316 in both arms, 0 shadows, wall 2.56 vs
  2.54 s): only one boundary is ever seen twice, which is below the threshold — that is the threshold doing
  its job, and it is why the default can stay on.
- Verified: `tests/test_rust_gpu_e2e_hybrid_materialize.py` 3/3 (third session hits the shared boundary at
  exactly `len(shared)` with HF-greedy tokens; the threshold suppresses the shadow; a prefix seen once never
  triggers), native `cargo test` 30 targets / 344 pass, CPU battery 180 pass.

## 2026-10-15 (cont. 4) N6 reaches every performance endpoint (hybrid 32x6)

Three measured steps after the first N6 landing, each isolated by its own gate or probe:

1. **Shadow step cap** (`MINIINFER_HYBRID_MATERIALIZE_STEP`, default 512): the shadow's own prefill would
   otherwise be one full-length step and land on the decode p99. The engine chunks it, and the *last* chunk
   still ends exactly on the materialised boundary (the capture condition is unchanged). Probe: hit
   0.5505 -> 0.5905, wall 82.0 -> 60.0 s, output tok/s 74.9 -> 102.5, TTFT p50 6352 -> 4694 ms; the GPU test
   runs with `step_tokens=512` and still matches the HF oracle (3/3).
2. **Relief prefers never-hit checkpoints** (`RadixNode.state_hits`, the same signal the spill gate uses;
   LRU stays the tie-break and the fallback). Native test
   `relief_drops_a_never_hit_checkpoint_before_a_proven_one`. Measured honestly: **it did not move T0** —
   T0's cost is the shadow's own prefill, not the relief.
3. **The first shadow waits for the opening waves** (`MINIINFER_HYBRID_MATERIALIZE_AFTER`, default
   `4 x max_num_seqs`): a shadow fired during the opening wave is paid for by that wave's first tokens,
   while the checkpoint it creates serves everything afterwards either way. T0 TTFT median back to
   **1.000 CI[0.998,1.012]** for 3.5 pp of hit rate (0.5905 -> 0.5559).

**Final gate (`results/host_ab_n6f/`, 6 ABBA blocks, both arms `TIER_KV=0` + `HOST_STATE_SLOTS=0` +
`SNAPSHOT_KEEP=2`, candidate adds only the `MATERIALIZE_*` defaults): hit rate delta +0.5559, wall 0.571
CI[0.571,0.573], output tok/s 1.751 CI[1.745,1.752], TTFT p50 0.552 / p99 0.683, TPOT p50 0.255 / p99 0.810,
T0 TTFT 1.000 CI[0.998,1.012], `materialize_actually_worked` in 6/6 blocks — every performance endpoint
passes the pre-declared gate.** The one failing gate is `token_identity`: it compares the *reusing* path
against the *recomputing* one, and those differ in the last bits by construction (the reusing path itself
matches HF greedy, `tests/test_rust_gpu_e2e_hybrid_materialize.py` 3/3). Removing that difference means
removing state reuse.

## 2026-10-15 (cont. 5) the shared thing is a tool catalog, not a system prompt

- Real tau-bench sessions have **distinct system prompts**, so there is no cross-session prefix and N6 is
  correctly idle there. The realistic shared object is a long **tool catalog**. New byte-reproducible builder
  `benchmark/build_shared_tool_dataset.py` (no RNG, prints its sha256) writes the same content in two
  positions: `benchmark/data/agent_tool_head_32x4` (catalog *before* the first user turn ⇒ a real shared
  prefix; sha256 `62a1d5f8…`) and `agent_tool_tail_32x4` (after it ⇒ shared but not a prefix; `e66b6cfa…`).
- **Real bug fixed by that negative control**: the sighting counter keyed on the boundary *length*, so 32
  sessions' unrelated ~1100-token boundaries added up to one threshold — the tail workload ran **4 wasted
  shadows, +56% wall, zero hit change**. It now keys on the boundary's *content* (the page key at that
  depth); the tail case is then indistinguishable from N6-off (0 shadows), while the head case still fires
  once. The default sighting threshold also moved 3 -> 6: a session can sight a boundary at most
  `turns - 1` times, so six sightings cannot come from one session.
- Measured single runs (32x4, `max_seqs=6`): head off -> on = hit 0.2907 -> **0.6212**, wall 52.7 -> **35.9 s**,
  output tok/s 77.8 -> **114.1**, TTFT p50 6544 -> **3385 ms**; tail on == tail off (67.4 s, hit 0.0000).
- **Gate (`results/host_ab_tool/`, 6 ABBA blocks, only `MATERIALIZE_PAGES` differs): hit +0.3305, wall 0.686
  CI[0.682,0.690], output tok/s 1.457 CI[1.449,1.466], TTFT p50 0.525, TPOT p50 0.364, T0 TTFT 0.995
  CI[0.981,1.002] non-inferior, one shadow per block (2816 tokens).** p99 is the trade: TTFT p99 1.034 and
  TPOT p99 1.600 — in absolute terms the worst turn goes 2234 -> 3469 ms while the median drops 867 ms and
  the wall drops 31%: a one-off exclusive prefill has to land in *some* request's latency. Knobs to move it:
  `MINIINFER_HYBRID_MATERIALIZE_AFTER` (later window) and `_STEP` (finer chunks, last one still ending on the
  boundary); neither changes the size of the hit gain. `benchmark/run_host_ab.py` grew a `hybrid_tool` group
  for this dataset.