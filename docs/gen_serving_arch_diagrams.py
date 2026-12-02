#!/usr/bin/env python3
"""SGLang 对齐后的服务架构图集（Rust 前端 / Python 数据面 / hybrid radix / CUDA Graph）。

产出四张图，每张图的节点上都标了对应的函数与 file:line，配合
docs/SGLang对齐_hybrid_radix与图化_Rust默认前端.md §5 的对照表使用：

  serving_arch.svg          整体架构：两条平面 + 三条边界 + 所有权
  serving_sequence.svg      一条请求从 HTTP 到 SSE 的函数级时序
  hybrid_radix_flow.svg     hybrid radix：双组件命中 / 检查点回填 / 装载 / 驱逐
  graph_capture_flow.svg    CUDA Graph：捕获分段、按桶 padding、buffer 复位策略

用法：python3 docs/gen_serving_arch_diagrams.py [outdir]
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gen_boundary_diagrams import (  # noqa: E402
  HAIR,
  INK,
  INK3,
  PY,
  PY_BG,
  PY_TINT,
  RUST,
  RUST_BG,
  RUST_TINT,
  SEAM,
  SEAM_BG,
  SVG,
  WARN,
  card,
  plane,
  row_h,
)

W = 1560.0


def lane_headers(c: SVG, y: float, x_rust: float, x_py: float, w: float, rust_t: str, py_t: str) -> None:
  c.text(x_rust + w / 2, y, rust_t, size=13, fill=RUST, weight="600", anchor="middle")
  c.text(x_py + w / 2, y, py_t, size=13, fill=PY, weight="600", anchor="middle")
  c.line(x_rust, y + 10, x_py + w, y + 10, stroke=HAIR, sw=1.0, dash="4 4")


def step(
  c: SVG,
  y: float,
  x_rust: float,
  x_py: float,
  w: float,
  no: str,
  rust_lines: list[str] | None,
  py_lines: list[str] | None,
  arrow: str | None,
) -> float:
  """一行时序：左= Rust 侧，右= Python 侧，中间可带箭头标签。返回下一行 y。"""
  rows = max(len(rust_lines or []), len(py_lines or []), 1)
  h = row_h(rows, title=False)
  if rust_lines:
    card(c, x_rust, y, w, h, f"{no} · Rust", rust_lines, RUST, RUST_TINT)
  if py_lines:
    card(c, x_py, y, w, h, f"{no} · Python", py_lines, PY, PY_TINT)
  if arrow:
    mid = x_rust + w + (x_py - x_rust - w) / 2
    forward = arrow.startswith("→")
    body = arrow[1:].strip()
    if forward:
      c.route([(x_rust + w, y + h / 2), (x_py, y + h / 2)], stroke=SEAM, sw=1.4)
    else:
      c.route([(x_py, y + h / 2), (x_rust + w, y + h / 2)], stroke=SEAM, sw=1.4)
    c.label(mid, y + h / 2 - 6, body, size=10.5, fill=SEAM)
  return y + h + 16


# ------------------------------------------------------- 图 1：整体架构

def architecture() -> SVG:
  c = SVG("serving_arch", W, 940)
  c.text(40, 46, "MiniInfer 目标架构：Rust 前端与控制面 / Python 数据面", size=19, fill=INK, weight="600")
  c.text(40, 70, "节点内为函数与 file:line；三条边界 A/B/C 与 §2 的所有权不变量一一对应", size=12, fill=INK3)

  y0 = 96
  plane(c, 40, y0, 700, 780, "Rust 前端进程", "serving：HTTP / 分词 / 反分词 / 控制面", RUST, RUST_BG)

  card(c, 66, y0 + 52, 648, 122, "HTTP + SSE（新增）", [
    "axum + tokio；POST /generate, GET /stream（SSE 增量）",
    "新 crate：miniinfer-engine/src/server.rs（Cargo.toml 现仅 thiserror+pyo3）",
    "两形态：独立 binary 或 pyo3 嵌入事件循环（对照 SGLang rust_server_mode）",
  ], RUST, RUST_TINT)

  card(c, 66, y0 + 188, 316, 150, "Tokenizer（新增）", [
    "tokenizers 读 tokenizer.json",
    "chat template：minijinja",
    "对照：llm_engine.py:315,321 现在 Python/HF",
  ], RUST, RUST_TINT)
  card(c, 398, y0 + 188, 316, 150, "Detokenizer（新增）", [
    "offset 增量解码（对齐 detokenizer.py 口径）",
    "输出走字节回传（ABI v2 text blob）",
    "对照：llm_engine.py:329（Python）",
  ], RUST, RUST_TINT)

  card(c, 66, y0 + 352, 648, 190, "控制面：Engine（pyo3，已有）", [
    "Engine.submit(prompt: Vec<u32>) → u64            py.rs:128",
    "Engine.on_output(req, token: u32)                py.rs:133",
    "Engine.finish / abort / device_fence             py.rs:138,164,154",
    "Engine.step(arena, token_budget) → StepResult    py.rs:179",
    "  └ write_packet                                  arena.rs:230",
    "Scheduler::step（前缀匹配 → alloc → attach）     scheduler.rs:196,280,316",
    "EventFsm（submit/admit/on_step_done/finish）      fsm.rs:196,218,289,347",
  ], RUST, RUST_TINT)

  card(c, 66, y0 + 556, 648, 196, "账本与索引（已有）", [
    "KvPool.alloc / acquire_prefix / lock / publish    kv.rs:240,288,308,329",
    "  set_device_fence / note_device_fence            kv.rs:143,158",
    "UnifiedRadixIndex.match_prefix / insert / evict   radix.rs:328,389,455,541",
    "ValueState{pages, lock_ref}；NodeId 永不复用      radix.rs:107,24",
    "CacheAction::FreeDeviceKV → StepResult.free_pages  action.rs / py.rs:204",
  ], RUST, RUST_BG)

  plane(c, 800, y0, 720, 780, "Python 数据面", "CUDA 执行 / 图 / 物理张量 / 采样", PY, PY_BG)

  card(c, 826, y0 + 52, 668, 122, "RustControlPlane（driver）", [
    "over / submit / _plan / _launch / _commit         rust_control_plane.py:216,249,302,329,422",
    "future_input_map scatter/gather（overlap）        :356,399",
    "现实调用方只有 benchmark 与 tests ⇒ R0 要把它接成默认入口",
  ], PY, PY_TINT)

  card(c, 826, y0 + 188, 668, 128, "执行编排（目标：统一图后端）", [
    "CudaGraphBackend.capture_session/capture_one/replay   新 engine/graph_backend.py（G1）",
    "Full（decode 整段）| Breakable（prefill 分段）        cuda_graph_runner.py:125,262",
    "graph_buffer_registry.fill_from(raw→padded)            新（G2）",
  ], PY, PY_TINT)

  card(c, 826, y0 + 330, 326, 150, "ModelRunner", [
    "forward → model.forward_engine   model_runner.py:186",
    "hybrid 强制 eager 的现状          :104",
    "prefill BCG 门控（FA2 only）      :317",
  ], PY, PY_TINT)
  card(c, 1168, y0 + 330, 326, 150, "attention backend", [
    "flashinfer plan/forward",
    "  flashinfer_backend.py:322,343",
    "缺 init_extend_cuda_graph_metadata（G4）",
  ], PY, PY_TINT)

  card(c, 826, y0 + 494, 668, 128, "两级状态池（目标，G3）", [
    "ActiveStatePool：运行态全精度，[req_pool_idx, Hv, Dk, Dv]  新",
    "CheckpointStatePool：现有 StatePool（可 int8）             state_pool.py:59,194",
    "前向只吃 req_pool_indices 张量 ⇒ 无 Python 对象、地址稳定 ⇒ 可进图",
  ], PY, PY_TINT)

  card(c, 826, y0 + 636, 668, 116, "phys / sampler", [
    "KV 物理张量 + 状态池设备端：MHAKVCacheStorage  memory_pool.py:19",
    "Sampler / lm_head / 采样回传：on_output  rust_control_plane.py:440",
  ], PY, PY_BG)

  # 三条边界
  bx = 40
  by = y0 + 780 + 18
  for i, (tag, title, lines, color, bg) in enumerate([
    ("A", "边界 A：文本 / token 字节（目标 ABI v2）",
     "HTTP 文本 → Rust tokenizer → Engine.submit(tokens)；反向 decoded 字节回传",
     RUST, RUST_BG),
    ("B", "边界 B：packet（Rust 决策 → Python 执行）",
     "arena.rs LAYOUT；header 16×u64 + row 16×u32 + input/page/out_loc 三个 blob",
     SEAM, SEAM_BG),
    ("C", "边界 C：完成回执",
     "Engine.on_output(py.rs:133) / device_fence(py.rs:154)：逻辑释放 ≠ 设备完成",
     PY, PY_BG),
  ]):
    card(c, bx + i * (W - 80) / 3, by, (W - 80) / 3 - 16, 108, f"{tag} · {title}",
         [lines, "不变量：见文档 §2（所有权 / 完成栅栏 / 索引 buffer 复位 / 组件合意）"],
         color, bg)
  return c


# ------------------------------------------------------- 图 2：请求生命周期

def sequence() -> SVG:
  steps = [
    ("1", ["HTTP/SSE 收到请求（新增 server.rs）", "对照现状：无 HTTP（全仓 grep 为空）"],
     None, None),
    ("2", ["tokenizer.encode(prompt) → token ids（新增）",
           "现状：llm_engine.py:315,321 Python/HF"],
     None, "→ 文本进 Rust 前端"),
    ("3", ["Engine.submit(tokens, max_new) → req_id", "py.rs:128；R0 扩展为 str | tokens"],
     None, "→ ABI v2：新 text blob"),
    ("4", ["Scheduler::step 内部完成前缀匹配", "scheduler.rs:196 → :280 acquire_prefix → :316 alloc → :332 attach_prefix",
           "prefix cache 全在 Rust 内闭环（:522 publish_prefix）"],
     None, None),
    ("5", ["write_packet(arena, rows)", "arena.rs:230；out_cache_loc 由 page_table 派生 arena.rs:211"],
     ["RustControlPlane._plan → Packet(materialize)", "rust_control_plane.py:302,314；rust_binding.py:307"],
     "→ packet 字节（边界 B）"),
    ("6", None, ["_launch：runner.forward(forward_batch)", "rust_control_plane.py:329,388",
                 "graph 命中 → backend.replay（G1/G5）", "cuda_graph_runner.py:262 / piecewise:269"],
     "→ 输入散进 future_input_map :356"),
    ("7", None, ["graph replay：model.forward_engine", "hybrid：ActiveStatePool[req_pool_indices]（G3）",
                 "attention 阶段在 breakable 后端为 eager 段", "piecewise_cuda_graph.py:126,269"],
     None),
    ("8", None, ["runner.sample → 采样 token", "rust_control_plane.py:389；结果写 result slot + event :403"],
     None),
    ("9", ["Engine.on_output(req, token) / finish(abort)", "py.rs:133,138,164；powered by 完成回执"],
     ["_commit 读回 result slot", "rust_control_plane.py:422,440,448"],
     "← 采样 token（边界 C）"),
    ("10", ["device_fence(batch_id) 后页才可复用", "py.rs:154；KvPool.set_device_fence kv.rs:143"],
     None, "← 完成栅栏"),
    ("11", ["detokenizer.decode 增量 → SSE chunk（新增）", "现状：llm_engine.py:329 Python 增量解码"],
     None, None),
    ("12", ["Engine.finish → radix insert + 状态快照挂节点",
            "radix.rs:389 begin_insert；快照 _capture_state_snapshot  fused_qwen3_5.py:1497"],
     None, None),
  ]
  h = 120 + sum(row_h(max(len(a or []), len(b or []), 1), title=False) + 16 for _n, a, b, _c in steps)
  c = SVG("serving_sequence", W, h + 60)
  c.text(40, 46, "一条请求的函数级时序（左 Rust / 右 Python）", size=19, fill=INK, weight="600")
  c.text(40, 70, "每格标注 file:line；R0 之后默认入口就是这条链（当前默认走 Python LLMEngine）",
         size=12, fill=INK3)

  x_rust, x_py, w = 56, 812, 692
  y = 96
  lane_headers(c, y, x_rust, x_py, w, "Rust 前端 + 控制面", "Python 数据面")
  y += 30
  for no, rust_lines, py_lines, arrow in steps:
    y = step(c, y, x_rust, x_py, w, no, rust_lines, py_lines, arrow)
  return c


# ------------------------------------------------------- 图 3：hybrid radix

def hybrid_radix() -> SVG:
  c = SVG("hybrid_radix_flow", W, 1000)
  c.text(40, 46, "hybrid radix：双组件命中判定 → 检查点回填 → 装载 → 驱逐", size=19, fill=INK, weight="600")
  c.text(40, 70, "左：目标语义（SGLang UnifiedRadixCache 对照）；右：MiniInfer 现状与差距编号（文档 §1.2）",
         size=12, fill=INK3)

  lw = 700
  card(c, 40, 100, lw, 250, "① 匹配（目标）", [
    "key.page_aligned(page_size)                        radix_cache.py:160",
    "逐节点跑各组件 validator：",
    "  FULL : value 非 None（HiCache 下 or backuped）   sglang components/full.py:96",
    "  MAMBA: value 非 None（HiCache 下 or host_value） sglang components/mamba.py:144",
    "只在全组件合意处推进 best_match_device_value_len   unified_tree_core.py:878,912",
    "full_kv_hit_length 与 state_hit_length 独立累加      :912",
    "miniinfer 现状：min(page_hit, state_boundary) 一步到位，两个分量没有独立记账",
  ], RUST, RUST_TINT)

  card(c, 40, 368, lw, 210, "② 检查点回填（差距 1 / 2）", [
    "mamba_branching_seqlen：从哪个 token 起必须重算     sglang components/mamba.py:157",
    "调度器在 extend 内 force-track 新状态               sglang schedule_batch.py:3094",
    "对齐粒度 = lcm(page_size, linear_chunk=64)          runtime_context.py:1911",
    "  ⇒ 页边界落在 chunk 中间时状态不自洽（MiniInfer 现按 page 采样）",
    "落点：radix_cache.py:110-125 / kv_cache_manager.py:221-228 /",
    "      fused_qwen3_5.py:1497（_capture_state_snapshot）",
  ], SEAM, SEAM_BG)

  card(c, 40, 596, lw, 210, "③ 装载与驱逐（差距 3 / 4 / 6）", [
    "装载：登记 (src_slot, dst_slot) → forward 流内拷贝   sglang components/mamba.py:189",
    "  MiniInfer 现状：逐层同步 Python 拷贝  fused_qwen3_5.py:1479",
    "  ⇒ hybrid 进不了 CUDA Graph 的直接原因（G3 一并解决）",
    "驱逐：per-component LRU / 可驱逐叶子集 / 优先级级联  unified_tree_core.py:504",
    "  「只丢状态保留页」+ 槽位 evictable/protected 记账    unified_radix_cache.py:3642",
  ], PY, PY_TINT)

  rx = 780
  card(c, rx, 100, 740, 250, "组件视图（目标结构）", [
    "ComponentType: FULL=0, MAMBA=2（先做两种）      sglang component_type.py:6",
    "UnifiedTreeNode.component_data[ct] = {value, lock_ref, metadata}",
    "  node.component(ct) / tree-level evicted 只看 FULL   unified_tree_core.py:158,172",
    "lru_lists[ct] / evictable_device_leaves            :504-521",
    "MiniInfer 现在：radix_cache.py:42-61 单树加字段（snapshot_id/state_boundary）",
    "  ⇒ M1 结构改造：字段 → component_data[FULL|MAMBA]",
  ], RUST, RUST_TINT)

  card(c, rx, 368, 740, 210, "两级状态池（G3，与图化共用）", [
    "ActiveStatePool（运行态，全精度）  新",
    "  每层 recurrent [max_num_seqs, Hv, Dk, Dv]、conv [max_num_seqs, C, k]",
    "  前向索引来源 = forward_batch.req_pool_indices（张量）",
    "CheckpointStatePool（快照，可 int8）  state_pool.py:59,194-222",
    "  MiniInfer 现状：逐请求张量 + 池快照，装载逐层拷贝 ⇒ 地址不稳定",
    "对照 SGLang：MambaPool(active) + MambaCheckpointPool(checkpoint) 两池分离",
  ], PY, PY_TINT)

  card(c, rx, 596, 740, 210, "命中/回退不变量（验收）", [
    "1. 一个前缀可复用 ⟺ 边界上页与状态都存在且自洽",
    "2. 状态自洽 ⟹ 边界 ∈ page 网格 ∩ chunk 网格",
    "3. page_hit ≥ state_hit；差集 = 需要重算的 token 数（可观测）",
    "4. 快照所有权在节点；lock_ref 管页，槽位引用计数管状态（注释要与实现一致）",
    "5. 装载不得在 forward 之前逐层同步拷贝（否则图化无解）",
  ], SEAM, SEAM_BG)
  return c


# ------------------------------------------------------- 图 4：CUDA Graph

def graphs() -> SVG:
  c = SVG("graph_capture_flow", W, 960)
  c.text(40, 46, "CUDA Graph：三层后端、按桶 padding、buffer 复位策略", size=19, fill=INK, weight="600")
  c.text(40, 70, "目标 = SGLang runner_backend 语义；现状标注在右下角（dense 有、hybrid 无、prefill 仅 FA2）",
         size=12, fill=INK3)

  card(c, 40, 100, 700, 200, "后端抽象（G1）", [
    "BaseCudaGraphBackend：capture_session / capture_one / can_run /",
    "  replay_session / replay / cleanup     sglang runner_backend/base_cuda_graph_backend.py:18",
    "FullCudaGraphBackend：整段 model.forward 一张图，",
    "  attention metadata 也被捕获进图        full_cuda_graph_backend.py:70,99",
    "BreakableCudaGraphBackend：attention/mamba 边界 eager 断段",
    "  replay: graph0 → eager_fn → graph1 …   breakable_cuda_graph_backend.py:59,191",
    "MiniInfer 现状：breakable 原语已移植 breakable_cuda_graph.py:1-40,295；",
    "  两个 runner 各写一套（cuda_graph_runner.py / piecewise_cuda_graph.py）",
  ], RUST, RUST_TINT)

  card(c, 40, 318, 700, 200, "捕获：图键与桶（G1/G2）", [
    "ShapeKey(size, stream_idx, variant_label, attention_variant)  shape_key.py:16",
    "decode: size = request 数；prefill: size = token 数（chunked_prefix:N 变体）",
    "capture_bs 过滤：bs*alignment_width % attn_tp_size == 0      base:52-89",
    "replay 向上取桶：_pad_to_bucket（bisect_left）                base:135-153",
    "MiniInfer 现状：decode 按 batch size 建图 cuda_graph_runner.py:125；",
    "  prefill 桶默认 1024..max_extend piecewise_cuda_graph.py:65-76",
  ], RUST, RUST_TINT)

  card(c, 40, 536, 700, 230, "回放：静态 buffer 与复位策略（G2）", [
    "registry.fill_from(forward_batch, raw_bs → padded_bs, raw_tokens → padded_tokens)",
    "  sglang cuda_graph_buffer_registry.py:517（decode）/ :833（prefill）",
    "每 buffer 一个复位策略（INDEX_SEMANTIC_BUFFERS 断言必须有）：",
    "  seq_lens                 → FILL_SENTINEL",
    "  req_pool_indices         → ZERO（否则 padding 槽位读写别人的状态/页）",
    "  out_cache_loc            → ZERO",
    "  mamba_track_*（hybrid）  → ZERO    :621,924",
    "replay 前 attention metadata：init_forward_metadata_out_graph（图外）",
    "  decode_cuda_graph_runner.py:1181,1464；prefill:1159-1210",
  ], SEAM, SEAM_BG)

  card(c, 780, 100, 740, 300, "hybrid 进图的前置（G3）", [
    "现状阻塞：model_runner.py:104-109 对 manages_own_state 直接关图，",
    "  理由「固定输入布局不兼容（且 graph 路径不带 all_seqs）」— fused_qwen3_5.py:1322",
    "必须有：",
    "  ① 状态按 req_pool_idx 池化（无 Python 对象、地址稳定）",
    "  ② 装载登记化，拷贝在 forward 流内（不是逐层 Python copy）",
    "  ③ padding 槽位的状态引用要中性化（ZERO 复位后指向哨兵槽）",
    "  ④ 快照捕获在 replay 之后、图外执行（页边界判断是主机逻辑）",
    "对照：SGLang hybrid_linear_attn_backend.py:583,657,719 的",
    "  init_forward_metadata_out_graph + mamba_track buffer 注册",
  ], PY, PY_TINT)

  card(c, 780, 418, 740, 170, "prefill 的 eager 尾（BCG 语义）", [
    "捕获对象是 layer_model.forward（transformer 主体）",
    "  sglang prefill_cuda_graph_runner.py:752,1964",
    "logits / lm_head 在 replay 时 eager 执行（可省显存）",
    "MiniInfer 同构：piecewise_cuda_graph.py:126 之后的 tail 走 eager",
  ], RUST, RUST_TINT)

  card(c, 780, 606, 740, 160, "验收与回滚（G5）", [
    "验收：同一 batch「eager vs graph」逐 token 一致；",
    "  agent bench cache_on 目标 ≥ 179.1 out tok/s（llama.cpp 16-bit）",
    "回滚：cuda_graph_mode=off（合并 MINIINFER_PREFILL_CG 与 decode 开关）",
  ], PY, PY_TINT)
  return c


def main() -> int:
  outdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "img")
  os.makedirs(outdir, exist_ok=True)
  figures = [architecture(), sequence(), hybrid_radix(), graphs()]
  for figure in figures:
    path = figure.write(outdir)
    print(f"wrote {path}")
  if WARN:
    print("\nfit warnings:")
    for w in WARN[:40]:
      print("  -", w)
    return 1
  print("no fit warnings")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
