"""Qwen3.5 文本塔在 ``LLMEngine`` 上的端到端贪心对拍（batch=1 / batch=2）。

- oracle: HF ``Qwen3_5ForConditionalGeneration`` 的贪心输出（与
  ``test_qwen35_parity.py`` 相同口径）。
- MiniInfer: ``LLMEngine`` + ``ModelRunner(qwen3_5 分支)`` +
  ``Qwen35ForCausalLMWithState``（模型自管 KV / recurrent 状态，不走 paged KV）。

断言: 引擎生成的 token 序列与 HF 贪心 **逐 token 一致**；同时打印引擎内部
prefill / decode 的单次 forward 耗时（CUDA event 计时，不做性能断言）。

用法: ``pytest -q -s tests/unittests/test_qwen35_engine_e2e.py``
"""

import gc
import os
import time

import pytest
import torch

MODEL_PATH = os.environ.get("QWEN35_MODEL_PATH", "/home/lzy/models/qwen3.5-0.8B")
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16

N_NEW_TOKENS = 16

# 固定 token id prompt（≤ 64 token），两条不同长度用于覆盖 ragged extend 批。
PROMPTS = [
  [
    760,
    3712,
    314,
    279,
    12386,
    19825,
    42824,
    777,
    1056,
    264,
    15706,
    1578,
    13,
    733,
    264,
    2342,
    22157,
    11,
    10033,
    279,
    1822,
    10814,
    314,
    1141,
    17177,
    11,
    20434,
    383,
    6739,
    321,
    6079,
    9085,
    13,
    5044,
    381,
    61446,
    321,
    5759,
    678,
    4087,
    430,
    264,
    2716,
    1103,
    440,
    2250,
    16916,
    3387,
  ],
  [
    760,
    3712,
    314,
    279,
    12386,
    19825,
    42824,
    13,
    5044,
    381,
    61446,
    321,
    264,
    2716,
    1103,
    440,
    2250,
    16916,
    3387,
    13,
    733,
    264,
    2342,
    22157,
    11,
    10033,
    279,
    1822,
    10814,
    13,
    5044,
    13,
  ],
]


def _require_model_path():
  if not os.path.isdir(MODEL_PATH):
    pytest.skip(f"model dir not found: {MODEL_PATH}")
  if not [f for f in os.listdir(MODEL_PATH) if f.endswith(".safetensors")]:
    pytest.skip(f"no safetensors in {MODEL_PATH} (still downloading?)")


def _hf_greedy_tokens(prompts, n_new_tokens):
  """HF oracle: 每个 prompt 独立贪心，返回 token 列表。"""
  from transformers import Qwen3_5ForConditionalGeneration

  model = (
    Qwen3_5ForConditionalGeneration.from_pretrained(
      MODEL_PATH, dtype=DTYPE, attn_implementation="eager", device_map="cuda"
    )
    .to(DEVICE)
    .eval()
  )
  results = []
  try:
    with torch.no_grad():
      for prompt_ids in prompts:
        out = model(input_ids=torch.tensor([prompt_ids], device=DEVICE), use_cache=True)
        past = out.past_key_values
        tokens = []
        for _ in range(n_new_tokens):
          token = out.logits[:, -1].argmax(-1)
          tokens.append(token.item())
          out = model(input_ids=token.unsqueeze(0), past_key_values=past, use_cache=True)
          past = out.past_key_values
        results.append(tokens)
  finally:
    del model
    gc.collect()
    torch.cuda.empty_cache()
  return results


@pytest.fixture(scope="module")
def hf_greedy():
  """HF 参考贪心（算完立刻释放 HF 权重，给引擎腾显存）。

  ``base``: 两条 prompt 各独立贪心；``continued``: 第 0 条 prompt 续写
  ``N_NEW_TOKENS`` 之后再继续贪心 —— 引擎第二轮复用前缀时的对拍基准。
  """
  _require_model_path()
  base = _hf_greedy_tokens(PROMPTS, N_NEW_TOKENS)
  continued = _hf_greedy_tokens([PROMPTS[0] + base[0]], N_NEW_TOKENS)
  return {"base": base, "continued": continued}


@pytest.fixture(scope="module")
def engine():
  _require_model_path()
  from miniinfer import LLMEngine

  engine = LLMEngine(
    MODEL_PATH,
    dtype=DTYPE,
    # full-attention 层走引擎 paged KV（flashinfer 是设计路径；flash_attn 的
    # paged 分支没有验证过）。
    attention_backend="flashinfer",
    # 8GB 笔记本 GPU（还有别的任务并行）→ KV pool 只给很小的预算；paged KV 实际未被使用。
    # 0.4 在桌面占用 1GB+ 时会算不出 KV（权重就 1.6GB），放宽到 0.5 更稳。
    gpu_memory_utilization=0.5,
    max_num_seqs=4,
    # 注意: max_context_len 必须 > page_size，否则 scheduler 的 warmup 路径会
    # prefill page_size 个 token 后再 decode 1 个（page_size + 1 > max_context_len）
    # 触发 RequestPool 越界（device-side assert）。
    max_context_len=512,
    # max_extend_len 决定单个 prefill 批的输入预算（page 对齐后按 token 扣减）；
    # 给足预算，两条 prompt 才会落在同一个 EXTEND 批里（覆盖 ragged 合批）。
    max_extend_len=2048,
    # page_size 要小而整齐：状态快照只挂在页边界上，复用长度 = min(页命中, 快照边界)。
    page_size=16,
    # 前缀缓存打开后，第二轮（同一会话续写）会命中「页 + 状态快照」；
    # 状态无法按页共享，见 docs/混合模型_KV与递归状态共存的缓存设计.md
    enable_prefix_cache=True,
    enable_chunked_prefill=False,
    enable_overlap=False,
    enforce_eager=True,
    use_chat_template=False,
  )
  try:
    yield engine
  finally:
    engine.stop()
    del engine
    gc.collect()
    torch.cuda.empty_cache()


def test_hybrid_decode_graph_matches_eager():
  """decode 整段 CUDA Graph 必须与 eager 逐 token 一致。

  守的是图化那一串坑：池行继承（新请求继承别人状态）、假回放（早退回落却没有可见理由）、
  静态 buffer 视图未 clone、图内 batch 的 seq_lens 未刷新。任何一条回归都会让两条 token 流分叉。
  """
  _require_model_path()
  import atexit

  from miniinfer import LLMEngine
  from miniinfer.utils.sampling_params import SamplingParams

  params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)

  def run(enforce_eager: bool):
    engine = LLMEngine(
      MODEL_PATH,
      dtype=DTYPE,
      attention_backend="flashinfer",
      gpu_memory_utilization=0.4,
      max_num_seqs=2,
      max_context_len=512,
      max_extend_len=2048,
      page_size=16,
      enable_prefix_cache=False,
      enable_chunked_prefill=False,
      enable_overlap=False,
      enforce_eager=enforce_eager,
      use_chat_template=False,
    )
    try:
      runner = getattr(engine.model_runner.model, "_decode_graph_runner", None)
      result = engine.generate([PROMPTS[0]], params, use_tqdm=False)[0]
      tokens = list(result["token_ids"])
      return tokens, runner
    finally:
      # LLMEngine.__init__ 注册了 atexit(self.stop)，不注销会把 KV 池留到进程退出
      atexit.unregister(engine.stop)
      engine.stop()
      gc.collect()
      torch.cuda.empty_cache()

  eager_tokens, _ = run(enforce_eager=True)
  graph_tokens, runner = run(enforce_eager=False)
  if runner is None or not runner.is_available():
    pytest.skip("decode CUDA graph 未捕获（显存不足或 MINIINFER_HYBRID_DECODE_CG=0）")
  assert runner.replays > 0, "图捕获了但一次都没回放（检查 skips 计数）"
  assert graph_tokens == eager_tokens, (
    f"图与 eager 的 token 不一致：graph={graph_tokens[:8]} eager={eager_tokens[:8]}"
  )


def test_engine_greedy_matches_hf(hf_greedy, engine):
  """LLMEngine 贪心输出与 HF 逐 token 一致（batch=2，含 ragged extend）。"""
  from miniinfer.utils.sampling_params import SamplingParams

  model = engine.model_runner.model
  assert type(model).__name__ == "Qwen35ForCausalLMWithState"

  model.reset_timing()
  model.record_timing = True
  sp = SamplingParams(temperature=0.0, max_tokens=N_NEW_TOKENS, ignore_eos=True)

  t0 = time.perf_counter()
  outputs = engine.generate(PROMPTS, [sp] * len(PROMPTS), use_tqdm=False)
  wall_ms = (time.perf_counter() - t0) * 1000
  model.record_timing = False

  engine_tokens = [o["token_ids"] for o in outputs]
  hf_base = hf_greedy["base"]

  for i, (got, expected) in enumerate(zip(engine_tokens, hf_base)):
    assert got == expected, f"request {i}: engine={got} hf={expected}"

  # 16 个新 token：prefill 出第 1 个，其余 15 个各一次 decode forward。
  assert len(model.prefill_times_ms) == 1, model.prefill_times_ms
  assert len(model.decode_times_ms) == N_NEW_TOKENS - 1, len(model.decode_times_ms)

  prefill_ms = model.prefill_times_ms[0]
  decode_ms = model.decode_times_ms
  print(
    f"\n[e2e] batch={len(PROMPTS)} prompt_lens={[len(p) for p in PROMPTS]} "
    f"new_tokens={N_NEW_TOKENS} engine wall = {wall_ms:.1f} ms"
  )
  print(f"[e2e] engine tokens[0] = {engine_tokens[0]}")
  print(f"[e2e] HF     tokens[0] = {hf_base[0]}")
  print(f"[e2e] engine tokens[1] = {engine_tokens[1]}")
  print(f"[e2e] HF     tokens[1] = {hf_base[1]}")
  print(
    f"[e2e] model prefill({sum(len(p) for p in PROMPTS)} tok, 1 call) = {prefill_ms:.2f} ms | "
    f"decode(2 seq x 1 tok) = {sum(decode_ms) / len(decode_ms):.2f} ms/call "
    f"(min {min(decode_ms):.2f} / max {max(decode_ms):.2f})"
  )
  assert prefill_ms > 0 and sum(decode_ms) > 0


def test_engine_second_round_recycles_pool_slot(hf_greedy, engine):
  """第二轮请求会复用已释放的池槽位；状态必须重建，输出仍与 HF 一致。"""
  from miniinfer.utils.sampling_params import SamplingParams

  sp = SamplingParams(temperature=0.0, max_tokens=N_NEW_TOKENS, ignore_eos=True)
  outputs = engine.generate([PROMPTS[0]], [sp], use_tqdm=False)
  assert outputs[0]["token_ids"] == hf_greedy["base"][0]


def test_wrapper_forward_batch_semantics(engine):
  """包装类对 ForwardBatch 的解读：extend 是扁平拼接、decode 是每序列 1 token。

  对同一组 (req_pool_idx, req_id) 状态，比较「合批一次算」与「逐序列分开算」的
  logits，验证扁平切分与按请求索引状态都没有串扰；再验证槽位被新 req_id 复用时
  状态被重建。
  """
  from types import SimpleNamespace

  from miniinfer.scheduler.scheduler_batch import ForwardBatch, ForwardMode

  wrapper = engine.model_runner.model
  assert type(wrapper).__name__ == "Qwen35ForCausalLMWithState"

  def make_extend(req_id, pool_idx, ids):
    flat = torch.tensor(ids, device=DEVICE)
    return ForwardBatch(
      forward_mode=ForwardMode.EXTEND,
      batch_size=1,
      input_ids=flat,
      positions=torch.arange(len(ids), device=DEVICE),
      req_pool_indices=torch.tensor([pool_idx], device=DEVICE),
      all_seqs=[SimpleNamespace(req_id=req_id)],
      extend_seq_lens_cpu=[len(ids)],
      extend_prefix_lens_cpu=[0],
    )

  def make_decode(req_id, pool_idx, token, position):
    return ForwardBatch(
      forward_mode=ForwardMode.DECODE,
      batch_size=1,
      input_ids=torch.tensor([token], device=DEVICE),
      positions=torch.tensor([position], device=DEVICE),
      req_pool_indices=torch.tensor([pool_idx], device=DEVICE),
      all_seqs=[SimpleNamespace(req_id=req_id)],
    )

  p0, p1 = PROMPTS[0], PROMPTS[1]
  with torch.no_grad():
    # ---- 合批路径: 一次 EXTEND（扁平拼接 2 序列）→ 一次 DECODE（2 序列）----
    merged = ForwardBatch(
      forward_mode=ForwardMode.EXTEND,
      batch_size=2,
      input_ids=torch.tensor(p0 + p1, device=DEVICE),
      positions=torch.cat(
        [torch.arange(len(p0), device=DEVICE), torch.arange(len(p1), device=DEVICE)]
      ),
      req_pool_indices=torch.tensor([10, 11], device=DEVICE),
      all_seqs=[SimpleNamespace(req_id=501), SimpleNamespace(req_id=502)],
      extend_seq_lens_cpu=[len(p0), len(p1)],
      extend_prefix_lens_cpu=[0, 0],
    )
    merged_extend_logits = wrapper.forward(merged.input_ids, merged.positions, merged).logits
    merged_tokens = merged_extend_logits.argmax(-1)
    merged_dec = ForwardBatch(
      forward_mode=ForwardMode.DECODE,
      batch_size=2,
      input_ids=merged_tokens,
      positions=torch.tensor([len(p0), len(p1)], device=DEVICE),
      req_pool_indices=torch.tensor([10, 11], device=DEVICE),
      all_seqs=[SimpleNamespace(req_id=501), SimpleNamespace(req_id=502)],
    )
    merged_decode_logits = wrapper.forward(
      merged_dec.input_ids, merged_dec.positions, merged_dec
    ).logits

    # ---- 逐序列路径（独立槽位/独立状态，从零状态重放同样的 prefill+decode）----
    solo_extend, solo_decode = [], []
    for i, (req_id, pool_idx, ids) in enumerate(((501, 20, p0), (502, 21, p1))):
      solo = make_extend(req_id, pool_idx, ids)
      ext_logits = wrapper.forward(solo.input_ids, solo.positions, solo).logits
      solo_extend.append(ext_logits)
      token = ext_logits.argmax(-1)
      dec = make_decode(req_id, pool_idx, token.item(), len(ids))
      solo_decode.append(wrapper.forward(dec.input_ids, dec.positions, dec).logits)
      assert token.item() == merged_tokens[i].item(), "extend 合批与逐序列 argmax 不一致"
    solo_extend = torch.cat(solo_extend, dim=0)
    solo_decode = torch.cat(solo_decode, dim=0)

    assert torch.equal(merged_extend_logits, solo_extend), "extend 合批与逐序列结果不一致"
    assert torch.equal(merged_decode_logits, solo_decode), "decode 合批与逐序列结果不一致"

    # ---- 槽位回收：同一 pool_idx 换 req_id → 状态重建（等价于重新 prefill）----
    fresh = make_extend(777, 10, p0)
    fresh_logits = wrapper.forward(fresh.input_ids, fresh.positions, fresh).logits
    assert torch.equal(fresh_logits, solo_extend[0:1]), "池槽位复用后状态未重建"
    assert wrapper._req_states[10][0] == 777


# ---------------------------------------------------------------------------
# 前缀复用（页命中 + 状态快照）：同一会话第二轮
# ---------------------------------------------------------------------------
PAGE_SIZE = 16


def _absorb(step, tokens, hits):
  for rid, prefix_len in step.prefill_prefix_lens.items():
    if rid in hits:
      hits[rid] = int(prefix_len)
  for out in step.outputs:
    if out.request_id in tokens:
      tokens[out.request_id] = list(out.output_token_ids)


def _generate_with_hits(engine, prompts, sp):
  """等价于 ``engine.generate``，但把每步的 ``prefill_prefix_lens`` 也带出来。"""
  request_ids = engine.add_requests(prompts, [sp] * len(prompts))
  tokens = {rid: [] for rid in request_ids}
  hits = {rid: 0 for rid in request_ids}
  while not engine.is_finished():
    _absorb(engine.step_overlap(), tokens, hits)
  return [list(tokens[rid]) for rid in request_ids], [hits[rid] for rid in request_ids]


def test_prefix_reuse_matches_hf(hf_greedy, engine):
  """第二轮复用第一轮的前缀（页 + 状态快照），输出与 HF 全量重算逐 token 一致。"""
  from miniinfer.utils.sampling_params import SamplingParams

  sp = SamplingParams(temperature=0.0, max_tokens=N_NEW_TOKENS, ignore_eos=True)

  first, _ = _generate_with_hits(engine, [PROMPTS[0]], sp)
  assert first[0] == hf_greedy["base"][0]

  prefix = PROMPTS[0] + first[0]
  assert len(prefix) % PAGE_SIZE == 0, "第一轮整条序列要落在页边界上，快照才挂得上"

  second, second_hits = _generate_with_hits(engine, [prefix], sp)
  assert second[0] == hf_greedy["continued"][0], "复用前缀后的输出必须与 HF 一致"

  # 可复用长度 = min(页命中, 状态边界)：radix 只匹配到 len-1，再按页向下对齐。
  reusable = (len(prefix) - 1) // PAGE_SIZE * PAGE_SIZE
  assert second_hits[0] == reusable, (
    f"第二轮应命中 {reusable} token，实际 {second_hits[0]}（0 表示状态快照没挂上）"
  )


def test_radix_holds_a_state_snapshot_after_the_first_turn(engine):
  """第一轮结束后应有缓存前缀与状态快照。"""
  assert engine.execution_backend == "cpp"
  tel = engine.control_plane.telemetry()
  assert tel.cached_blocks > 0
