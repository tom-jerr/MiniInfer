"""Qwen3.5 文本塔 vs HF transformers oracle 的逐 token 对拍。

oracle: ``Qwen3_5ForConditionalGeneration``（0.8B checkpoint 是多模态布局，
文本塔在 ``model.language_model``；本测试只用文本分支，mrope 退化为 1D）。
MiniInfer: ``miniinfer.models.fused_qwen3_5.Qwen35ForCausalLM``。

对拍内容:
1. prefill 之后 **每个位置** 的 logits 最大绝对差；
2. 贪心 32 token 逐 token 完全一致（prefill 走 chunked delta rule，
   decode 走 recurrent delta rule，两条路径都被覆盖）；
3. 报告 prefill / decode 单步耗时与显存占用。

用法: ``pytest -q -s tests/unittests/test_qwen35_parity.py``
"""

import os
import time

import pytest
import torch

from miniinfer.models.fused_qwen3_5 import Qwen35ForCausalLM

MODEL_PATH = os.environ.get("QWEN35_MODEL_PATH", "/home/lzy/models/qwen3.5-0.8B")

# 固定 prompt（74 token，> 64 以便覆盖 chunked delta rule 的多 chunk 分支）
PROMPT_TEXT = (
  "The history of the Roman Empire spans more than a thousand years. "
  "In a few sentences, explain the main causes of its decline, focusing on "
  "economic and military factors. Please be concise and structure your answer "
  "as a short list with three bullet points, and then summarize your reasoning "
  "in one final sentence for clarity. Thank you very much in advance for your "
  "detailed and thoughtful explanation."
)
PROMPT_IDS = [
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
  11,
  321,
  1179,
  59987,
  678,
  31626,
  303,
  799,
  1534,
  11316,
  364,
  30246,
  13,
  9442,
  488,
  1546,
  1691,
  303,
  11573,
  364,
  678,
  11346,
  321,
  41251,
  15673,
  13,
]
N_NEW_TOKENS = 32
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16

# bf16 全塔 24 层 + 248k 词表，允许 logits 有极小的数值差；token 必须完全一致。
LOGITS_MAX_DIFF_BUFFER = 0.5


def _require_model_path():
  if not os.path.isdir(MODEL_PATH):
    pytest.skip(f"model dir not found: {MODEL_PATH}")
  files = [f for f in os.listdir(MODEL_PATH) if f.endswith(".safetensors")]
  if not files:
    pytest.skip(f"no safetensors in {MODEL_PATH} (still downloading?)")


@pytest.fixture(scope="module")
def hf_model():
  _require_model_path()
  from transformers import Qwen3_5ForConditionalGeneration

  model = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL_PATH, dtype=DTYPE, attn_implementation="eager"
  )
  model = model.to(DEVICE).eval()
  return model


@pytest.fixture(scope="module")
def mi_model():
  _require_model_path()
  base_alloc = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
  model = Qwen35ForCausalLM.from_pretrained(MODEL_PATH, device=DEVICE, precision=DTYPE)
  model.extra_gpu_bytes = torch.cuda.memory_allocated() - base_alloc
  return model


def _logits_diff(a: torch.Tensor, b: torch.Tensor) -> float:
  return (a.float() - b.float()).abs().max().item()


def test_config_from_hf_dir():
  """配置入口能从 HF 0.8B 目录（嵌套 text_config）构造出正确的 MiniInfer 配置。"""
  from miniinfer.config.model.qwen3_5 import Qwen35Config

  config = Qwen35Config.from_pretrained(MODEL_PATH)
  assert config.hidden_size == 1024
  assert config.num_hidden_layers == 24
  assert config.head_dim == 256
  assert config.num_attention_heads == 8 and config.num_key_value_heads == 2
  assert config.rotary_dim == 64  # partial_rotary_factor=0.25
  assert config.layer_types.count("full_attention") == 6
  assert config.layer_types.count("linear_attention") == 18
  assert [i for i, t in enumerate(config.layer_types) if t == "full_attention"] == [
    3,
    7,
    11,
    15,
    19,
    23,
  ]
  assert config.linear_num_key_heads == 16 and config.linear_num_value_heads == 16
  assert config.tie_word_embeddings is True  # 0.8B checkpoint 无 lm_head.weight


def test_prefill_logits_match(hf_model, mi_model):
  """prefill 全位置 logits 对拍。"""
  input_ids = torch.tensor([PROMPT_IDS], device=DEVICE)

  with torch.no_grad():
    hf_logits = hf_model(input_ids=input_ids, use_cache=True).logits
    mi_logits = mi_model(input_ids=input_ids, cache=mi_model.make_cache()).logits

  assert hf_logits.shape == mi_logits.shape
  max_diff = _logits_diff(hf_logits, mi_logits)
  last_diff = _logits_diff(hf_logits[:, -1], mi_logits[:, -1])
  print(f"\n[prefill] logits max abs diff = {max_diff:.6f} (last position {last_diff:.6f})")
  # 实测（RTX 4060, bf16）为 0.0：全 74 个位置逐 bit 一致。
  assert max_diff < LOGITS_MAX_DIFF_BUFFER
  assert last_diff < LOGITS_MAX_DIFF_BUFFER

  hf_tokens = hf_logits[:, -1].argmax(-1)
  mi_tokens = mi_logits[:, -1].argmax(-1)
  assert torch.equal(hf_tokens, mi_tokens), f"prefill argmax 不一致: {hf_tokens} vs {mi_tokens}"


def test_greedy_32_tokens_match(hf_model, mi_model):
  """贪心 32 token 逐 token 对拍，并给出每一步的 logits 最大差。"""
  prompt = torch.tensor([PROMPT_IDS], device=DEVICE)
  hf_tokens, mi_tokens, step_diffs = [], [], []

  with torch.no_grad():
    hf_out = hf_model(input_ids=prompt, use_cache=True)
    past = hf_out.past_key_values
    cache = mi_model.make_cache()
    mi_out = mi_model(input_ids=prompt, cache=cache)

    for i in range(N_NEW_TOKENS):
      step_diffs.append(_logits_diff(hf_out.logits[:, -1], mi_out.logits[:, -1]))
      hf_token = hf_out.logits[:, -1].argmax(-1)
      mi_token = mi_out.logits[:, -1].argmax(-1)
      assert hf_token.item() == mi_token.item(), (
        f"step {i}: hf={hf_token.item()} mi={mi_token.item()}"
      )
      hf_tokens.append(hf_token.item())
      mi_tokens.append(mi_token.item())

      hf_out = hf_model(input_ids=hf_token.unsqueeze(0), past_key_values=past, use_cache=True)
      past = hf_out.past_key_values
      mi_out = mi_model(input_ids=mi_token.unsqueeze(0), cache=cache)

  print(f"\n[greedy] 生成 {N_NEW_TOKENS} token: {mi_tokens}")
  print(f"[greedy] 每步 logits max abs diff: {[round(d, 5) for d in step_diffs]}")
  print(f"[greedy] 最大 logits diff = {max(step_diffs):.6f}")
  assert hf_tokens == mi_tokens
  assert max(step_diffs) < LOGITS_MAX_DIFF_BUFFER


def test_step_timing(mi_model):
  """报告 prefill / decode 单步耗时与显存占用（不做性能断言）。"""
  prompt = torch.tensor([PROMPT_IDS], device=DEVICE)

  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats()

  with torch.no_grad():
    cache = mi_model.make_cache()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = mi_model(input_ids=prompt, cache=cache)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000

    token = out.logits[:, -1].argmax(-1)
    decode_times = []
    for _ in range(N_NEW_TOKENS):
      torch.cuda.synchronize()
      t0 = time.perf_counter()
      out = mi_model(input_ids=token.unsqueeze(0), cache=cache)
      torch.cuda.synchronize()
      decode_times.append((time.perf_counter() - t0) * 1000)
      token = out.logits[:, -1].argmax(-1)

  peak = torch.cuda.max_memory_allocated()
  print(
    f"\n[timing] prefill({len(PROMPT_IDS)} tok) = {prefill_ms:.2f} ms | "
    f"decode(1 tok) = {sum(decode_times) / len(decode_times):.2f} ms "
    f"(min {min(decode_times):.2f} / max {max(decode_times):.2f})"
  )
  print(f"[timing] MiniInfer 权重新增显存 = {mi_model.extra_gpu_bytes / 1e9:.3f} GB")
  print(
    f"[timing] 运行期 allocated = {torch.cuda.memory_allocated() / 1e9:.3f} GB, "
    f"peak = {peak / 1e9:.3f} GB (HF oracle 同时驻留)"
  )
  assert prefill_ms > 0 and sum(decode_times) > 0
