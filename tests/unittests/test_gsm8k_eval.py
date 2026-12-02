"""The GSM8K harness's scoring path: answer extraction and prompt shape.

The benchmark's accuracy number is only as good as its extraction, so this
pins the lm-evaluation-harness semantics (last ``####`` match, comma-free
comparison) without needing a GPU or a model.
"""

from benchmark.bench_gsm8k import build_prompt, extract_answer, normalize_number, parse_gold


def test_the_last_answer_marker_wins():
  text = "3+4=7, so the answer is 7. #### 7\nQuestion: more\n#### 8"
  assert extract_answer(text) == "8"
  assert extract_answer(text, which="first") == "7"


def test_signed_and_separated_numbers_are_normalized():
  assert extract_answer("#### -3,500") == "-3500"
  assert normalize_number(" 1,200.0 ") == "1200"
  assert extract_answer("nothing here") is None


def test_gold_and_fewshot_prompt_shape():
  assert parse_gold("... she sells 16 - 4 - 3 = 9 eggs.\n#### 9") == "9"
  prompt = build_prompt(
    "What is 1+1?",
    [{"question": "What is 2+2?", "answer": "2+2=4. #### 4"}],
  )
  assert prompt == (
    "Question: What is 2+2?\nAnswer: 2+2=4. #### 4\n\n"
    "Question: What is 1+1?\nAnswer:"
  )
