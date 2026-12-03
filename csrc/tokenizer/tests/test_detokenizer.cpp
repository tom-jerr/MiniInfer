#include <string>
#include <vector>

#include "detokenizer.h"
#include "mitest.h"

using namespace miniinfer::tok;

namespace {

VocabTable make_test_vocab() {
  // Token IDs:
  // 0: "Hello", 1: " ", 2: "world", 3: "<|endoftext|>" (special)
  // 4: "\xE4", 5: "\xBD\xA0" ('你' = E4 BD A0)
  // 6: "\xF0\x9F", 7: "\x9A\x80" ('🚀' = F0 9F 9A 80)
  // 8: "Obs", 9: "ervation", 10: ": done", 11: "!"
  std::vector<std::string> pieces = {
      "Hello",    " ",        "world", "<|endoftext|>", "\xE4",   "\xBD\xA0",
      "\xF0\x9F", "\x9A\x80", "Obs",   "ervation",      ": done", "!",
  };
  return VocabTable(std::move(pieces), /*special_ids=*/{3});
}

}  // namespace

TEST(detokenizer_multibyte_utf8_and_emoji_split_across_tokens) {
  StreamDetokenizer detok(make_test_vocab());
  detok.add_request(1);

  auto r1 = detok.step(1, 4);
  CHECK(r1.delta.empty());
  CHECK(!r1.stopped);

  auto r2 = detok.step(1, 5);
  CHECK(r2.delta == "你");
  CHECK(!r2.stopped);

  auto r3 = detok.step(1, 6);
  CHECK(r3.delta.empty());
  auto r4 = detok.step(1, 7);
  CHECK(r4.delta == "🚀");

  // Truncated UTF-8 at finish() emits U+FFFD.
  auto r5 = detok.step(1, 4);
  CHECK(r5.delta.empty());
  auto rf = detok.finish(1);
  CHECK(rf.delta == "\xEF\xBF\xBD");
  CHECK(rf.stopped);
  CHECK(detok.active_requests() == 0u);
}

TEST(detokenizer_stop_string_holdback_and_match) {
  StreamDetokenizer detok(make_test_vocab());
  StreamConfig cfg;
  cfg.stop_strings = {"Observation:"};
  cfg.include_stop_str = false;
  detok.add_request(42, cfg);

  auto r1 = detok.step(42, 0);
  CHECK(r1.delta == "Hello");
  CHECK(!r1.stopped);

  // "Obs" and "ervation" held back while matching prefix of "Observation:".
  CHECK(detok.step(42, 8).delta.empty());
  CHECK(detok.step(42, 9).delta.empty());

  auto r4 = detok.step(42, 10);
  CHECK(r4.delta.empty());
  CHECK(r4.stopped);
  CHECK(r4.matched_stop == "Observation:");
}

TEST(detokenizer_partial_stop_prefix_flushes_on_mismatch_and_finish) {
  StreamDetokenizer detok(make_test_vocab());
  StreamConfig cfg;
  cfg.stop_strings = {"Observation:"};
  detok.add_request(7, cfg);

  CHECK(detok.step(7, 8).delta.empty());
  auto r = detok.step(7, 11);
  CHECK(r.delta == "Obs!");
  CHECK(!r.stopped);

  CHECK(detok.step(7, 8).delta.empty());
  auto rf = detok.finish(7);
  CHECK(rf.delta == "Obs");
  CHECK(rf.stopped);
}

TEST(detokenizer_special_skip_and_stop_token_id_and_batch) {
  StreamDetokenizer detok(make_test_vocab());
  StreamConfig cfg;
  cfg.stop_token_ids = {3};
  cfg.skip_special_tokens = true;
  detok.add_request(1, cfg);
  detok.add_request(2, StreamConfig{.skip_special_tokens = true});

  auto batch = detok.step_batch({1, 2}, {0, 3});
  CHECK(batch.size() == 2u);
  CHECK(batch[0].delta == "Hello");
  CHECK(!batch[0].stopped);
  CHECK(batch[1].delta.empty());
  CHECK(!batch[1].stopped);

  auto stop_res = detok.step(1, 3);
  CHECK(stop_res.stopped);
}
