#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace miniinfer::tok {

// UTF-8 replacement character U+FFFD ("\xEF\xBF\xBD").
inline constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";

/**
 * @brief 一个 Unicode 字符可能占 1 到 4 个 UTF-8 字节。模型生成的 token 边界不一定刚好落在字符边界上
 * @param  data             接收一段字节
 * @return std::pair<std::string, std::string>
 * valid_output：当前已经能确认有效、可以输出的文本。
 * trailing_incomplete：末尾可能还没收齐的 UTF-8 字符字节，先留到下一个 token
 */
inline std::pair<std::string, std::string> split_utf8_boundary(std::string_view data) {
  std::string out;
  out.reserve(data.size());
  size_t i = 0;
  const size_t n = data.size();

  while (i < n) {
    const uint8_t b0 = static_cast<uint8_t>(data[i]);
    if (b0 < 0x80) {
      out.push_back(static_cast<char>(b0));
      ++i;
      continue;
    }

    size_t expected = 0;
    uint32_t min_cp = 0;
    if ((b0 & 0xE0) == 0xC0) {
      expected = 2;
      min_cp = 0x80;
    } else if ((b0 & 0xF0) == 0xE0) {
      expected = 3;
      min_cp = 0x800;
    } else if ((b0 & 0xF8) == 0xF0 && b0 <= 0xF4) {
      expected = 4;
      min_cp = 0x10000;
    } else {
      // Stray continuation byte or invalid lead byte (>= 0xF5).
      out.append(kReplacementChar);
      ++i;
      continue;
    }

    // Check available continuation bytes.
    size_t avail = std::min(expected, n - i);
    bool cont_ok = true;
    for (size_t k = 1; k < avail; ++k) {
      if ((static_cast<uint8_t>(data[i + k]) & 0xC0) != 0x80) {
        cont_ok = false;
        break;
      }
    }

    if (!cont_ok) {
      out.append(kReplacementChar);
      ++i;
      continue;
    }

    if (avail < expected) {
      // Incomplete valid UTF-8 prefix at the very end -> hold back!
      return {std::move(out), std::string(data.substr(i))};
    }

    // Full sequence present: validate codepoint range (reject overlong / UTF-16 surrogates / >0x10FFFF).
    uint32_t cp = 0;
    if (expected == 2) {
      cp = ((b0 & 0x1F) << 6) | (static_cast<uint8_t>(data[i + 1]) & 0x3F);
    } else if (expected == 3) {
      cp = ((b0 & 0x0F) << 12) | ((static_cast<uint8_t>(data[i + 1]) & 0x3F) << 6) |
           (static_cast<uint8_t>(data[i + 2]) & 0x3F);
    } else {
      cp = ((b0 & 0x07) << 18) | ((static_cast<uint8_t>(data[i + 1]) & 0x3F) << 12) |
           ((static_cast<uint8_t>(data[i + 2]) & 0x3F) << 6) | (static_cast<uint8_t>(data[i + 3]) & 0x3F);
    }

    if (cp < min_cp || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
      out.append(kReplacementChar);
      ++i;
      continue;
    }

    out.append(data.substr(i, expected));
    i += expected;
  }

  return {std::move(out), std::string{}};
}

// Flat vocabulary table mapping token_id -> raw UTF-8/byte piece.
// Built once from the HF tokenizer's vocab so per-token decode is O(1) in C++.
struct VocabTable {
  std::vector<std::string> pieces;
  std::vector<uint8_t> is_special;

  VocabTable() = default;
  VocabTable(std::vector<std::string> raw_pieces, std::vector<int32_t> special_ids)
      : pieces(std::move(raw_pieces)), is_special(pieces.size(), 0) {
    for (int32_t sid : special_ids) {
      if (sid >= 0 && static_cast<size_t>(sid) < is_special.size()) {
        is_special[static_cast<size_t>(sid)] = 1;
      }
    }
  }

  size_t size() const { return pieces.size(); }

  std::string_view piece(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= pieces.size()) {
      return {};
    }
    return pieces[static_cast<size_t>(token_id)];
  }

  bool special(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= is_special.size()) {
      return false;
    }
    return is_special[static_cast<size_t>(token_id)] != 0;
  }
};

/**
 * @brief 每个请求可以单独配置
 */
struct StreamConfig {
  std::vector<int32_t> stop_token_ids;
  std::vector<std::string> stop_strings;
  bool skip_special_tokens = true;
  bool include_stop_str = false;
};

struct StepResult {
  uint64_t req_id = 0;
  std::string delta;
  bool stopped = false;
  std::string matched_stop;  // 若通过 stop string 停止，记录命中的字符串
};

class StreamDetokenizer {
 public:
  explicit StreamDetokenizer(VocabTable vocab) : vocab_(std::move(vocab)) {}

  void add_request(uint64_t req_id, StreamConfig cfg = {}) {
    RequestState st;
    st.skip_special_tokens = cfg.skip_special_tokens;
    st.include_stop_str = cfg.include_stop_str;
    for (int32_t id : cfg.stop_token_ids) {
      st.stop_token_ids.insert(id);
    }
    for (auto& s : cfg.stop_strings) {
      if (!s.empty()) {
        st.max_stop_len = std::max(st.max_stop_len, s.size());
        st.stop_strings.push_back(std::move(s));
      }
    }
    states_[req_id] = std::move(st);
  }

  void remove_request(uint64_t req_id) { states_.erase(req_id); }

  bool has_request(uint64_t req_id) const { return states_.find(req_id) != states_.end(); }

  size_t active_requests() const { return states_.size(); }

  StepResult step(uint64_t req_id, int32_t token_id) {
    StepResult res;
    res.req_id = req_id;

    auto it = states_.find(req_id);
    if (it == states_.end()) {
      add_request(req_id);
      it = states_.find(req_id);
    }
    RequestState& st = it->second;
    if (st.stopped) {
      res.stopped = true;
      return res;
    }

    // 1. Check stop token ID first.
    if (st.stop_token_ids.count(token_id) != 0) {
      st.stopped = true;
      res.stopped = true;
      res.delta = flush_buffers_(st);
      return res;
    }

    // 2. Append raw token bytes unless skipped as special token.
    if (!(st.skip_special_tokens && vocab_.special(token_id))) {
      st.utf8_pending.append(vocab_.piece(token_id));
    }

    // 3. Split valid UTF-8 prefix vs incomplete trailing bytes.
    auto [valid_text, remainder] = split_utf8_boundary(st.utf8_pending);
    st.utf8_pending = std::move(remainder);

    if (valid_text.empty()) {
      return res;
    }

    // 4. Fast path: no stop strings configured -> emit immediately.
    if (st.stop_strings.empty()) {
      res.delta = std::move(valid_text);
      return res;
    }

    // 5. Stop-string matching with holdback tail so partial stop prefixes never leak.
    st.stop_pending.append(valid_text);

    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    for (const auto& s : st.stop_strings) {
      size_t pos = st.stop_pending.find(s);
      if (pos != std::string::npos && (pos < best_pos || (pos == best_pos && s.size() > best_len))) {
        best_pos = pos;
        best_len = s.size();
      }
    }

    if (best_pos != std::string::npos) {
      res.matched_stop = st.stop_pending.substr(best_pos, best_len);
      size_t emit_end = st.include_stop_str ? (best_pos + best_len) : best_pos;
      res.delta = st.stop_pending.substr(0, emit_end);
      st.stop_pending.clear();
      st.utf8_pending.clear();
      st.stopped = true;
      res.stopped = true;
      return res;
    }

    // Compute longest suffix of `stop_pending` that is a proper prefix of any stop string.
    size_t holdback = compute_holdback_(st.stop_pending, st.stop_strings, st.max_stop_len);
    if (st.stop_pending.size() > holdback) {
      size_t emit_len = st.stop_pending.size() - holdback;
      res.delta = st.stop_pending.substr(0, emit_len);
      st.stop_pending.erase(0, emit_len);
    }
    return res;
  }

  std::vector<StepResult> step_batch(const std::vector<uint64_t>& req_ids, const std::vector<int32_t>& token_ids) {
    const size_t n = std::min(req_ids.size(), token_ids.size());
    std::vector<StepResult> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      out.push_back(step(req_ids[i], token_ids[i]));
    }
    return out;
  }

  // Flush any held-back stop prefix or incomplete trailing UTF-8 bytes when a
  // request ends without hitting a stop string (e.g., max_tokens reached).
  StepResult finish(uint64_t req_id) {
    StepResult res;
    res.req_id = req_id;
    auto it = states_.find(req_id);
    if (it == states_.end()) {
      res.stopped = true;
      return res;
    }
    res.delta = flush_buffers_(it->second);
    res.stopped = true;
    states_.erase(it);
    return res;
  }

 private:
  struct RequestState {
    std::unordered_set<int32_t> stop_token_ids;
    std::vector<std::string> stop_strings;
    size_t max_stop_len = 0;
    bool skip_special_tokens = true;
    bool include_stop_str = false;
    bool stopped = false;
    std::string utf8_pending;
    std::string stop_pending;
  };

  static size_t compute_holdback_(std::string_view buf, const std::vector<std::string>& stops, size_t max_stop_len) {
    if (buf.empty() || max_stop_len <= 1) {
      return 0;
    }
    const size_t max_check = std::min(buf.size(), max_stop_len - 1);
    for (size_t len = max_check; len >= 1; --len) {
      std::string_view suffix = buf.substr(buf.size() - len);
      for (const auto& s : stops) {
        if (s.size() > len && std::string_view(s).substr(0, len) == suffix) {
          return len;
        }
      }
    }
    return 0;
  }

  static std::string flush_buffers_(RequestState& st) {
    std::string out = std::move(st.stop_pending);
    st.stop_pending.clear();
    if (!st.utf8_pending.empty()) {
      // Any remaining bytes are definitively truncated UTF-8 -> emit U+FFFD once.
      // 输出一个 U+FFFD，表示流在字符中间截断
      out.append(kReplacementChar);
      st.utf8_pending.clear();
    }
    return out;
  }

  VocabTable vocab_;
  std::unordered_map<uint64_t, RequestState> states_;
};

}  // namespace miniinfer::tok
