#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "json_lite.h"

namespace miniinfer::fe {

struct ChatMessage {
  std::string role;
  std::string content;
};

struct RenderOptions {
  // Supported: "chatml" (Qwen2/Qwen3/Qwen3.5 default), "llama3", "raw".
  std::string template_style = "chatml";
  bool add_generation_prompt = true;
  bool enable_thinking = true;
  // Optional raw JSON array of tool definitions (injected into system prompt for ChatML).
  std::string tools_json;
};

// Native C++20 chat template renderer (mirrors vllm-chat's template rendering layer
// and powers `/v1/chat/completions/render` without Python Jinja overhead).
class ChatTemplateRenderer {
 public:
  static std::string render(const std::vector<ChatMessage>& messages, const RenderOptions& opts = {}) {
    if (opts.template_style == "raw") {
      std::string out;
      for (size_t i = 0; i < messages.size(); ++i) {
        if (i > 0)
          out.push_back('\n');
        out.append(messages[i].content);
      }
      return out;
    }

    if (opts.template_style == "llama3") {
      std::string out = "<|begin_of_text|>";
      for (const auto& m : messages) {
        out.append("<|start_header_id|>");
        out.append(m.role);
        out.append("<|end_header_id|>\n\n");
        out.append(m.content);
        out.append("<|eot_id|>");
      }
      if (opts.add_generation_prompt) {
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n");
      }
      return out;
    }

    // Default: ChatML (Qwen2 / Qwen3 / Qwen3.5).
    std::string out;
    bool has_system = !messages.empty() && messages[0].role == "system";
    if (!opts.tools_json.empty()) {
      out.append("<|im_start|>system\n");
      if (has_system) {
        out.append(messages[0].content);
        out.append("\n\n");
      }
      out.append("# Tools\nYou may call functions using <tool_call>{\"name\": ..., \"arguments\": ...}</tool_call>:\n");
      out.append(opts.tools_json);
      out.append("<|im_end|>\n");
    }

    size_t start_idx = (!opts.tools_json.empty() && has_system) ? 1 : 0;
    for (size_t i = start_idx; i < messages.size(); ++i) {
      out.append("<|im_start|>");
      out.append(messages[i].role);
      out.push_back('\n');
      out.append(messages[i].content);
      out.append("<|im_end|>\n");
    }

    if (opts.add_generation_prompt) {
      out.append("<|im_start|>assistant\n");
      if (!opts.enable_thinking) {
        out.append("<think>\n\n</think>\n\n");
      }
    }
    return out;
  }
};

// Typed structured assistant events (mirrors vllm-chat's structured assistant event stream).
enum class AssistantEventKind {
  kContentDelta,
  kReasoningDelta,
  kToolCall,
};

struct AssistantEvent {
  AssistantEventKind kind = AssistantEventKind::kContentDelta;
  std::string text;
  // Populated when kind == kToolCall:
  int tool_index = 0;
  std::string tool_call_id;
  std::string tool_name;
  std::string tool_arguments_json;
};

struct ParserConfig {
  bool enable_reasoning = true;
  bool enable_tool_calls = true;
  std::string think_start = "<think>";
  std::string think_end = "</think>";
  std::string tool_start = "<tool_call>";
  std::string tool_end = "</tool_call>";
};

// Incremental streaming parser separating assistant text into:
//   - `ContentDelta`      -> OpenAI `delta.content`
//   - `ReasoningDelta`    -> OpenAI `delta.reasoning_content`
//   - `ToolCall`          -> OpenAI `delta.tool_calls`
// Holds back partial tag prefixes across arbitrary token splits so raw `<think>` or
// `<tool_call>` tags never leak to SSE clients.
class AssistantEventParser {
 public:
  explicit AssistantEventParser(ParserConfig cfg = {}) : cfg_(std::move(cfg)) {}

  std::vector<AssistantEvent> feed(std::string_view delta) {
    std::vector<AssistantEvent> events;
    if (delta.empty())
      return events;
    buf_.append(delta);

    while (!buf_.empty()) {
      if (state_ == State::kNormal) {
        if (!step_normal_(events))
          break;
      } else if (state_ == State::kReasoning) {
        if (!step_reasoning_(events))
          break;
      } else {
        if (!step_tool_call_(events))
          break;
      }
    }
    return events;
  }

  std::vector<AssistantEvent> finish() {
    std::vector<AssistantEvent> events;
    if (buf_.empty())
      return events;

    if (state_ == State::kReasoning) {
      events.push_back(AssistantEvent{AssistantEventKind::kReasoningDelta, std::move(buf_)});
    } else if (state_ == State::kToolCall) {
      // Unclosed tool call: emit raw text as content so nothing is silently lost.
      std::string raw = cfg_.tool_start + buf_;
      events.push_back(AssistantEvent{AssistantEventKind::kContentDelta, std::move(raw)});
    } else {
      events.push_back(AssistantEvent{AssistantEventKind::kContentDelta, std::move(buf_)});
    }
    buf_.clear();
    state_ = State::kNormal;
    return events;
  }

  bool saw_tool_calls() const { return tool_count_ > 0; }

 private:
  enum class State { kNormal, kReasoning, kToolCall };

  static size_t partial_tag_holdback_(std::string_view s, std::string_view tag) {
    if (tag.size() <= 1 || s.empty())
      return 0;
    size_t max_len = std::min(s.size(), tag.size() - 1);
    for (size_t len = max_len; len >= 1; --len) {
      if (s.substr(s.size() - len) == tag.substr(0, len)) {
        return len;
      }
    }
    return 0;
  }

  bool step_normal_(std::vector<AssistantEvent>& events) {
    size_t think_pos = cfg_.enable_reasoning ? buf_.find(cfg_.think_start) : std::string::npos;
    size_t tool_pos = cfg_.enable_tool_calls ? buf_.find(cfg_.tool_start) : std::string::npos;

    if (think_pos != std::string::npos && (tool_pos == std::string::npos || think_pos < tool_pos)) {
      if (think_pos > 0) {
        events.push_back(AssistantEvent{AssistantEventKind::kContentDelta, buf_.substr(0, think_pos)});
      }
      buf_.erase(0, think_pos + cfg_.think_start.size());
      state_ = State::kReasoning;
      return true;
    }

    if (tool_pos != std::string::npos) {
      if (tool_pos > 0) {
        events.push_back(AssistantEvent{AssistantEventKind::kContentDelta, buf_.substr(0, tool_pos)});
      }
      buf_.erase(0, tool_pos + cfg_.tool_start.size());
      state_ = State::kToolCall;
      return true;
    }

    size_t hold = 0;
    if (cfg_.enable_reasoning) {
      hold = std::max(hold, partial_tag_holdback_(buf_, cfg_.think_start));
    }
    if (cfg_.enable_tool_calls) {
      hold = std::max(hold, partial_tag_holdback_(buf_, cfg_.tool_start));
    }
    if (buf_.size() > hold) {
      size_t emit = buf_.size() - hold;
      events.push_back(AssistantEvent{AssistantEventKind::kContentDelta, buf_.substr(0, emit)});
      buf_.erase(0, emit);
    }
    return false;
  }

  bool step_reasoning_(std::vector<AssistantEvent>& events) {
    size_t end_pos = buf_.find(cfg_.think_end);
    if (end_pos != std::string::npos) {
      if (end_pos > 0) {
        events.push_back(AssistantEvent{AssistantEventKind::kReasoningDelta, buf_.substr(0, end_pos)});
      }
      buf_.erase(0, end_pos + cfg_.think_end.size());
      state_ = State::kNormal;
      return true;
    }

    size_t hold = partial_tag_holdback_(buf_, cfg_.think_end);
    if (buf_.size() > hold) {
      size_t emit = buf_.size() - hold;
      events.push_back(AssistantEvent{AssistantEventKind::kReasoningDelta, buf_.substr(0, emit)});
      buf_.erase(0, emit);
    }
    return false;
  }

  bool step_tool_call_(std::vector<AssistantEvent>& events) {
    size_t end_pos = buf_.find(cfg_.tool_end);
    if (end_pos == std::string::npos) {
      return false;  // Keep accumulating until `</tool_call>`.
    }
    std::string payload = buf_.substr(0, end_pos);
    buf_.erase(0, end_pos + cfg_.tool_end.size());
    state_ = State::kNormal;

    auto parsed = JsonParser::parse(payload);
    if (parsed && parsed->is_object()) {
      const auto* name_v = parsed->get("name");
      const auto* args_v = parsed->get("arguments");
      if (name_v && name_v->is_string()) {
        AssistantEvent ev;
        ev.kind = AssistantEventKind::kToolCall;
        ev.tool_index = tool_count_++;
        ev.tool_call_id = "call_" + std::to_string(ev.tool_index);
        ev.tool_name = name_v->as_string();
        if (args_v) {
          ev.tool_arguments_json = args_v->is_string() ? args_v->as_string() : json_stringify(*args_v);
        } else {
          ev.tool_arguments_json = "{}";
        }
        events.push_back(std::move(ev));
        return true;
      }
    }

    // Fallback: emit unparseable block as content.
    events.push_back(AssistantEvent{AssistantEventKind::kContentDelta, cfg_.tool_start + payload + cfg_.tool_end});
    return true;
  }

  ParserConfig cfg_;
  State state_ = State::kNormal;
  std::string buf_;
  int tool_count_ = 0;
};

}  // namespace miniinfer::fe
