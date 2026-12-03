#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "chat.h"
#include "detokenizer.h"
#include "engine_client.h"
#include "http_server.h"
#include "json_lite.h"

namespace miniinfer::fe {

struct FrontendConfig {
  std::string model_name = "miniinfer";
  std::string template_style = "chatml";
  bool enable_reasoning_parser = true;
  bool enable_tool_parser = true;
  std::vector<int32_t> default_stop_token_ids;
};

// OpenAI SSE / JSON formatters with `reasoning_content` and `tool_calls` support.
namespace openai_fmt {

inline std::string chat_delta_chunk(uint64_t req_id, std::string_view model, const AssistantEvent& ev) {
  std::string out;
  out.reserve(220 + model.size() + ev.text.size());
  out.append("{\"id\":\"chatcmpl-");
  out.append(std::to_string(req_id));
  out.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
  out.append(std::to_string(miniinfer::srv::unix_timestamp_sec()));
  out.append(",\"model\":\"");
  out.append(miniinfer::srv::json_escape(model));
  out.append("\",\"choices\":[{\"index\":0,\"delta\":{");

  if (ev.kind == AssistantEventKind::kContentDelta) {
    out.append("\"content\":\"");
    out.append(miniinfer::srv::json_escape(ev.text));
    out.push_back('"');
  } else if (ev.kind == AssistantEventKind::kReasoningDelta) {
    out.append("\"reasoning_content\":\"");
    out.append(miniinfer::srv::json_escape(ev.text));
    out.push_back('"');
  } else if (ev.kind == AssistantEventKind::kToolCall) {
    out.append("\"tool_calls\":[{\"index\":");
    out.append(std::to_string(ev.tool_index));
    out.append(",\"id\":\"");
    out.append(miniinfer::srv::json_escape(ev.tool_call_id));
    out.append("\",\"type\":\"function\",\"function\":{\"name\":\"");
    out.append(miniinfer::srv::json_escape(ev.tool_name));
    out.append("\",\"arguments\":\"");
    out.append(miniinfer::srv::json_escape(ev.tool_arguments_json));
    out.append("\"}}]");
  }
  out.append("},\"finish_reason\":null}]}");
  return out;
}

inline std::string chat_final_response(uint64_t req_id, std::string_view model, std::string_view content,
                                       std::string_view reasoning, const std::vector<AssistantEvent>& tool_calls,
                                       std::string_view finish_reason) {
  std::string out;
  out.reserve(256 + model.size() + content.size() + reasoning.size());
  out.append("{\"id\":\"chatcmpl-");
  out.append(std::to_string(req_id));
  out.append("\",\"object\":\"chat.completion\",\"created\":");
  out.append(std::to_string(miniinfer::srv::unix_timestamp_sec()));
  out.append(",\"model\":\"");
  out.append(miniinfer::srv::json_escape(model));
  out.append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
  if (content.empty() && !tool_calls.empty()) {
    out.append("null");
  } else {
    out.push_back('"');
    out.append(miniinfer::srv::json_escape(content));
    out.push_back('"');
  }
  if (!reasoning.empty()) {
    out.append(",\"reasoning_content\":\"");
    out.append(miniinfer::srv::json_escape(reasoning));
    out.push_back('"');
  }
  if (!tool_calls.empty()) {
    out.append(",\"tool_calls\":[");
    for (size_t i = 0; i < tool_calls.size(); ++i) {
      if (i > 0)
        out.push_back(',');
      out.append("{\"id\":\"");
      out.append(miniinfer::srv::json_escape(tool_calls[i].tool_call_id));
      out.append("\",\"type\":\"function\",\"function\":{\"name\":\"");
      out.append(miniinfer::srv::json_escape(tool_calls[i].tool_name));
      out.append("\",\"arguments\":\"");
      out.append(miniinfer::srv::json_escape(tool_calls[i].tool_arguments_json));
      out.append("\"}}");
    }
    out.push_back(']');
  }
  out.append("},\"finish_reason\":\"");
  out.append(miniinfer::srv::json_escape(finish_reason));
  out.append("\"}]}");
  return out;
}

inline std::string completion_final_response(uint64_t req_id, std::string_view model, std::string_view text,
                                             std::string_view finish_reason) {
  std::string out;
  out.reserve(180 + model.size() + text.size());
  out.append("{\"id\":\"cmpl-");
  out.append(std::to_string(req_id));
  out.append("\",\"object\":\"text_completion\",\"created\":");
  out.append(std::to_string(miniinfer::srv::unix_timestamp_sec()));
  out.append(",\"model\":\"");
  out.append(miniinfer::srv::json_escape(model));
  out.append("\",\"choices\":[{\"index\":0,\"text\":\"");
  out.append(miniinfer::srv::json_escape(text));
  out.append("\",\"finish_reason\":\"");
  out.append(miniinfer::srv::json_escape(finish_reason));
  out.append("\"}]}");
  return out;
}

}  // namespace openai_fmt

// Full vLLM-style layered C++20 Frontend:
//   HttpServer (vllm-server)
//     -> ChatTemplateRenderer & AssistantEventParser (vllm-chat)
//     -> StreamDetokenizer (vllm-text)
//     -> EngineCoreClient (vllm-llm / vllm-engine-core-client)
// Runs completely off the Python GIL on its own coordinator thread.
class FrontendServer {
 public:
  FrontendServer(FrontendConfig cfg, miniinfer::tok::VocabTable vocab, std::shared_ptr<EngineCoreClient> engine_client)
      : cfg_(std::move(cfg)), http_(cfg_.model_name), detok_(std::move(vocab)), engine_(std::move(engine_client)) {}

  ~FrontendServer() { stop(); }

  FrontendServer(const FrontendServer&) = delete;
  FrontendServer& operator=(const FrontendServer&) = delete;

  uint16_t start(const std::string& host = "127.0.0.1", uint16_t port = 8000) {
    if (running_.load())
      return http_.port();
    uint16_t bound = http_.start(host, port);
    running_.store(true);
    pump_thread_ = std::thread([this]() { pump_loop_(); });
    return bound;
  }

  void stop() {
    if (!running_.exchange(false))
      return;
    http_.stop();
    if (pump_thread_.joinable()) {
      pump_thread_.join();
    }
    active_.clear();
  }

  uint16_t port() const { return http_.port(); }
  bool is_running() const { return running_.load(); }

 private:
  struct ActiveReq {
    uint64_t req_id = 0;
    bool is_chat = false;
    bool stream = false;
    AssistantEventParser parser;
    std::string content_acc;
    std::string reasoning_acc;
    std::vector<AssistantEvent> tool_calls_acc;
  };

  static std::vector<ChatMessage> parse_messages_(const JsonValue& root) {
    std::vector<ChatMessage> msgs;
    const auto* arr = root.get("messages");
    if (!arr || !arr->is_array())
      return msgs;
    for (const auto& item : arr->as_array()) {
      if (!item.is_object())
        continue;
      ChatMessage m;
      if (const auto* r = item.get("role"))
        m.role = r->as_string();
      if (const auto* c = item.get("content"))
        m.content = c->as_string();
      msgs.push_back(std::move(m));
    }
    return msgs;
  }

  void handle_incoming_(const miniinfer::srv::IncomingRequest& req) {
    auto parsed = JsonParser::parse(req.body.empty() ? "{}" : req.body);
    if (!parsed || !parsed->is_object()) {
      http_.finish_request(req.req_id, "{\"error\":\"invalid json\"}", 400);
      return;
    }

    // Engine-free render endpoint (`/v1/chat/completions/render`), matching vllm-rs.
    if (req.path == "/v1/chat/completions/render") {
      auto msgs = parse_messages_(*parsed);
      RenderOptions ropts;
      ropts.template_style = cfg_.template_style;
      if (const auto* kw = parsed->get("chat_template_kwargs"); kw && kw->is_object()) {
        if (const auto* et = kw->get("enable_thinking")) {
          ropts.enable_thinking = et->as_bool(true);
        }
      }
      if (const auto* tools = parsed->get("tools"); tools && tools->is_array()) {
        ropts.tools_json = json_stringify(*tools);
      }
      std::string rendered = ChatTemplateRenderer::render(msgs, ropts);
      std::string resp = "{\"rendered_prompt\":\"" + miniinfer::srv::json_escape(rendered) + "\"}";
      http_.finish_request(req.req_id, std::move(resp), 200);
      return;
    }

    const bool is_chat = (req.path == "/v1/chat/completions");
    GenerateRequest greq;
    greq.req_id = req.req_id;
    if (const auto* ns = parsed->get("namespace_id")) {
      greq.namespace_id = static_cast<uint64_t>(ns->as_int(0));
    }
    if (const auto* mt = parsed->get("max_tokens")) {
      greq.max_tokens = static_cast<int32_t>(mt->as_int(64));
    }
    if (const auto* temp = parsed->get("temperature")) {
      greq.temperature = static_cast<float>(temp->as_double(0.0));
    }
    if (const auto* ie = parsed->get("ignore_eos")) {
      greq.ignore_eos = ie->as_bool(false);
    }

    if (const auto* tids = parsed->get("prompt_token_ids"); tids && tids->is_array()) {
      for (const auto& v : tids->as_array()) {
        greq.prompt_token_ids.push_back(static_cast<int32_t>(v.as_int()));
      }
    } else if (is_chat) {
      auto msgs = parse_messages_(*parsed);
      RenderOptions ropts;
      ropts.template_style = cfg_.template_style;
      if (const auto* kw = parsed->get("chat_template_kwargs"); kw && kw->is_object()) {
        if (const auto* et = kw->get("enable_thinking")) {
          ropts.enable_thinking = et->as_bool(true);
        }
      }
      if (const auto* tools = parsed->get("tools"); tools && tools->is_array()) {
        ropts.tools_json = json_stringify(*tools);
      }
      greq.rendered_prompt = ChatTemplateRenderer::render(msgs, ropts);
    } else if (const auto* p = parsed->get("prompt")) {
      greq.rendered_prompt = p->as_string();
    }

    miniinfer::tok::StreamConfig scfg;
    if (!greq.ignore_eos) {
      scfg.stop_token_ids = cfg_.default_stop_token_ids;
    }
    if (const auto* stop = parsed->get("stop")) {
      if (stop->is_string() && !stop->as_string().empty()) {
        scfg.stop_strings.push_back(stop->as_string());
      } else if (stop->is_array()) {
        for (const auto& s : stop->as_array()) {
          if (s.is_string() && !s.as_string().empty()) {
            scfg.stop_strings.push_back(s.as_string());
          }
        }
      }
    }
    detok_.add_request(req.req_id, std::move(scfg));

    ParserConfig pcfg;
    pcfg.enable_reasoning = cfg_.enable_reasoning_parser && is_chat;
    pcfg.enable_tool_calls = cfg_.enable_tool_parser && is_chat;
    active_.emplace(req.req_id,
                    ActiveReq{req.req_id, is_chat, req.stream, AssistantEventParser(std::move(pcfg)), {}, {}, {}});
    engine_->submit(std::move(greq));
  }

  void emit_events_(ActiveReq& st, const std::vector<AssistantEvent>& events) {
    for (const auto& ev : events) {
      if (st.stream) {
        if (st.is_chat) {
          http_.push_chunk(st.req_id, openai_fmt::chat_delta_chunk(st.req_id, cfg_.model_name, ev));
        } else if (ev.kind == AssistantEventKind::kContentDelta && !ev.text.empty()) {
          http_.push_chunk(st.req_id, miniinfer::srv::format_completion_chunk(st.req_id, cfg_.model_name, ev.text));
        }
      } else {
        if (ev.kind == AssistantEventKind::kContentDelta) {
          st.content_acc.append(ev.text);
        } else if (ev.kind == AssistantEventKind::kReasoningDelta) {
          st.reasoning_acc.append(ev.text);
        } else if (ev.kind == AssistantEventKind::kToolCall) {
          st.tool_calls_acc.push_back(ev);
        }
      }
    }
  }

  void finalize_req_(uint64_t req_id, std::string finish_reason) {
    auto it = active_.find(req_id);
    if (it == active_.end())
      return;
    ActiveReq& st = it->second;

    auto tail_tok = detok_.finish(req_id);
    if (!tail_tok.delta.empty()) {
      emit_events_(st, st.parser.feed(tail_tok.delta));
    }
    emit_events_(st, st.parser.finish());

    if (finish_reason.empty())
      finish_reason = "stop";
    if (st.is_chat && finish_reason == "stop" && st.parser.saw_tool_calls()) {
      finish_reason = "tool_calls";
    }

    if (st.stream) {
      if (st.is_chat) {
        http_.push_chunk(req_id, miniinfer::srv::format_chat_chunk(req_id, cfg_.model_name, "", finish_reason));
      } else {
        http_.push_chunk(req_id, miniinfer::srv::format_completion_chunk(req_id, cfg_.model_name, "", finish_reason));
      }
      http_.finish_request(req_id);
    } else {
      std::string body =
          st.is_chat ? openai_fmt::chat_final_response(req_id, cfg_.model_name, st.content_acc, st.reasoning_acc,
                                                       st.tool_calls_acc, finish_reason)
                     : openai_fmt::completion_final_response(req_id, cfg_.model_name, st.content_acc, finish_reason);
      http_.finish_request(req_id, std::move(body), 200);
    }
    active_.erase(it);
  }

  void pump_loop_() {
    while (running_.load()) {
      // 1. Drain newly arrived HTTP requests.
      auto reqs = http_.poll_requests();
      for (const auto& r : reqs) {
        handle_incoming_(r);
      }

      // 2. Propagate HTTP client disconnects as EngineCore aborts.
      for (uint64_t cid : http_.poll_cancelled()) {
        if (active_.erase(cid) > 0) {
          detok_.remove_request(cid);
          engine_->abort(cid);
        }
      }

      // 3. Poll token outputs from EngineCoreClient (blocks up to 5ms if idle).
      auto outs = engine_->poll_outputs(5);
      for (const auto& out : outs) {
        auto it = active_.find(out.req_id);
        if (it == active_.end())
          continue;
        ActiveReq& st = it->second;

        bool stopped_by_text = false;
        if (out.token_id >= 0) {
          auto det = detok_.step(out.req_id, out.token_id);
          if (!det.delta.empty()) {
            emit_events_(st, st.parser.feed(det.delta));
          }
          if (det.stopped) {
            stopped_by_text = true;
            if (!out.finished) {
              engine_->abort(out.req_id);
            }
          }
        }
        if (out.finished || stopped_by_text) {
          finalize_req_(out.req_id, out.finish_reason.empty() ? "stop" : out.finish_reason);
        }
      }
    }
  }

  FrontendConfig cfg_;
  miniinfer::srv::HttpServer http_;
  miniinfer::tok::StreamDetokenizer detok_;
  std::shared_ptr<EngineCoreClient> engine_;
  std::unordered_map<uint64_t, ActiveReq> active_;
  std::atomic<bool> running_{false};
  std::thread pump_thread_;
};

}  // namespace miniinfer::fe
