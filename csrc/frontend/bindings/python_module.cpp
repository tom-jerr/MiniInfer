#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "frontend_server.h"

namespace py = pybind11;
using namespace miniinfer::fe;

PYBIND11_MODULE(miniinfer_frontend, m) {
  m.doc() = "MiniInfer C++20 layered OpenAI frontend (vllm-rs style: server + chat + text + engine IPC)";

  // Chat template rendering (vllm-chat)
  py::class_<ChatMessage>(m, "ChatMessage")
      .def(py::init<>())
      .def(py::init<std::string, std::string>(), py::arg("role"), py::arg("content"))
      .def_readwrite("role", &ChatMessage::role)
      .def_readwrite("content", &ChatMessage::content);

  py::class_<RenderOptions>(m, "RenderOptions")
      .def(py::init<>())
      .def_readwrite("template_style", &RenderOptions::template_style)
      .def_readwrite("add_generation_prompt", &RenderOptions::add_generation_prompt)
      .def_readwrite("enable_thinking", &RenderOptions::enable_thinking)
      .def_readwrite("tools_json", &RenderOptions::tools_json);

  m.def("render_chat_template", &ChatTemplateRenderer::render, py::arg("messages"),
        py::arg("options") = RenderOptions{});

  // Structured assistant event parser (reasoning + tool calls)
  py::enum_<AssistantEventKind>(m, "AssistantEventKind")
      .value("CONTENT_DELTA", AssistantEventKind::kContentDelta)
      .value("REASONING_DELTA", AssistantEventKind::kReasoningDelta)
      .value("TOOL_CALL", AssistantEventKind::kToolCall);

  py::class_<AssistantEvent>(m, "AssistantEvent")
      .def_readonly("kind", &AssistantEvent::kind)
      .def_readonly("text", &AssistantEvent::text)
      .def_readonly("tool_index", &AssistantEvent::tool_index)
      .def_readonly("tool_call_id", &AssistantEvent::tool_call_id)
      .def_readonly("tool_name", &AssistantEvent::tool_name)
      .def_readonly("tool_arguments_json", &AssistantEvent::tool_arguments_json);

  py::class_<ParserConfig>(m, "ParserConfig")
      .def(py::init<>())
      .def_readwrite("enable_reasoning", &ParserConfig::enable_reasoning)
      .def_readwrite("enable_tool_calls", &ParserConfig::enable_tool_calls)
      .def_readwrite("think_start", &ParserConfig::think_start)
      .def_readwrite("think_end", &ParserConfig::think_end)
      .def_readwrite("tool_start", &ParserConfig::tool_start)
      .def_readwrite("tool_end", &ParserConfig::tool_end);

  py::class_<AssistantEventParser>(m, "AssistantEventParser")
      .def(py::init<ParserConfig>(), py::arg("config") = ParserConfig{})
      .def("feed", &AssistantEventParser::feed, py::arg("delta"))
      .def("finish", &AssistantEventParser::finish)
      .def_property_readonly("saw_tool_calls", &AssistantEventParser::saw_tool_calls);

  // EngineCoreClient / Token-in Token-out transport (vllm-llm + vllm-engine-core-client)
  py::class_<GenerateRequest>(m, "GenerateRequest")
      .def(py::init<>())
      .def_readwrite("req_id", &GenerateRequest::req_id)
      .def_readwrite("prompt_token_ids", &GenerateRequest::prompt_token_ids)
      .def_readwrite("rendered_prompt", &GenerateRequest::rendered_prompt)
      .def_readwrite("namespace_id", &GenerateRequest::namespace_id)
      .def_readwrite("max_tokens", &GenerateRequest::max_tokens)
      .def_readwrite("temperature", &GenerateRequest::temperature)
      .def_readwrite("ignore_eos", &GenerateRequest::ignore_eos);

  py::class_<TokenOutput>(m, "TokenOutput")
      .def(py::init<>())
      .def(py::init([](uint64_t req_id, int32_t token_id, bool finished, std::string reason) {
             return TokenOutput{req_id, token_id, finished, std::move(reason)};
           }),
           py::arg("req_id"), py::arg("token_id"), py::arg("finished") = false, py::arg("finish_reason") = "")
      .def_readwrite("req_id", &TokenOutput::req_id)
      .def_readwrite("token_id", &TokenOutput::token_id)
      .def_readwrite("finished", &TokenOutput::finished)
      .def_readwrite("finish_reason", &TokenOutput::finish_reason);

  py::class_<EngineCoreClient, std::shared_ptr<EngineCoreClient>>(m, "EngineCoreClient");

  py::class_<InProcessEngineBridge, EngineCoreClient, std::shared_ptr<InProcessEngineBridge>>(m,
                                                                                              "InProcessEngineBridge")
      .def(py::init<>())
      .def("drain_requests", &InProcessEngineBridge::drain_requests, py::arg("wait_ms") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("drain_aborts", &InProcessEngineBridge::drain_aborts, py::call_guard<py::gil_scoped_release>())
      .def("push_output", &InProcessEngineBridge::push_output, py::arg("output"),
           py::call_guard<py::gil_scoped_release>())
      .def("push_outputs", &InProcessEngineBridge::push_outputs, py::arg("outputs"),
           py::call_guard<py::gil_scoped_release>())
      .def("close", &InProcessEngineBridge::close, py::call_guard<py::gil_scoped_release>());

  py::class_<UnixIpcEngineClient, EngineCoreClient, std::shared_ptr<UnixIpcEngineClient>>(m, "UnixIpcEngineClient")
      .def(py::init<>())
      .def("connect", &UnixIpcEngineClient::connect, py::arg("socket_path"), py::call_guard<py::gil_scoped_release>())
      .def("close", &UnixIpcEngineClient::close, py::call_guard<py::gil_scoped_release>());

  py::class_<UnixIpcEngineServer>(m, "UnixIpcEngineServer")
      .def(py::init<>())
      .def("start", &UnixIpcEngineServer::start, py::arg("socket_path"), py::call_guard<py::gil_scoped_release>())
      .def("stop", &UnixIpcEngineServer::stop, py::call_guard<py::gil_scoped_release>())
      .def("drain_requests", &UnixIpcEngineServer::drain_requests, py::arg("wait_ms") = 0,
           py::call_guard<py::gil_scoped_release>())
      .def("drain_aborts", &UnixIpcEngineServer::drain_aborts, py::call_guard<py::gil_scoped_release>())
      .def("push_output", &UnixIpcEngineServer::push_output, py::arg("output"),
           py::call_guard<py::gil_scoped_release>());

  // Top-level layered FrontendServer (vllm-server)
  py::class_<FrontendConfig>(m, "FrontendConfig")
      .def(py::init<>())
      .def_readwrite("model_name", &FrontendConfig::model_name)
      .def_readwrite("template_style", &FrontendConfig::template_style)
      .def_readwrite("enable_reasoning_parser", &FrontendConfig::enable_reasoning_parser)
      .def_readwrite("enable_tool_parser", &FrontendConfig::enable_tool_parser)
      .def_readwrite("default_stop_token_ids", &FrontendConfig::default_stop_token_ids);

  py::class_<FrontendServer>(m, "FrontendServer")
      .def(py::init([](FrontendConfig cfg, const std::vector<py::bytes>& raw_pieces, std::vector<int32_t> special_ids,
                       std::shared_ptr<EngineCoreClient> client) {
             std::vector<std::string> pieces;
             pieces.reserve(raw_pieces.size());
             for (const auto& b : raw_pieces) {
               pieces.emplace_back(static_cast<std::string>(b));
             }
             return std::make_unique<FrontendServer>(
                 std::move(cfg), miniinfer::tok::VocabTable(std::move(pieces), std::move(special_ids)),
                 std::move(client));
           }),
           py::arg("config"), py::arg("vocab_pieces"), py::arg("special_ids"), py::arg("engine_client"))
      .def("start", &FrontendServer::start, py::arg("host") = "127.0.0.1", py::arg("port") = 8000,
           py::call_guard<py::gil_scoped_release>())
      .def("stop", &FrontendServer::stop, py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("port", &FrontendServer::port)
      .def_property_readonly("is_running", &FrontendServer::is_running);
}
