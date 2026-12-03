#include <arpa/inet.h>
#include <chrono>
#include <memory>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "frontend_server.h"
#include "mitest.h"

using namespace miniinfer::fe;

namespace {

std::string http_roundtrip(uint16_t port, const std::string& raw_req) {
  std::string req = raw_req;
  if (req.find("Connection:") == std::string::npos && req.find("connection:") == std::string::npos) {
    size_t hdr_end = req.find("\r\n\r\n");
    if (hdr_end != std::string::npos) {
      req.insert(hdr_end, "\r\nConnection: close");
    }
  }
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  CHECK(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  CHECK(::send(fd, req.data(), req.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(req.size()));
  std::string resp;
  char buf[4096];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0)
      break;
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return resp;
}

}  // namespace

TEST(json_lite_roundtrip_escapes_and_rejects_malformed) {
  auto v = JsonParser::parse(R"({"msg":"hi\n\"world\" \u4f60\u597d","n":42,"f":0.5,"ok":true,"arr":[1,null]})");
  CHECK(v.has_value());
  CHECK(v->get("msg")->as_string() == "hi\n\"world\" 你好");
  CHECK(v->get("n")->as_int() == 42);
  CHECK(v->get("f")->as_double() == 0.5);
  CHECK(v->get("ok")->as_bool());
  CHECK(v->get("arr")->as_array().size() == 2u);

  CHECK(!JsonParser::parse("{").has_value());
  CHECK(!JsonParser::parse("[1,2,]").has_value());
  CHECK(!JsonParser::parse("123 trailing").has_value());
}

TEST(chat_template_chatml_thinking_and_tools) {
  std::vector<ChatMessage> msgs = {{"system", "You are helpful."}, {"user", "Weather in Tokyo?"}};
  RenderOptions opts;
  opts.template_style = "chatml";
  opts.enable_thinking = false;
  opts.tools_json = R"([{"name":"get_weather"}])";
  std::string out = ChatTemplateRenderer::render(msgs, opts);
  CHECK(out.find("<|im_start|>system\nYou are helpful.") != std::string::npos);
  CHECK(out.find("# Tools") != std::string::npos);
  CHECK(out.find("get_weather") != std::string::npos);
  CHECK(out.find("<|im_start|>user\nWeather in Tokyo?<|im_end|>\n") != std::string::npos);
  CHECK(out.find("<|im_start|>assistant\n<think>\n\n</think>\n\n") != std::string::npos);
}

TEST(assistant_event_parser_reasoning_and_tool_calls_split_char_by_char) {
  std::string stream =
      "<think>step 1</think>Sure! <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>";
  AssistantEventParser parser;
  std::string content, reasoning;
  std::vector<AssistantEvent> tools;

  // Feed 1 byte at a time to stress tag holdback boundaries!
  for (char c : stream) {
    for (const auto& ev : parser.feed(std::string_view(&c, 1))) {
      if (ev.kind == AssistantEventKind::kContentDelta)
        content.append(ev.text);
      if (ev.kind == AssistantEventKind::kReasoningDelta)
        reasoning.append(ev.text);
      if (ev.kind == AssistantEventKind::kToolCall)
        tools.push_back(ev);
    }
  }
  for (const auto& ev : parser.finish()) {
    if (ev.kind == AssistantEventKind::kContentDelta)
      content.append(ev.text);
  }

  CHECK(reasoning == "step 1");
  CHECK(content == "Sure! ");
  CHECK(parser.saw_tool_calls());
  CHECK(tools.size() == 1u);
  CHECK(tools[0].tool_name == "get_weather");
  CHECK(tools[0].tool_arguments_json == R"({"city":"Tokyo"})");
}

TEST(unix_ipc_engine_transport_roundtrip_and_abort) {
  std::string sock = "/tmp/miniinfer_fe_test_" + std::to_string(::getpid()) + ".sock";
  UnixIpcEngineServer srv;
  srv.start(sock);

  UnixIpcEngineClient cli;
  cli.connect(sock);

  GenerateRequest req;
  req.req_id = 99;
  req.prompt_token_ids = {1, 2, 3};
  req.rendered_prompt = "hello";
  req.namespace_id = 777;
  req.max_tokens = 16;
  req.temperature = 0.25f;
  cli.submit(req);

  auto got = srv.drain_requests(200);
  CHECK(got.size() == 1u);
  CHECK(got[0].req_id == 99u);
  CHECK(got[0].namespace_id == 777u);
  CHECK(got[0].prompt_token_ids == std::vector<int32_t>({1, 2, 3}));
  CHECK(got[0].rendered_prompt == "hello");

  CHECK(srv.push_output(TokenOutput{99, 42, true, "stop"}));
  auto outs = cli.poll_outputs(200);
  CHECK(outs.size() == 1u);
  CHECK(outs[0].req_id == 99u);
  CHECK(outs[0].token_id == 42);
  CHECK(outs[0].finished);

  cli.abort(99);
  std::vector<uint64_t> aborts;
  for (int i = 0; i < 20 && aborts.empty(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    aborts = srv.drain_aborts();
  }
  CHECK(aborts.size() == 1u);
  CHECK(aborts[0] == 99u);

  cli.close();
  srv.stop();
}

TEST(frontend_server_full_pipeline_render_sse_reasoning_and_tools) {
  // Vocab:
  // 0:"<think>", 1:"plan", 2:"</think>", 3:"Call:", 4:"<tool_call>",
  // 5:"{\"name\":\"calc\",\"arguments\":{\"x\":1}}", 6:"</tool_call>", 7:"<|im_end|>"
  miniinfer::tok::VocabTable vocab({"<think>", "plan", "</think>", "Call:", "<tool_call>",
                                    R"({"name":"calc","arguments":{"x":1}})", "</tool_call>", "<|im_end|>"},
                                   /*special_ids=*/{7});

  auto bridge = std::make_shared<InProcessEngineBridge>();
  FrontendConfig cfg;
  cfg.model_name = "Qwen3-0.6B";
  cfg.default_stop_token_ids = {7};
  FrontendServer fe(cfg, std::move(vocab), bridge);
  uint16_t port = fe.start("127.0.0.1", 0);
  CHECK(port > 0);

  // 1. Engine-free `/v1/chat/completions/render` endpoint (engine never woken).
  std::string render_body =
      R"({"messages":[{"role":"user","content":"2+2?"}],"chat_template_kwargs":{"enable_thinking":false}})";
  std::string render_req =
      "POST /v1/chat/completions/render HTTP/1.1\r\nContent-Length: " + std::to_string(render_body.size()) +
      "\r\n\r\n" + render_body;
  auto render_resp = http_roundtrip(port, render_req);
  CHECK(render_resp.find("200 OK") != std::string::npos);
  CHECK(render_resp.find("<|im_start|>user\\n2+2?<|im_end|>") != std::string::npos);
  CHECK(render_resp.find("<think>\\n\\n</think>") != std::string::npos);

  // 2. Streaming + non-streaming chat completion driven by headless mock engine.
  std::thread engine([&]() {
    int served = 0;
    while (served < 2) {
      auto reqs = bridge->drain_requests(50);
      for (const auto& r : reqs) {
        for (int32_t tid = 0; tid <= 6; ++tid) {
          bridge->push_output(TokenOutput{r.req_id, tid, false, ""});
        }
        bridge->push_output(TokenOutput{r.req_id, 7, true, "stop"});
        ++served;
      }
    }
  });

  // Streaming SSE
  std::string s_body = R"({"stream":true,"messages":[{"role":"user","content":"go"}]})";
  std::string s_req =
      "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " + std::to_string(s_body.size()) + "\r\n\r\n" + s_body;
  auto s_resp = http_roundtrip(port, s_req);
  CHECK(s_resp.find("text/event-stream") != std::string::npos);
  CHECK(s_resp.find("\"reasoning_content\":\"plan\"") != std::string::npos);
  CHECK(s_resp.find("\"content\":\"Call:\"") != std::string::npos);
  CHECK(s_resp.find("\"name\":\"calc\"") != std::string::npos);
  CHECK(s_resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);
  CHECK(s_resp.find("data: [DONE]\n\n") != std::string::npos);

  // Non-streaming JSON
  std::string n_body = R"({"stream":false,"messages":[{"role":"user","content":"go"}]})";
  std::string n_req =
      "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " + std::to_string(n_body.size()) + "\r\n\r\n" + n_body;
  auto n_resp = http_roundtrip(port, n_req);
  CHECK(n_resp.find("application/json") != std::string::npos);
  CHECK(n_resp.find("\"reasoning_content\":\"plan\"") != std::string::npos);
  CHECK(n_resp.find("\"tool_calls\":[") != std::string::npos);
  CHECK(n_resp.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);

  engine.join();
  bridge->close();
  fe.stop();
}
