#include <arpa/inet.h>
#include <chrono>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "http_server.h"
#include "mitest.h"

using namespace miniinfer::srv;

namespace {

int connect_loopback(uint16_t port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

std::string http_roundtrip(uint16_t port, const std::string& raw_req) {
  std::string req = raw_req;
  if (req.find("Connection:") == std::string::npos && req.find("connection:") == std::string::npos) {
    size_t hdr_end = req.find("\r\n\r\n");
    if (hdr_end != std::string::npos) {
      req.insert(hdr_end, "\r\nConnection: close");
    }
  }
  int fd = connect_loopback(port);
  CHECK(fd >= 0);
  ssize_t sent = ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);
  CHECK(sent == static_cast<ssize_t>(req.size()));

  std::string resp;
  char buf[2048];
  while (true) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) {
      break;
    }
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return resp;
}

std::string recv_until(int fd, std::string& carry, const std::string& marker) {
  char buf[2048];
  while (carry.find(marker) == std::string::npos) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    CHECK(n > 0);
    carry.append(buf, static_cast<size_t>(n));
  }
  size_t end = carry.find(marker) + marker.size();
  std::string out = carry.substr(0, end);
  carry.erase(0, end);
  return out;
}

std::string recv_content_length_response(int fd, std::string& carry) {
  std::string hdr = recv_until(fd, carry, "\r\n\r\n");
  size_t cl_pos = hdr.find("Content-Length:");
  CHECK(cl_pos != std::string::npos);
  size_t cl_end = hdr.find("\r\n", cl_pos);
  size_t cl = std::stoull(hdr.substr(cl_pos + 15, cl_end - (cl_pos + 15)));
  char buf[2048];
  while (carry.size() < cl) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    CHECK(n > 0);
    carry.append(buf, static_cast<size_t>(n));
  }
  std::string body = carry.substr(0, cl);
  carry.erase(0, cl);
  return hdr + body;
}

}  // namespace

TEST(http_server_health_and_models) {
  HttpServer srv("Qwen3-0.6B");
  uint16_t port = srv.start("127.0.0.1", 0);
  CHECK(port > 0);

  auto health = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
  CHECK(health.find("200 OK") != std::string::npos);
  CHECK(health.find("\"status\":\"ok\"") != std::string::npos);

  auto models = http_roundtrip(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
  CHECK(models.find("200 OK") != std::string::npos);
  CHECK(models.find("Qwen3-0.6B") != std::string::npos);

  srv.stop();
}

TEST(http_server_sse_streaming_and_non_streaming) {
  HttpServer srv("Qwen3-0.6B");
  uint16_t port = srv.start("127.0.0.1", 0);

  std::thread engine([&]() {
    int handled = 0;
    while (handled < 2) {
      auto reqs = srv.wait_requests(50);
      for (const auto& r : reqs) {
        if (r.stream) {
          srv.push_chunk(r.req_id, format_chat_chunk(r.req_id, "Qwen3-0.6B", "Hello"));
          srv.push_chunk(r.req_id, format_chat_chunk(r.req_id, "Qwen3-0.6B", " world", "stop"));
          srv.finish_request(r.req_id);
        } else {
          srv.finish_request(r.req_id, "{\"id\":\"ok\",\"choices\":[{\"text\":\"42\"}]}");
        }
        ++handled;
      }
    }
  });

  std::string body1 = "{\"model\":\"Qwen3-0.6B\",\"stream\":true,\"messages\":[]}";
  std::string req1 =
      "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " + std::to_string(body1.size()) + "\r\n\r\n" + body1;
  auto resp1 = http_roundtrip(port, req1);
  CHECK(resp1.find("text/event-stream") != std::string::npos);
  CHECK(resp1.find("data: {\"id\":\"chatcmpl-") != std::string::npos);
  CHECK(resp1.find("\"content\":\"Hello\"") != std::string::npos);
  CHECK(resp1.find("\"content\":\" world\"") != std::string::npos);
  CHECK(resp1.find("data: [DONE]\n\n") != std::string::npos);

  std::string body2 = "{\"model\":\"Qwen3-0.6B\",\"stream\":false,\"prompt\":\"hi\"}";
  std::string req2 =
      "POST /v1/completions HTTP/1.1\r\nContent-Length: " + std::to_string(body2.size()) + "\r\n\r\n" + body2;
  auto resp2 = http_roundtrip(port, req2);
  CHECK(resp2.find("application/json") != std::string::npos);
  CHECK(resp2.find("\"text\":\"42\"") != std::string::npos);

  engine.join();
  srv.stop();
}

TEST(http_server_client_disconnect_triggers_cancel) {
  HttpServer srv("Qwen3-0.6B");
  uint16_t port = srv.start("127.0.0.1", 0);

  int fd = connect_loopback(port);
  CHECK(fd >= 0);
  std::string body = "{\"stream\":true,\"messages\":[]}";
  std::string req =
      "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  ::send(fd, req.data(), req.size(), MSG_NOSIGNAL);

  std::vector<IncomingRequest> reqs;
  for (int i = 0; i < 40 && reqs.empty(); ++i) {
    reqs = srv.wait_requests(25);
  }
  CHECK(reqs.size() == 1u);
  uint64_t rid = reqs[0].req_id;

  char buf[256];
  ::recv(fd, buf, sizeof(buf), 0);
  ::close(fd);

  std::vector<uint64_t> cancelled;
  for (int i = 0; i < 40 && cancelled.empty(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    cancelled = srv.poll_cancelled();
  }
  CHECK(cancelled.size() == 1u);
  CHECK(cancelled[0] == rid);

  srv.stop();
}

TEST(http_server_keep_alive_json_and_chunked_sse) {
  HttpServer srv("Qwen3-0.6B");
  uint16_t port = srv.start("127.0.0.1", 0, 4);

  std::thread engine([&]() {
    while (true) {
      auto reqs = srv.wait_requests(50);
      for (const auto& r : reqs) {
        srv.push_chunk(r.req_id, format_chat_chunk(r.req_id, "Qwen3-0.6B", "Hi", "stop"));
        srv.finish_request(r.req_id);
        return;
      }
    }
  });

  int fd = connect_loopback(port);
  CHECK(fd >= 0);
  std::string carry;

  // 1) JSON Keep-Alive on fd
  std::string r1 = "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n";
  CHECK(::send(fd, r1.data(), r1.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(r1.size()));
  auto resp1 = recv_content_length_response(fd, carry);
  CHECK(resp1.find("200 OK") != std::string::npos);
  CHECK(resp1.find("Connection: keep-alive") != std::string::npos);

  // 2) Chunked SSE Keep-Alive on the SAME fd
  std::string body = "{\"model\":\"Qwen3-0.6B\",\"stream\":true,\"messages\":[]}";
  std::string r2 =
      "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body;
  CHECK(::send(fd, r2.data(), r2.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(r2.size()));
  auto resp2 = recv_until(fd, carry, "0\r\n\r\n");
  CHECK(resp2.find("Transfer-Encoding: chunked") != std::string::npos);
  CHECK(resp2.find("Connection: keep-alive") != std::string::npos);
  CHECK(resp2.find("\"content\":\"Hi\"") != std::string::npos);
  CHECK(resp2.find("data: [DONE]\n\n") != std::string::npos);

  // 3) Third request on the SAME fd with Connection: close
  std::string r3 = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
  CHECK(::send(fd, r3.data(), r3.size(), MSG_NOSIGNAL) == static_cast<ssize_t>(r3.size()));
  auto resp3 = recv_content_length_response(fd, carry);
  CHECK(resp3.find("200 OK") != std::string::npos);
  CHECK(resp3.find("Qwen3-0.6B") != std::string::npos);
  char eof_buf[16];
  CHECK(::recv(fd, eof_buf, sizeof(eof_buf), 0) == 0);

  ::close(fd);
  engine.join();
  srv.stop();
}

TEST(http_server_chunked_request_body) {
  HttpServer srv("Qwen3-0.6B");
  uint16_t port = srv.start("127.0.0.1", 0, 2);

  std::string captured_body;
  std::thread engine([&]() {
    while (true) {
      auto reqs = srv.wait_requests(50);
      for (const auto& r : reqs) {
        captured_body = r.body;
        srv.finish_request(r.req_id, "{\"ok\":true}");
        return;
      }
    }
  });

  std::string part1 = "{\"prompt\":\"hi\",";
  std::string part2 = "\"stream\":false}";
  std::string req =
      "POST /v1/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
      "f\r\n" +
      part1 +
      "\r\n"
      "f\r\n" +
      part2 +
      "\r\n"
      "0\r\n\r\n";
  auto resp = http_roundtrip(port, req);
  CHECK(resp.find("200 OK") != std::string::npos);
  CHECK(resp.find("{\"ok\":true}") != std::string::npos);

  engine.join();
  CHECK(captured_body == part1 + part2);
  srv.stop();
}

TEST(http_server_multi_worker_concurrent_requests) {
  HttpServer srv("Qwen3-0.6B");
  uint16_t port = srv.start("127.0.0.1", 0, 4);

  std::atomic<int> served{0};
  std::thread engine([&]() {
    while (served.load() < 8) {
      auto reqs = srv.wait_requests(20);
      for (const auto& r : reqs) {
        srv.finish_request(r.req_id, "{\"id\":" + std::to_string(r.req_id) + "}");
        served.fetch_add(1);
      }
    }
  });

  std::vector<std::thread> clients;
  std::atomic<int> ok_count{0};
  for (int i = 0; i < 16; ++i) {
    clients.emplace_back([&, i]() {
      if (i % 2 == 0) {
        auto r = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        if (r.find("200 OK") != std::string::npos)
          ok_count.fetch_add(1);
      } else {
        std::string b = "{\"prompt\":\"p\",\"stream\":false}";
        std::string q = "POST /v1/completions HTTP/1.1\r\nContent-Length: " + std::to_string(b.size()) + "\r\n\r\n" + b;
        auto r = http_roundtrip(port, q);
        if (r.find("200 OK") != std::string::npos)
          ok_count.fetch_add(1);
      }
    });
  }
  for (auto& t : clients) t.join();
  engine.join();
  CHECK(ok_count.load() == 16);
  srv.stop();
}
