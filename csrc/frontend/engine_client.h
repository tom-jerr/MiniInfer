#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace miniinfer::fe {

// Token-in / Token-out facade mirroring vLLM's `vllm-engine-core-client` + `vllm-llm`.
// Separates the C++ northbound frontend from the headless EngineCore (either in-process
// via EngineBridge or cross-process via UnixIpcEngineTransport).

struct GenerateRequest {
  uint64_t req_id = 0;
  std::vector<int32_t> prompt_token_ids;
  // Optional raw rendered prompt when frontend delegates tokenization to the engine core.
  std::string rendered_prompt;
  uint64_t namespace_id = 0;
  int32_t max_tokens = 64;
  float temperature = 0.0f;
  bool ignore_eos = false;
};

struct TokenOutput {
  uint64_t req_id = 0;
  int32_t token_id = -1;
  bool finished = false;
  std::string finish_reason;
};

// Abstract engine-core client interface (`vllm-llm` boundary).
class EngineCoreClient {
 public:
  virtual ~EngineCoreClient() = default;
  virtual void submit(GenerateRequest req) = 0;
  virtual void abort(uint64_t req_id) = 0;
  virtual std::vector<TokenOutput> poll_outputs(int timeout_ms = 20) = 0;
};

// In-process zero-serialization bridge between the C++ Frontend and Python LLMEngine.
class InProcessEngineBridge final : public EngineCoreClient {
 public:
  // Frontend side:
  void submit(GenerateRequest req) override {
    {
      std::lock_guard<std::mutex> lk(in_mu_);
      incoming_.push_back(std::move(req));
    }
    in_cv_.notify_one();
  }

  void abort(uint64_t req_id) override {
    {
      std::lock_guard<std::mutex> lk(in_mu_);
      aborts_.push_back(req_id);
    }
    in_cv_.notify_one();
  }

  std::vector<TokenOutput> poll_outputs(int timeout_ms = 20) override {
    std::unique_lock<std::mutex> lk(out_mu_);
    out_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                     [this]() { return !outputs_.empty() || closed_.load(); });
    std::vector<TokenOutput> res;
    res.reserve(outputs_.size());
    while (!outputs_.empty()) {
      res.push_back(std::move(outputs_.front()));
      outputs_.pop_front();
    }
    return res;
  }

  // Headless EngineCore side:
  std::vector<GenerateRequest> drain_requests(int wait_ms = 0) {
    std::unique_lock<std::mutex> lk(in_mu_);
    if (wait_ms > 0) {
      in_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms),
                      [this]() { return !incoming_.empty() || !aborts_.empty() || closed_.load(); });
    }
    std::vector<GenerateRequest> res;
    res.reserve(incoming_.size());
    while (!incoming_.empty()) {
      res.push_back(std::move(incoming_.front()));
      incoming_.pop_front();
    }
    return res;
  }

  std::vector<uint64_t> drain_aborts() {
    std::lock_guard<std::mutex> lk(in_mu_);
    std::vector<uint64_t> res;
    res.swap(aborts_);
    return res;
  }

  void push_outputs(const std::vector<TokenOutput>& batch) {
    if (batch.empty())
      return;
    {
      std::lock_guard<std::mutex> lk(out_mu_);
      for (const auto& o : batch) {
        outputs_.push_back(o);
      }
    }
    out_cv_.notify_one();
  }

  void push_output(TokenOutput out) {
    {
      std::lock_guard<std::mutex> lk(out_mu_);
      outputs_.push_back(std::move(out));
    }
    out_cv_.notify_one();
  }

  void close() {
    closed_.store(true);
    in_cv_.notify_all();
    out_cv_.notify_all();
  }

 private:
  std::atomic<bool> closed_{false};

  std::mutex in_mu_;
  std::condition_variable in_cv_;
  std::deque<GenerateRequest> incoming_;
  std::vector<uint64_t> aborts_;

  std::mutex out_mu_;
  std::condition_variable out_cv_;
  std::deque<TokenOutput> outputs_;
};

// Binary framed IPC protocol over AF_UNIX stream socket (zero-libzmq equivalent of
// vllm-engine-core-client's IPC transport for cross-process headless EngineCore).
//
// Wire format: [uint32_t payload_len][uint8_t msg_type][payload bytes...]
namespace ipc_wire {

enum class MsgType : uint8_t {
  kGenerate = 1,
  kAbort = 2,
  kTokenOutput = 3,
};

inline void write_u32(std::string& buf, uint32_t v) {
  buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void write_u64(std::string& buf, uint64_t v) {
  buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void write_i32(std::string& buf, int32_t v) {
  buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}
inline void write_f32(std::string& buf, float v) {
  buf.append(reinterpret_cast<const char*>(&v), sizeof(v));
}

inline bool read_u32(const uint8_t*& p, const uint8_t* end, uint32_t& out) {
  if (end - p < 4)
    return false;
  std::memcpy(&out, p, 4);
  p += 4;
  return true;
}
inline bool read_u64(const uint8_t*& p, const uint8_t* end, uint64_t& out) {
  if (end - p < 8)
    return false;
  std::memcpy(&out, p, 8);
  p += 8;
  return true;
}
inline bool read_i32(const uint8_t*& p, const uint8_t* end, int32_t& out) {
  if (end - p < 4)
    return false;
  std::memcpy(&out, p, 4);
  p += 4;
  return true;
}
inline bool read_f32(const uint8_t*& p, const uint8_t* end, float& out) {
  if (end - p < 4)
    return false;
  std::memcpy(&out, p, 4);
  p += 4;
  return true;
}

inline bool send_frame(int fd, MsgType type, const std::string& payload) {
  uint32_t total = static_cast<uint32_t>(1 + payload.size());
  std::string hdr;
  hdr.reserve(5);
  write_u32(hdr, total);
  hdr.push_back(static_cast<char>(type));

  auto send_buf = [&](const char* data, size_t len) -> bool {
    size_t sent = 0;
    while (sent < len) {
      ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
      if (n <= 0)
        return false;
      sent += static_cast<size_t>(n);
    }
    return true;
  };
  return send_buf(hdr.data(), hdr.size()) && send_buf(payload.data(), payload.size());
}

inline bool recv_exact(int fd, void* dst, size_t len) {
  auto* p = static_cast<uint8_t*>(dst);
  size_t got = 0;
  while (got < len) {
    ssize_t n = ::recv(fd, p + got, len - got, 0);
    if (n <= 0)
      return false;
    got += static_cast<size_t>(n);
  }
  return true;
}

inline bool recv_frame(int fd, MsgType& type, std::vector<uint8_t>& payload) {
  uint32_t total = 0;
  if (!recv_exact(fd, &total, sizeof(total)) || total == 0 || total > 64 * 1024 * 1024) {
    return false;
  }
  uint8_t raw_type = 0;
  if (!recv_exact(fd, &raw_type, 1))
    return false;
  type = static_cast<MsgType>(raw_type);
  payload.resize(total - 1);
  if (!payload.empty() && !recv_exact(fd, payload.data(), payload.size())) {
    return false;
  }
  return true;
}

inline std::string encode_generate(const GenerateRequest& req) {
  std::string buf;
  buf.reserve(40 + req.prompt_token_ids.size() * 4 + req.rendered_prompt.size());
  write_u64(buf, req.req_id);
  write_u64(buf, req.namespace_id);
  write_i32(buf, req.max_tokens);
  write_f32(buf, req.temperature);
  buf.push_back(req.ignore_eos ? 1 : 0);
  write_u32(buf, static_cast<uint32_t>(req.prompt_token_ids.size()));
  for (int32_t tid : req.prompt_token_ids) write_i32(buf, tid);
  write_u32(buf, static_cast<uint32_t>(req.rendered_prompt.size()));
  buf.append(req.rendered_prompt);
  return buf;
}

inline bool decode_generate(const std::vector<uint8_t>& data, GenerateRequest& req) {
  const uint8_t* p = data.data();
  const uint8_t* end = p + data.size();
  if (!read_u64(p, end, req.req_id) || !read_u64(p, end, req.namespace_id) || !read_i32(p, end, req.max_tokens) ||
      !read_f32(p, end, req.temperature)) {
    return false;
  }
  if (p >= end)
    return false;
  req.ignore_eos = (*p++ != 0);
  uint32_t n_toks = 0;
  if (!read_u32(p, end, n_toks) || static_cast<size_t>(end - p) < static_cast<size_t>(n_toks) * 4) {
    return false;
  }
  req.prompt_token_ids.resize(n_toks);
  for (uint32_t i = 0; i < n_toks; ++i) {
    read_i32(p, end, req.prompt_token_ids[i]);
  }
  uint32_t prompt_len = 0;
  if (!read_u32(p, end, prompt_len) || static_cast<size_t>(end - p) < prompt_len) {
    return false;
  }
  req.rendered_prompt.assign(reinterpret_cast<const char*>(p), prompt_len);
  return true;
}

inline std::string encode_token_output(const TokenOutput& out) {
  std::string buf;
  buf.reserve(20 + out.finish_reason.size());
  write_u64(buf, out.req_id);
  write_i32(buf, out.token_id);
  buf.push_back(out.finished ? 1 : 0);
  write_u32(buf, static_cast<uint32_t>(out.finish_reason.size()));
  buf.append(out.finish_reason);
  return buf;
}

inline bool decode_token_output(const std::vector<uint8_t>& data, TokenOutput& out) {
  const uint8_t* p = data.data();
  const uint8_t* end = p + data.size();
  if (!read_u64(p, end, out.req_id) || !read_i32(p, end, out.token_id) || p >= end) {
    return false;
  }
  out.finished = (*p++ != 0);
  uint32_t rlen = 0;
  if (!read_u32(p, end, rlen) || static_cast<size_t>(end - p) < rlen) {
    return false;
  }
  out.finish_reason.assign(reinterpret_cast<const char*>(p), rlen);
  return true;
}

}  // namespace ipc_wire

// Unix Domain Socket client (frontend side) -> connects to headless EngineCore IPC server.
class UnixIpcEngineClient final : public EngineCoreClient {
 public:
  UnixIpcEngineClient() = default;
  ~UnixIpcEngineClient() override { close(); }

  void connect(const std::string& socket_path) {
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0)
      throw std::runtime_error("UnixIpcEngineClient: socket() failed");
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(addr.sun_path)) {
      ::close(fd);
      throw std::runtime_error("UnixIpcEngineClient: socket path too long");
    }
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
      ::close(fd);
      throw std::runtime_error("UnixIpcEngineClient: connect() failed to " + socket_path);
    }
    fd_ = fd;
    running_.store(true);
    reader_ = std::thread([this]() { read_loop_(); });
  }

  void close() {
    if (!running_.exchange(false))
      return;
    if (fd_ >= 0) {
      ::shutdown(fd_, SHUT_RDWR);
      ::close(fd_);
      fd_ = -1;
    }
    out_cv_.notify_all();
    if (reader_.joinable())
      reader_.join();
  }

  void submit(GenerateRequest req) override {
    std::lock_guard<std::mutex> lk(send_mu_);
    if (fd_ >= 0) {
      ipc_wire::send_frame(fd_, ipc_wire::MsgType::kGenerate, ipc_wire::encode_generate(req));
    }
  }

  void abort(uint64_t req_id) override {
    std::lock_guard<std::mutex> lk(send_mu_);
    if (fd_ >= 0) {
      std::string payload;
      ipc_wire::write_u64(payload, req_id);
      ipc_wire::send_frame(fd_, ipc_wire::MsgType::kAbort, payload);
    }
  }

  std::vector<TokenOutput> poll_outputs(int timeout_ms = 20) override {
    std::unique_lock<std::mutex> lk(out_mu_);
    out_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                     [this]() { return !outputs_.empty() || !running_.load(); });
    std::vector<TokenOutput> res;
    res.reserve(outputs_.size());
    while (!outputs_.empty()) {
      res.push_back(std::move(outputs_.front()));
      outputs_.pop_front();
    }
    return res;
  }

 private:
  void read_loop_() {
    ipc_wire::MsgType type{};
    std::vector<uint8_t> payload;
    while (running_.load()) {
      if (!ipc_wire::recv_frame(fd_, type, payload))
        break;
      if (type == ipc_wire::MsgType::kTokenOutput) {
        TokenOutput out;
        if (ipc_wire::decode_token_output(payload, out)) {
          std::lock_guard<std::mutex> lk(out_mu_);
          outputs_.push_back(std::move(out));
          out_cv_.notify_one();
        }
      }
    }
    running_.store(false);
    out_cv_.notify_all();
  }

  int fd_ = -1;
  std::atomic<bool> running_{false};
  std::mutex send_mu_;
  std::thread reader_;
  std::mutex out_mu_;
  std::condition_variable out_cv_;
  std::deque<TokenOutput> outputs_;
};

// Unix Domain Socket server (headless EngineCore side) -> accepts a frontend process.
class UnixIpcEngineServer {
 public:
  UnixIpcEngineServer() = default;
  ~UnixIpcEngineServer() { stop(); }

  void start(const std::string& socket_path) {
    socket_path_ = socket_path;
    ::unlink(socket_path.c_str());
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0)
      throw std::runtime_error("UnixIpcEngineServer: socket() failed");
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(addr.sun_path)) {
      ::close(fd);
      throw std::runtime_error("UnixIpcEngineServer: socket path too long");
    }
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0 || ::listen(fd, 4) < 0) {
      ::close(fd);
      throw std::runtime_error("UnixIpcEngineServer: bind/listen failed");
    }
    listen_fd_ = fd;
    running_.store(true);
    worker_ = std::thread([this]() { serve_loop_(); });
  }

  void stop() {
    if (!running_.exchange(false))
      return;
    if (listen_fd_ >= 0) {
      ::shutdown(listen_fd_, SHUT_RDWR);
      ::close(listen_fd_);
      listen_fd_ = -1;
    }
    {
      std::lock_guard<std::mutex> lk(client_mu_);
      if (client_fd_ >= 0) {
        ::shutdown(client_fd_, SHUT_RDWR);
        ::close(client_fd_);
        client_fd_ = -1;
      }
    }
    in_cv_.notify_all();
    if (worker_.joinable())
      worker_.join();
    if (!socket_path_.empty())
      ::unlink(socket_path_.c_str());
  }

  std::vector<GenerateRequest> drain_requests(int wait_ms = 0) {
    std::unique_lock<std::mutex> lk(in_mu_);
    if (wait_ms > 0) {
      in_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms),
                      [this]() { return !incoming_.empty() || !aborts_.empty() || !running_.load(); });
    }
    std::vector<GenerateRequest> res;
    res.reserve(incoming_.size());
    while (!incoming_.empty()) {
      res.push_back(std::move(incoming_.front()));
      incoming_.pop_front();
    }
    return res;
  }

  std::vector<uint64_t> drain_aborts() {
    std::lock_guard<std::mutex> lk(in_mu_);
    std::vector<uint64_t> res;
    res.swap(aborts_);
    return res;
  }

  bool push_output(const TokenOutput& out) {
    std::lock_guard<std::mutex> lk(client_mu_);
    if (client_fd_ < 0)
      return false;
    return ipc_wire::send_frame(client_fd_, ipc_wire::MsgType::kTokenOutput, ipc_wire::encode_token_output(out));
  }

 private:
  void serve_loop_() {
    while (running_.load()) {
      pollfd pfd{listen_fd_, POLLIN, 0};
      if (::poll(&pfd, 1, 50) <= 0)
        continue;
      int cfd = ::accept(listen_fd_, nullptr, nullptr);
      if (cfd < 0)
        continue;
      {
        std::lock_guard<std::mutex> lk(client_mu_);
        client_fd_ = cfd;
      }
      ipc_wire::MsgType type{};
      std::vector<uint8_t> payload;
      while (running_.load() && ipc_wire::recv_frame(cfd, type, payload)) {
        if (type == ipc_wire::MsgType::kGenerate) {
          GenerateRequest req;
          if (ipc_wire::decode_generate(payload, req)) {
            std::lock_guard<std::mutex> lk(in_mu_);
            incoming_.push_back(std::move(req));
            in_cv_.notify_one();
          }
        } else if (type == ipc_wire::MsgType::kAbort && payload.size() >= 8) {
          uint64_t rid = 0;
          std::memcpy(&rid, payload.data(), 8);
          std::lock_guard<std::mutex> lk(in_mu_);
          aborts_.push_back(rid);
          in_cv_.notify_one();
        }
      }
      {
        std::lock_guard<std::mutex> lk(client_mu_);
        if (client_fd_ == cfd) {
          ::close(client_fd_);
          client_fd_ = -1;
        }
      }
    }
  }

  std::string socket_path_;
  int listen_fd_ = -1;
  std::mutex client_mu_;
  int client_fd_ = -1;
  std::atomic<bool> running_{false};
  std::thread worker_;

  std::mutex in_mu_;
  std::condition_variable in_cv_;
  std::deque<GenerateRequest> incoming_;
  std::vector<uint64_t> aborts_;
};

}  // namespace miniinfer::fe
