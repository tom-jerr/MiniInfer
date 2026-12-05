#pragma once

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <strings.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace miniinfer::srv {

// RFC 8259 JSON string escaper for zero-GIL SSE chunk serialization.
inline std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  static constexpr char kHex[] = "0123456789abcdef";
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      case '\b':
        out.append("\\b");
        break;
      case '\f':
        out.append("\\f");
        break;
      case '\n':
        out.append("\\n");
        break;
      case '\r':
        out.append("\\r");
        break;
      case '\t':
        out.append("\\t");
        break;
      default:
        if (c < 0x20) {
          out.append("\\u00");
          out.push_back(kHex[(c >> 4) & 0x0F]);
          out.push_back(kHex[c & 0x0F]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

inline int64_t unix_timestamp_sec() {
  using namespace std::chrono;
  return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

// Formats an OpenAI-compatible chat.completion.chunk SSE payload (without the
// leading "data: " and trailing "\n\n", which the server adds when streaming).
inline std::string format_chat_chunk(uint64_t req_id, std::string_view model, std::string_view delta_content,
                                     std::string_view finish_reason = "") {
  std::string out;
  out.reserve(160 + model.size() + delta_content.size());
  out.append("{\"id\":\"chatcmpl-");
  out.append(std::to_string(req_id));
  out.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
  out.append(std::to_string(unix_timestamp_sec()));
  out.append(",\"model\":\"");
  out.append(json_escape(model));
  out.append("\",\"choices\":[{\"index\":0,\"delta\":{");
  if (!delta_content.empty()) {
    out.append("\"content\":\"");
    out.append(json_escape(delta_content));
    out.push_back('"');
  }
  out.append("},\"finish_reason\":");
  if (finish_reason.empty()) {
    out.append("null");
  } else {
    out.push_back('"');
    out.append(json_escape(finish_reason));
    out.push_back('"');
  }
  out.append("}]}");
  return out;
}

inline std::string format_completion_chunk(uint64_t req_id, std::string_view model, std::string_view delta_text,
                                           std::string_view finish_reason = "") {
  std::string out;
  out.reserve(140 + model.size() + delta_text.size());
  out.append("{\"id\":\"cmpl-");
  out.append(std::to_string(req_id));
  out.append("\",\"object\":\"text_completion\",\"created\":");
  out.append(std::to_string(unix_timestamp_sec()));
  out.append(",\"model\":\"");
  out.append(json_escape(model));
  out.append("\",\"choices\":[{\"index\":0,\"text\":\"");
  out.append(json_escape(delta_text));
  out.append("\",\"finish_reason\":");
  if (finish_reason.empty()) {
    out.append("null");
  } else {
    out.push_back('"');
    out.append(json_escape(finish_reason));
    out.push_back('"');
  }
  out.append("}]}");
  return out;
}

struct IncomingRequest {
  uint64_t req_id = 0;
  std::string method;
  std::string path;
  std::string body;
  bool stream = false;
};

// Lean internal-network C++20 epoll + SO_REUSEPORT + eventfd HTTP/1.1 + SSE server.
// Supports HTTP/1.1 Keep-Alive, Transfer-Encoding: chunked (request & SSE response),
// and zero-dependency OpenAI-compatible inference endpoints off the Python GIL.
class HttpServer {
 public:
  static constexpr size_t kMaxHeaderBytes = 64 * 1024;
  static constexpr size_t kMaxBodyBytes = 16 * 1024 * 1024;
  static constexpr size_t kMaxWriteBufBytes = 4 * 1024 * 1024;
  static constexpr size_t kCoalesceFlushBytes = 16 * 1024;
  static constexpr int64_t kIdleTimeoutNs = 60LL * 1000 * 1000 * 1000;

  explicit HttpServer(std::string model_name = "miniinfer") : model_name_(std::move(model_name)) {}

  ~HttpServer() { stop(); }

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  // Starts N epoll+SO_REUSEPORT workers on `host:port` (port=0 picks an ephemeral port).
  uint16_t start(const std::string& host = "127.0.0.1", uint16_t port = 8000, int num_workers = 4) {
    if (running_.load()) {
      return bound_port_;
    }
    if (num_workers < 1) {
      num_workers = 1;
    }

    std::vector<std::unique_ptr<Worker>> workers;
    workers.reserve(static_cast<size_t>(num_workers));

    auto cleanup = [&]() {
      for (auto& w : workers) {
        if (w->listen_fd >= 0)
          ::close(w->listen_fd);
        if (w->event_fd >= 0)
          ::close(w->event_fd);
        if (w->epoll_fd >= 0)
          ::close(w->epoll_fd);
      }
    };

    uint16_t resolved_port = port;
    for (int i = 0; i < num_workers; ++i) {
      auto w = std::make_unique<Worker>();
      w->id = i;

      w->listen_fd = create_listen_socket_(host, resolved_port, (i == 0 ? &resolved_port : nullptr));
      if (w->listen_fd < 0) {
        cleanup();
        throw std::runtime_error("HttpServer: failed to bind/listen on " + host + ":" + std::to_string(resolved_port));
      }

      w->epoll_fd = ::epoll_create1(EPOLL_CLOEXEC);
      w->event_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
      if (w->epoll_fd < 0 || w->event_fd < 0) {
        if (w->listen_fd >= 0)
          ::close(w->listen_fd);
        if (w->event_fd >= 0)
          ::close(w->event_fd);
        if (w->epoll_fd >= 0)
          ::close(w->epoll_fd);
        cleanup();
        throw std::runtime_error("HttpServer: epoll_create1/eventfd failed");
      }

      epoll_event ev{};
      ev.events = EPOLLIN;
      ev.data.fd = w->listen_fd;
      if (::epoll_ctl(w->epoll_fd, EPOLL_CTL_ADD, w->listen_fd, &ev) < 0) {
        if (w->listen_fd >= 0)
          ::close(w->listen_fd);
        if (w->event_fd >= 0)
          ::close(w->event_fd);
        if (w->epoll_fd >= 0)
          ::close(w->epoll_fd);
        cleanup();
        throw std::runtime_error("HttpServer: epoll_ctl(listen_fd) failed");
      }

      ev.events = EPOLLIN;
      ev.data.fd = w->event_fd;
      if (::epoll_ctl(w->epoll_fd, EPOLL_CTL_ADD, w->event_fd, &ev) < 0) {
        if (w->listen_fd >= 0)
          ::close(w->listen_fd);
        if (w->event_fd >= 0)
          ::close(w->event_fd);
        if (w->epoll_fd >= 0)
          ::close(w->epoll_fd);
        cleanup();
        throw std::runtime_error("HttpServer: epoll_ctl(event_fd) failed");
      }

      workers.push_back(std::move(w));
    }

    bound_port_ = resolved_port;
    workers_ = std::move(workers);
    running_.store(true);

    for (auto& w : workers_) {
      Worker* wp = w.get();
      wp->thread = std::thread([this, wp]() { worker_loop_(*wp); });
    }
    return bound_port_;
  }

  void stop() {
    if (!running_.exchange(false)) {
      return;
    }

    req_cv_.notify_all();
    for (auto& w : workers_) {
      wake_worker_(*w);
    }
    for (auto& w : workers_) {
      if (w->thread.joinable()) {
        w->thread.join();
      }
      if (w->listen_fd >= 0) {
        ::close(w->listen_fd);
        w->listen_fd = -1;
      }
      if (w->event_fd >= 0) {
        ::close(w->event_fd);
        w->event_fd = -1;
      }
      if (w->epoll_fd >= 0) {
        ::close(w->epoll_fd);
        w->epoll_fd = -1;
      }
    }
    workers_.clear();

    std::lock_guard<std::mutex> lk(routes_mu_);
    routes_.clear();
  }

  uint16_t port() const { return bound_port_; }
  bool is_running() const { return running_.load(); }
  void set_index_html(std::string html) { index_html_ = std::move(html); }
  void set_metrics_json(std::string json) {
    std::lock_guard<std::mutex> lk(metrics_mu_);
    metrics_json_ = std::move(json);
  }

  // Non-blocking drain of pending inference requests.
  std::vector<IncomingRequest> poll_requests() {
    std::lock_guard<std::mutex> lk(req_mu_);
    std::vector<IncomingRequest> out;
    out.reserve(req_queue_.size());
    while (!req_queue_.empty()) {
      out.push_back(std::move(req_queue_.front()));
      req_queue_.pop_front();
    }
    return out;
  }

  // Wait up to `timeout_ms` for at least one incoming request.
  std::vector<IncomingRequest> wait_requests(int timeout_ms = 50) {
    std::unique_lock<std::mutex> lk(req_mu_);
    req_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                     [this]() { return !req_queue_.empty() || !running_.load(); });
    std::vector<IncomingRequest> out;
    out.reserve(req_queue_.size());
    while (!req_queue_.empty()) {
      out.push_back(std::move(req_queue_.front()));
      req_queue_.pop_front();
    }
    return out;
  }

  // Push one SSE data payload (without "data: " / "\n\n") to a streaming request.
  bool push_chunk(uint64_t req_id, std::string payload) {
    Route route{};
    {
      std::lock_guard<std::mutex> lk(routes_mu_);
      auto it = routes_.find(req_id);
      if (it == routes_.end()) {
        return false;
      }
      route = it->second;
    }
    auto& w = *workers_[static_cast<size_t>(route.worker_id)];
    {
      std::lock_guard<std::mutex> lk(w.outbox_mu);
      w.outbox.push_back(OutMsg{OutMsg::Kind::kChunk, req_id, route.fd, std::move(payload), 200});
    }
    wake_worker_(w);
    return true;
  }

  // Finish a request.
  // - For SSE (`stream=true`): sends `data: [DONE]\n\n` + chunked terminator `0\r\n\r\n`.
  // - For non-SSE (`stream=false`): sends `final_json` as HTTP `status_code` application/json.
  bool finish_request(uint64_t req_id, std::string final_json = "", int status_code = 200) {
    Route route{};
    {
      std::lock_guard<std::mutex> lk(routes_mu_);
      auto it = routes_.find(req_id);
      if (it == routes_.end()) {
        return false;
      }
      route = it->second;
      routes_.erase(it);
    }
    auto& w = *workers_[static_cast<size_t>(route.worker_id)];
    {
      std::lock_guard<std::mutex> lk(w.outbox_mu);
      w.outbox.push_back(OutMsg{OutMsg::Kind::kFinish, req_id, route.fd, std::move(final_json), status_code});
    }
    wake_worker_(w);
    return true;
  }

  // Drain request IDs whose HTTP client disconnected mid-request/stream.
  std::vector<uint64_t> poll_cancelled() {
    std::lock_guard<std::mutex> lk(cancel_mu_);
    std::vector<uint64_t> out;
    out.swap(cancelled_ids_);
    return out;
  }

 private:
  struct Route {
    int worker_id = 0;
    int fd = -1;
  };

  struct OutMsg {
    enum class Kind : uint8_t { kChunk, kFinish } kind = Kind::kChunk;
    uint64_t req_id = 0;
    int fd = -1;
    std::string payload;
    int status_code = 200;
  };

  enum class ConnState : uint8_t {
    kReadingReq,
    kWaitingEngine,
    kStreamingSse,
    kDrainingWrite,
  };

  struct Conn {
    int fd = -1;
    ConnState state = ConnState::kReadingReq;
    bool keep_alive = true;
    bool epoll_out_armed = false;
    bool dirty_write = false;
    uint64_t active_req_id = 0;
    int64_t last_active_ns = 0;
    std::string in_buf;
    std::string out_buf;
    size_t out_offset = 0;
  };

  struct Worker {
    int id = 0;
    int listen_fd = -1;
    int epoll_fd = -1;
    int event_fd = -1;
    std::thread thread;
    std::mutex outbox_mu;
    std::deque<OutMsg> outbox;
    std::unordered_map<int, Conn> conns;
  };

  static int64_t now_ns_() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
  }

  static void wake_worker_(Worker& w) {
    if (w.event_fd >= 0) {
      uint64_t one = 1;
      ssize_t ignored = ::write(w.event_fd, &one, sizeof(one));
      (void)ignored;
    }
  }

  static int create_listen_socket_(const std::string& host, uint16_t port, uint16_t* out_port) {
    int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
      return -1;
    }
    int opt = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
      ::close(fd);
      return -1;
    }
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
      ::close(fd);
      return -1;
    }
    if (out_port != nullptr) {
      socklen_t len = sizeof(addr);
      if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) < 0) {
        ::close(fd);
        return -1;
      }
      *out_port = ntohs(addr.sin_port);
    }
    if (::listen(fd, 4096) < 0) {
      ::close(fd);
      return -1;
    }
    return fd;
  }

  static const char* status_reason_(int code) {
    switch (code) {
      case 200:
        return "OK";
      case 400:
        return "Bad Request";
      case 404:
        return "Not Found";
      case 413:
        return "Payload Too Large";
      case 431:
        return "Request Header Fields Too Large";
      case 500:
        return "Internal Server Error";
      case 503:
        return "Service Unavailable";
      default:
        return "Error";
    }
  }

  static bool icontains_(std::string_view haystack, std::string_view needle) {
    if (needle.empty() || haystack.size() < needle.size()) {
      return false;
    }
    for (size_t i = 0; i + needle.size() <= haystack.size(); ++i) {
      if (::strncasecmp(haystack.data() + i, needle.data(), needle.size()) == 0) {
        return true;
      }
    }
    return false;
  }

  static bool parse_uint_(std::string_view s, size_t& out) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    if (s.empty()) {
      return false;
    }
    size_t val = 0;
    for (char c : s) {
      if (c < '0' || c > '9') {
        return false;
      }
      if (val > (kMaxBodyBytes + 1) / 10) {
        out = kMaxBodyBytes + 1;
        return true;
      }
      val = val * 10 + static_cast<size_t>(c - '0');
    }
    out = val;
    return true;
  }

  static bool parse_hex_(std::string_view s, size_t& out) {
    size_t semi = s.find(';');
    if (semi != std::string_view::npos) {
      s = s.substr(0, semi);
    }
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
    if (s.empty()) {
      return false;
    }
    size_t val = 0;
    for (char c : s) {
      size_t d = 0;
      if (c >= '0' && c <= '9') {
        d = static_cast<size_t>(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        d = static_cast<size_t>(10 + c - 'a');
      } else if (c >= 'A' && c <= 'F') {
        d = static_cast<size_t>(10 + c - 'A');
      } else {
        return false;
      }
      if (val > (kMaxBodyBytes + 1) / 16) {
        out = kMaxBodyBytes + 1;
        return true;
      }
      val = (val << 4) | d;
    }
    out = val;
    return true;
  }

  static bool detect_stream_flag_(std::string_view body) {
    size_t pos = body.find("\"stream\"");
    if (pos == std::string_view::npos) {
      return false;
    }
    pos = body.find(':', pos + 8);
    if (pos == std::string_view::npos) {
      return false;
    }
    ++pos;
    while (pos < body.size() && (body[pos] == ' ' || body[pos] == '\t' || body[pos] == '\r' || body[pos] == '\n')) {
      ++pos;
    }
    return body.substr(pos, 4) == "true";
  }

  void mark_cancelled_(uint64_t req_id) {
    std::lock_guard<std::mutex> lk(cancel_mu_);
    cancelled_ids_.push_back(req_id);
  }

  void cancel_active_req_(Conn& conn) {
    if (conn.active_req_id == 0) {
      return;
    }
    const uint64_t rid = conn.active_req_id;
    conn.active_req_id = 0;
    bool was_live = false;
    {
      std::lock_guard<std::mutex> lk(routes_mu_);
      was_live = (routes_.erase(rid) > 0);
    }
    if (was_live) {
      mark_cancelled_(rid);
    }
  }

  void update_epoll_mask_(Worker& w, Conn& conn, bool want_out) {
    if (conn.epoll_out_armed == want_out) {
      return;
    }
    epoll_event ev{};
    ev.events = EPOLLIN | EPOLLRDHUP | (want_out ? EPOLLOUT : 0);
    ev.data.fd = conn.fd;
    if (::epoll_ctl(w.epoll_fd, EPOLL_CTL_MOD, conn.fd, &ev) == 0) {
      conn.epoll_out_armed = want_out;
    }
  }

  void close_conn_(Worker& w, int fd) {
    auto it = w.conns.find(fd);
    if (it != w.conns.end()) {
      cancel_active_req_(it->second);
      w.conns.erase(it);
    }
    ::epoll_ctl(w.epoll_fd, EPOLL_CTL_DEL, fd, nullptr);
    ::close(fd);
  }

  // Flushes buffered bytes on `fd`. Returns false if the connection was closed.
  bool flush_write_(Worker& w, int fd) {
    auto it = w.conns.find(fd);
    if (it == w.conns.end()) {
      return false;
    }
    Conn& conn = it->second;
    while (conn.out_offset < conn.out_buf.size()) {
      ssize_t n = ::send(fd, conn.out_buf.data() + conn.out_offset, conn.out_buf.size() - conn.out_offset,
                         MSG_NOSIGNAL | MSG_DONTWAIT);
      if (n > 0) {
        conn.out_offset += static_cast<size_t>(n);
        conn.last_active_ns = now_ns_();
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        update_epoll_mask_(w, conn, true);
        return true;
      } else {
        close_conn_(w, fd);
        return false;
      }
    }

    conn.out_buf.clear();
    conn.out_offset = 0;
    update_epoll_mask_(w, conn, false);

    if (conn.state == ConnState::kDrainingWrite) {
      if (!conn.keep_alive) {
        close_conn_(w, fd);
        return false;
      }
      conn.state = ConnState::kReadingReq;
      conn.last_active_ns = now_ns_();
    }
    return true;
  }

  // Userspace write-buffer coalescing: appends `data` to `conn.out_buf` and defers
  // `::send()` until the batch finishes (or pending bytes reach kCoalesceFlushBytes).
  bool buffer_write_(Worker& w, int fd, std::string_view data, std::vector<int>* dirty_fds) {
    auto it = w.conns.find(fd);
    if (it == w.conns.end()) {
      return false;
    }
    Conn& conn = it->second;
    const size_t pending = conn.out_buf.size() - conn.out_offset;
    if (pending + data.size() > kMaxWriteBufBytes) {
      close_conn_(w, fd);
      return false;
    }
    conn.out_buf.append(data);
    if (dirty_fds == nullptr || (conn.out_buf.size() - conn.out_offset) >= kCoalesceFlushBytes) {
      conn.dirty_write = false;
      return flush_write_(w, fd);
    }
    if (!conn.dirty_write) {
      conn.dirty_write = true;
      dirty_fds->push_back(fd);
    }
    return true;
  }

  bool append_and_flush_(Worker& w, int fd, std::string_view data) { return buffer_write_(w, fd, data, nullptr); }

  bool queue_json_response_(Worker& w, int fd, int status, std::string_view reason, std::string_view body,
                            bool keep_alive, std::vector<int>* dirty_fds = nullptr) {
    auto it = w.conns.find(fd);
    if (it == w.conns.end()) {
      return false;
    }
    Conn& conn = it->second;
    conn.keep_alive = keep_alive;
    conn.state = ConnState::kDrainingWrite;

    std::string resp;
    resp.reserve(140 + body.size());
    resp.append("HTTP/1.1 ");
    resp.append(std::to_string(status));
    resp.push_back(' ');
    resp.append(reason);
    resp.append("\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: ");
    resp.append(std::to_string(body.size()));
    resp.append(keep_alive ? "\r\nConnection: keep-alive\r\n\r\n" : "\r\nConnection: close\r\n\r\n");
    resp.append(body);
    return buffer_write_(w, fd, resp, dirty_fds);
  }

  bool append_sse_chunk_(Worker& w, int fd, std::string_view payload, std::vector<int>* dirty_fds = nullptr) {
    const size_t sse_len = 6 + payload.size() + 2;  // "data: " + payload + "\n\n"
    char hex[32];
    int hlen = std::snprintf(hex, sizeof(hex), "%zx\r\n", sse_len);
    std::string frame;
    frame.reserve(static_cast<size_t>(hlen) + sse_len + 2);
    frame.append(hex, static_cast<size_t>(hlen));
    frame.append("data: ");
    frame.append(payload);
    frame.append("\n\n\r\n");
    return buffer_write_(w, fd, frame, dirty_fds);
  }

  bool finish_sse_(Worker& w, int fd, std::vector<int>* dirty_fds = nullptr) {
    auto it = w.conns.find(fd);
    if (it == w.conns.end()) {
      return false;
    }
    Conn& conn = it->second;
    conn.active_req_id = 0;
    conn.state = ConnState::kDrainingWrite;
    // "data: [DONE]\n\n" is 14 bytes (0xe), followed by final 0-length chunk.
    static constexpr std::string_view kSseDone = "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
    return buffer_write_(w, fd, kSseDone, dirty_fds);
  }

  // Attempts to parse and dispatch one request from `conn.in_buf`.
  // Returns true if we should keep checking for another request (Keep-Alive).
  bool try_process_request_(Worker& w, int fd) {
    auto it = w.conns.find(fd);
    if (it == w.conns.end() || it->second.state != ConnState::kReadingReq) {
      return false;
    }
    Conn& conn = it->second;

    size_t header_end = conn.in_buf.find("\r\n\r\n");
    if (header_end == std::string::npos) {
      if (conn.in_buf.size() > kMaxHeaderBytes) {
        queue_json_response_(w, fd, 431, "Request Header Fields Too Large", "{\"error\":\"headers too large\"}", false);
      }
      return false;
    }
    if (header_end > kMaxHeaderBytes) {
      queue_json_response_(w, fd, 431, "Request Header Fields Too Large", "{\"error\":\"headers too large\"}", false);
      return false;
    }

    size_t first_eol = conn.in_buf.find("\r\n");
    std::string_view req_line(conn.in_buf.data(), first_eol);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
      queue_json_response_(w, fd, 400, "Bad Request", "{\"error\":\"malformed request line\"}", false);
      return false;
    }

    std::string method(req_line.substr(0, sp1));
    std::string path(req_line.substr(sp1 + 1, sp2 - sp1 - 1));
    std::string_view version = req_line.substr(sp2 + 1);

    bool keep_alive = (version != "HTTP/1.0");
    bool is_chunked = false;
    size_t content_length = 0;

    std::string_view hdrs(conn.in_buf.data() + first_eol + 2, header_end - (first_eol + 2));
    size_t pos = 0;
    while (pos < hdrs.size()) {
      size_t eol = hdrs.find("\r\n", pos);
      if (eol == std::string_view::npos) {
        eol = hdrs.size();
      }
      std::string_view line = hdrs.substr(pos, eol - pos);
      if (line.size() > 15 && ::strncasecmp(line.data(), "content-length:", 15) == 0) {
        if (!parse_uint_(line.substr(15), content_length)) {
          queue_json_response_(w, fd, 400, "Bad Request", "{\"error\":\"invalid content-length\"}", false);
          return false;
        }
        if (content_length > kMaxBodyBytes) {
          queue_json_response_(w, fd, 413, "Payload Too Large", "{\"error\":\"payload too large\"}", false);
          return false;
        }
      } else if (line.size() > 18 && ::strncasecmp(line.data(), "transfer-encoding:", 18) == 0) {
        if (icontains_(line.substr(18), "chunked")) {
          is_chunked = true;
        }
      } else if (line.size() > 11 && ::strncasecmp(line.data(), "connection:", 11) == 0) {
        std::string_view val = line.substr(11);
        if (icontains_(val, "close")) {
          keep_alive = false;
        } else if (icontains_(val, "keep-alive")) {
          keep_alive = true;
        }
      }
      pos = eol + 2;
    }

    std::string body;
    size_t consumed = 0;
    const size_t body_start = header_end + 4;

    if (is_chunked) {
      size_t cur = body_start;
      while (true) {
        size_t line_end = conn.in_buf.find("\r\n", cur);
        if (line_end == std::string::npos) {
          if (conn.in_buf.size() - body_start > kMaxBodyBytes + 4096) {
            queue_json_response_(w, fd, 413, "Payload Too Large", "{\"error\":\"payload too large\"}", false);
          }
          return false;
        }
        size_t chunk_len = 0;
        if (!parse_hex_(std::string_view(conn.in_buf.data() + cur, line_end - cur), chunk_len)) {
          queue_json_response_(w, fd, 400, "Bad Request", "{\"error\":\"invalid chunk size\"}", false);
          return false;
        }
        cur = line_end + 2;
        if (chunk_len == 0) {
          // Terminating chunk: expect "\r\n" (no trailers) or trailers ending with "\r\n\r\n".
          if (conn.in_buf.size() < cur + 2) {
            return false;
          }
          if (conn.in_buf[cur] == '\r' && conn.in_buf[cur + 1] == '\n') {
            consumed = cur + 2;
            break;
          }
          size_t trailer_end = conn.in_buf.find("\r\n\r\n", cur);
          if (trailer_end == std::string::npos) {
            return false;
          }
          consumed = trailer_end + 4;
          break;
        }
        if (body.size() + chunk_len > kMaxBodyBytes) {
          queue_json_response_(w, fd, 413, "Payload Too Large", "{\"error\":\"payload too large\"}", false);
          return false;
        }
        if (conn.in_buf.size() < cur + chunk_len + 2) {
          return false;
        }
        if (conn.in_buf[cur + chunk_len] != '\r' || conn.in_buf[cur + chunk_len + 1] != '\n') {
          queue_json_response_(w, fd, 400, "Bad Request", "{\"error\":\"malformed chunk terminator\"}", false);
          return false;
        }
        body.append(conn.in_buf.data() + cur, chunk_len);
        cur += chunk_len + 2;
      }
    } else {
      if (conn.in_buf.size() < body_start + content_length) {
        return false;
      }
      body.assign(conn.in_buf.data() + body_start, content_length);
      consumed = body_start + content_length;
    }

    conn.in_buf.erase(0, consumed);
    conn.keep_alive = keep_alive;

    // Fast-path endpoints handled directly inside the epoll worker.
    if (method == "OPTIONS") {
      std::string resp =
          "HTTP/1.1 204 No Content\r\n"
          "Access-Control-Allow-Origin: *\r\n"
          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
          "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
          "Content-Length: 0\r\n";
      resp.append(keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n");
      auto it_c = w.conns.find(fd);
      if (it_c == w.conns.end())
        return false;
      it_c->second.keep_alive = keep_alive;
      it_c->second.state = ConnState::kDrainingWrite;
      bool alive = append_and_flush_(w, fd, resp);
      return alive && w.conns.at(fd).state == ConnState::kReadingReq && !w.conns.at(fd).in_buf.empty();
    }
    if (method == "GET" && path == "/favicon.ico") {
      std::string resp = "HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n";
      resp.append(keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n");
      auto it_c = w.conns.find(fd);
      if (it_c == w.conns.end())
        return false;
      it_c->second.keep_alive = keep_alive;
      it_c->second.state = ConnState::kDrainingWrite;
      bool alive = append_and_flush_(w, fd, resp);
      return alive && w.conns.at(fd).state == ConnState::kReadingReq && !w.conns.at(fd).in_buf.empty();
    }
    if (method == "GET" && (path == "/" || path == "/index.html") && !index_html_.empty()) {
      auto it_c = w.conns.find(fd);
      if (it_c == w.conns.end())
        return false;
      it_c->second.keep_alive = keep_alive;
      it_c->second.state = ConnState::kDrainingWrite;
      std::string resp;
      resp.reserve(160 + index_html_.size());
      resp.append("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: ");
      resp.append(std::to_string(index_html_.size()));
      resp.append(keep_alive ? "\r\nConnection: keep-alive\r\n\r\n" : "\r\nConnection: close\r\n\r\n");
      resp.append(index_html_);
      bool alive = append_and_flush_(w, fd, resp);
      return alive && w.conns.at(fd).state == ConnState::kReadingReq && !w.conns.at(fd).in_buf.empty();
    }
    if (method == "GET" && path == "/health") {
      bool alive = queue_json_response_(w, fd, 200, "OK", "{\"status\":\"ok\"}", keep_alive);
      return alive && w.conns.at(fd).state == ConnState::kReadingReq && !w.conns.at(fd).in_buf.empty();
    }
    if (method == "GET" && path == "/v1/models") {
      std::string resp =
          "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_name_) + "\",\"object\":\"model\"}]}";
      bool alive = queue_json_response_(w, fd, 200, "OK", resp, keep_alive);
      return alive && w.conns.at(fd).state == ConnState::kReadingReq && !w.conns.at(fd).in_buf.empty();
    }
    if (method == "GET" && (path == "/v1/metrics" || path == "/metrics")) {
      std::string snap;
      {
        std::lock_guard<std::mutex> lk(metrics_mu_);
        snap = metrics_json_;
      }
      bool alive = queue_json_response_(w, fd, 200, "OK", snap, keep_alive);
      return alive && w.conns.at(fd).state == ConnState::kReadingReq && !w.conns.at(fd).in_buf.empty();
    }
    if (method != "POST" ||
        (path != "/v1/completions" && path != "/v1/chat/completions" && path != "/v1/chat/completions/render")) {
      bool alive = queue_json_response_(w, fd, 404, "Not Found", "{\"error\":\"not found\"}", keep_alive);
      return alive && w.conns.at(fd).state == ConnState::kReadingReq && !w.conns.at(fd).in_buf.empty();
    }

    const bool stream = detect_stream_flag_(body);
    const uint64_t req_id = next_req_id_.fetch_add(1);
    conn.active_req_id = req_id;
    conn.state = stream ? ConnState::kStreamingSse : ConnState::kWaitingEngine;

    {
      std::lock_guard<std::mutex> lk(routes_mu_);
      routes_[req_id] = Route{w.id, fd};
    }

    if (stream) {
      std::string hdr =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream\r\n"
          "Cache-Control: no-cache\r\n"
          "Access-Control-Allow-Origin: *\r\n"
          "Transfer-Encoding: chunked\r\n";
      hdr.append(keep_alive ? "Connection: keep-alive\r\n\r\n" : "Connection: close\r\n\r\n");
      if (!append_and_flush_(w, fd, hdr)) {
        return false;
      }
    }

    {
      std::lock_guard<std::mutex> lk(req_mu_);
      req_queue_.push_back(IncomingRequest{req_id, std::move(method), std::move(path), std::move(body), stream});
    }
    req_cv_.notify_one();
    return false;
  }

  void handle_accept_(Worker& w) {
    while (true) {
      sockaddr_in caddr{};
      socklen_t clen = sizeof(caddr);
      int cfd = ::accept4(w.listen_fd, reinterpret_cast<sockaddr*>(&caddr), &clen, SOCK_NONBLOCK | SOCK_CLOEXEC);
      if (cfd < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      int one = 1;
      ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

      epoll_event ev{};
      ev.events = EPOLLIN | EPOLLRDHUP;
      ev.data.fd = cfd;
      if (::epoll_ctl(w.epoll_fd, EPOLL_CTL_ADD, cfd, &ev) < 0) {
        ::close(cfd);
        continue;
      }
      Conn conn;
      conn.fd = cfd;
      conn.last_active_ns = now_ns_();
      w.conns.emplace(cfd, std::move(conn));
    }
  }

  // Returns false if `fd` was closed.
  bool handle_read_(Worker& w, int fd) {
    char buf[8192];
    while (true) {
      ssize_t n = ::recv(fd, buf, sizeof(buf), MSG_DONTWAIT);
      if (n > 0) {
        auto it = w.conns.find(fd);
        if (it == w.conns.end()) {
          return false;
        }
        Conn& conn = it->second;
        conn.last_active_ns = now_ns_();
        if (conn.state == ConnState::kReadingReq) {
          conn.in_buf.append(buf, static_cast<size_t>(n));
          if (conn.in_buf.size() > kMaxHeaderBytes + kMaxBodyBytes + 65536) {
            queue_json_response_(w, fd, 413, "Payload Too Large", "{\"error\":\"payload too large\"}", false);
            return w.conns.find(fd) != w.conns.end();
          }
        }
      } else if (n == 0) {
        auto it = w.conns.find(fd);
        if (it == w.conns.end()) {
          return false;
        }
        if (it->second.state == ConnState::kReadingReq && !it->second.in_buf.empty()) {
          // Client half-closed after sending a complete request; try to process it.
          it->second.keep_alive = false;
          try_process_request_(w, fd);
          auto it2 = w.conns.find(fd);
          if (it2 != w.conns.end() && it2->second.state == ConnState::kReadingReq) {
            close_conn_(w, fd);
            return false;
          }
          return it2 != w.conns.end();
        }
        close_conn_(w, fd);
        return false;
      } else {
        if (errno == EINTR) {
          continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        }
        close_conn_(w, fd);
        return false;
      }
    }

    while (try_process_request_(w, fd)) {}
    return w.conns.find(fd) != w.conns.end();
  }

  void drain_outbox_(Worker& w) {
    uint64_t val = 0;
    while (::read(w.event_fd, &val, sizeof(val)) > 0) {}

    std::deque<OutMsg> batch;
    {
      std::lock_guard<std::mutex> lk(w.outbox_mu);
      batch.swap(w.outbox);
    }

    std::vector<int> dirty_fds;
    dirty_fds.reserve(batch.size());
    for (auto& msg : batch) {
      auto it = w.conns.find(msg.fd);
      if (it == w.conns.end() || it->second.active_req_id != msg.req_id) {
        continue;
      }
      Conn& conn = it->second;
      if (msg.kind == OutMsg::Kind::kChunk) {
        if (conn.state == ConnState::kStreamingSse) {
          append_sse_chunk_(w, msg.fd, msg.payload, &dirty_fds);
        }
      } else {
        if (conn.state == ConnState::kStreamingSse) {
          finish_sse_(w, msg.fd, &dirty_fds);
        } else if (conn.state == ConnState::kWaitingEngine) {
          conn.active_req_id = 0;
          const char* reason = status_reason_(msg.status_code);
          const std::string_view body = msg.payload.empty() ? std::string_view("{}") : std::string_view(msg.payload);
          queue_json_response_(w, msg.fd, msg.status_code, reason, body, conn.keep_alive, &dirty_fds);
        }
      }
    }

    // Flush each connection once per outbox drain (coalescing multi-chunk/finish writes).
    for (int fd : dirty_fds) {
      auto it = w.conns.find(fd);
      if (it == w.conns.end() || !it->second.dirty_write) {
        continue;
      }
      it->second.dirty_write = false;
      if (flush_write_(w, fd)) {
        while (try_process_request_(w, fd)) {}
      }
    }
  }

  void sweep_idle_(Worker& w, int64_t now_ns) {
    std::vector<int> expired;
    for (const auto& [fd, conn] : w.conns) {
      if (conn.state == ConnState::kReadingReq && (now_ns - conn.last_active_ns) >= kIdleTimeoutNs) {
        expired.push_back(fd);
      }
    }
    for (int fd : expired) {
      close_conn_(w, fd);
    }
  }

  void worker_loop_(Worker& w) {
    static constexpr int kMaxEvents = 256;
    epoll_event events[kMaxEvents];
    int64_t last_sweep_ns = now_ns_();

    while (running_.load(std::memory_order_relaxed)) {
      int n = ::epoll_wait(w.epoll_fd, events, kMaxEvents, 200);
      if (n < 0) {
        if (errno == EINTR) {
          continue;
        }
        break;
      }
      if (!running_.load(std::memory_order_relaxed)) {
        break;
      }

      for (int i = 0; i < n; ++i) {
        const int fd = events[i].data.fd;
        const uint32_t ev = events[i].events;

        if (fd == w.listen_fd) {
          handle_accept_(w);
          continue;
        }
        if (fd == w.event_fd) {
          drain_outbox_(w);
          continue;
        }

        if (ev & EPOLLIN) {
          if (!handle_read_(w, fd)) {
            continue;
          }
        }

        if (ev & (EPOLLERR | EPOLLHUP | EPOLLRDHUP)) {
          auto it = w.conns.find(fd);
          if (it != w.conns.end()) {
            if ((ev & (EPOLLERR | EPOLLHUP)) || it->second.state == ConnState::kWaitingEngine ||
                it->second.state == ConnState::kStreamingSse ||
                (it->second.state == ConnState::kReadingReq && it->second.in_buf.empty())) {
              close_conn_(w, fd);
              continue;
            }
          }
        }

        if (ev & EPOLLOUT) {
          if (flush_write_(w, fd)) {
            while (try_process_request_(w, fd)) {}
          }
        }
      }

      int64_t now = now_ns_();
      if (now - last_sweep_ns >= 1'000'000'000LL) {
        sweep_idle_(w, now);
        last_sweep_ns = now;
      }
    }

    // Shutdown: cleanly close all open client connections.
    std::vector<int> fds;
    fds.reserve(w.conns.size());
    for (const auto& [fd, _] : w.conns) {
      fds.push_back(fd);
    }
    for (int fd : fds) {
      close_conn_(w, fd);
    }
  }

  std::string model_name_;
  std::string index_html_;
  uint16_t bound_port_ = 0;
  std::atomic<bool> running_{false};
  std::atomic<uint64_t> next_req_id_{1};

  std::vector<std::unique_ptr<Worker>> workers_;

  std::mutex req_mu_;
  std::condition_variable req_cv_;
  std::deque<IncomingRequest> req_queue_;

  std::mutex routes_mu_;
  std::unordered_map<uint64_t, Route> routes_;

  std::mutex cancel_mu_;
  std::vector<uint64_t> cancelled_ids_;

  mutable std::mutex metrics_mu_;
  std::string metrics_json_ = "{}";
};

}  // namespace miniinfer::srv
