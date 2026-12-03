# MiniInfer 网络库选型与性能优化实测对比（Proxygen / Folly / cppzmq / 裸 epoll）

> 本文汇总 MiniInfer 在内网 LLM 推理服务场景下对 **Proxygen + FBThrift**、**folly::EventBase**、**cppzmq (libzmq)** 与 **裸 `epoll + SO_REUSEPORT + eventfd`（含用户态写缓冲合包）** 四种方案的实测数据、架构取舍与真实 GPU 端到端对比（vs vLLM 0.31.0）。

---

## 1. 场景定位与协议裁剪结论

MiniInfer 面向**内网推理部署**（前端有 Nginx/Envoy 终结 TLS 与公网 HTTP/2/3），核心瓶颈在 GPU 推理与调度，网络层只需要：

- **保留**：HTTP/1.1 Keep-Alive、`Transfer-Encoding: chunked`（请求体解码 + SSE 流式响应）、`/health`、`/v1/models`、`/v1/completions`、`/v1/chat/completions`、`/v1/chat/completions/render`，以及基础防护上限（Header ≤ 64 KB、Body ≤ 16 MB、单连接写缓冲 ≤ 4 MB 慢客户端断连触发 `poll_cancelled()`、60 s 空闲回收、`EPOLLRDHUP` 即时断连感知）。
- **删除**：`meta_frontend`（Proxygen + FBThrift + vcpkg 依赖链）、TLS、HTTP/2、HTTP/3/QUIC、压缩、WebSocket、Multipart、Pipelining。

---

## 2. 候选方案总览

| 方案 | 独立二进制 / `.so` 体积 | 三方依赖 | 4-worker RSS | 适用结论 |
| :--- | ---: | :--- | ---: | :--- |
| **Proxygen + FBThrift** | **57 MB** | vcpkg + folly + wangle + fizz + OpenSSL + Thrift | 9.5 MB | **已删除**：构建极重，HTTP/SSE 吞吐反而低于裸 `epoll` |
| **folly::EventBase** | **34 MB** | vcpkg + folly + glog + boost + fmt | 5.5 MB | **不采用**：吞吐略高但引入 34 MB 依赖树，ROI 低 |
| **cppzmq / libzmq** | **879 KB**（静态 `libzmq.a`） | libzmq + 后台 I/O 线程 | ~3–4 MB | **不采用**：RTT 慢 3×、4 KB 吞吐慢 10×，仅无合包 64 B 碎包占优 |
| **裸 `epoll + SO_REUSEPORT + eventfd` + 用户态写缓冲合包** | **31–80 KB**（`miniinfer_server.so` **367 KB**） | **零三方依赖**（仅 `libc`/`libstdc++`） | **2.5 MB** | **最终采用**：延迟最低、合包后吞吐最高、构建秒级无 vcpkg |

---

## 3. 实验一：HTTP/1.1 + SSE 微基准（Proxygen vs Folly vs 裸 epoll）

测试环境：Linux x86_64，4 个 worker 线程，64 并发 HTTP/1.1 Keep-Alive 客户端（`127.0.0.1` TCP）。

| 服务端实现 | 二进制体积 | 常驻内存 (RSS) | JSON QPS (`c=64`) | SSE req/s (`c=64`) |
| :--- | ---: | ---: | ---: | ---: |
| **Proxygen** (4 threads) | 57 MB | 9.5 MB | 174k–183k | 154k |
| **folly::EventBase** (4 threads) | 34 MB | 5.5 MB | 243k–249k | — |
| **裸 `epoll + SO_REUSEPORT`** (4 workers, 同线程回包) | 35 KB | 2.5 MB | 196k–233k | **185k** |
| **生产 `HttpServer`**（[http_server.h](file:///home/lzy/MiniInfer/csrc/server/http_server.h)，跨线程 `req_queue_` → engine → `eventfd` 闭环，32,000 请求） | 80 KB (`367 KB .so`) | 2.5 MB | **169,704**（P50 302 µs / P99 774 µs，0 失败） | — |

**结论**：对于 LLM 推理（单卡吞吐通常在几十～几百 req/s、数千 tok/s），裸 `epoll` 已有 **3 个数量级**的网络余量，同时彻底摆脱 Meta/vcpkg 构建链。

---

## 4. 实验二：跨进程 IPC 基准（cppzmq vs 裸 epoll vs 裸 epoll 用户态写缓冲合包）

测试方式：`fork()` 双进程真实跨进程 IPC，对比 `cppzmq 4.10.0 / libzmq 4.3.5`（`ZMQ_PAIR`，最低开销模式）与裸 `epoll`（显式 4 字节长度前缀分帧），覆盖 **Unix Domain Socket** 与 **`127.0.0.1` TCP (`TCP_NODELAY`)**。

### 4.1 Ping-Pong RTT 延迟（20,000 次往返）

| 传输方式 | 载荷 | 方案 | P50 (µs) | P99 (µs) | P99.9 (µs) | 往返/秒 | 对比 |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **Unix Socket** | 64 B | **裸 epoll** | **29.11** | **88.64** | **191.31** | **30,440** | **快 3.27×** |
| | 64 B | cppzmq (`ipc://`) | 95.32 | 276.70 | 582.95 | 9,193 | 1.00× |
| **Unix Socket** | 4 KB | **裸 epoll** | **31.15** | **88.61** | **190.94** | **28,815** | **快 3.41×** |
| | 4 KB | cppzmq (`ipc://`) | 106.33 | 245.38 | 475.52 | 8,556 | 1.00× |
| **TCP 127.0.0.1** | 64 B | **裸 epoll** | **39.71** | **103.47** | **217.47** | **22,750** | **快 3.09×** |
| | 64 B | cppzmq (`tcp://`) | 122.72 | 292.23 | 520.45 | 7,321 | 1.00× |
| **TCP 127.0.0.1** | 4 KB | **裸 epoll** | **40.07** | **118.73** | **291.91** | **21,931** | **快 2.73×** |
| | 4 KB | cppzmq (`tcp://`) | 109.45 | 283.71 | 462.71 | 8,191 | 1.00× |

### 4.2 单向流水线吞吐（连续发送 + 末尾 ACK）

| 传输方式 | 载荷 | 裸 epoll（逐包 `send`） | cppzmq（后台合包） | **裸 epoll + 64 KB 用户态写缓冲合包** | 合包 epoll vs cppzmq |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Unix Socket** | 64 B (200k) | 2.00M msg/s (122 MB/s) | 5.76M msg/s (351 MB/s) | **45.23M msg/s (2,761 MB/s)** | **快 7.86×** |
| **Unix Socket** | 4 KB (100k) | 1.18M msg/s (4,602 MB/s) | 0.12M msg/s (457 MB/s) | **1.78M msg/s (6,946 MB/s)** | **快 15.2×** |
| **TCP 127.0.0.1** | 64 B (200k) | 0.41M msg/s (25 MB/s) | 5.67M msg/s (346 MB/s) | **62.96M msg/s (3,843 MB/s)** | **快 11.1×** |
| **TCP 127.0.0.1** | 4 KB (100k) | 0.33M msg/s (1,287 MB/s) | 0.24M msg/s (919 MB/s) | **2.26M msg/s (8,838 MB/s)** | **快 9.61×** |

**关键洞察**：
- `cppzmq` 的 RTT 慢 3× 是因为每半程多经过两次 `ypipe + eventfd` 跨线程唤醒（业务线程 ↔ ZMQ I/O 线程）；
- 裸 `epoll` 加上 **用户态写缓冲合包** 后，64 B TCP 吞吐提升 **152.6×**（0.41M → 62.96M msg/s），反超 `cppzmq` **11.1×**，同时保留了 3× 的 RTT 延迟优势。

---

## 5. 实验三：真实 GPU 端到端 HTTP/SSE 压测（MiniInfer vs vLLM 0.31.0）

### 5.1 测试配置
- **GPU / 模型**：NVIDIA GeForce RTX 4060 Laptop GPU (8 GiB)，`Qwen3-0.6B` (`float16`)
- **网络与协议**：`127.0.0.1` TCP，HTTP/1.1 Keep-Alive + `Transfer-Encoding: chunked` SSE，`POST /v1/completions`
- **对齐参数**：`max_num_seqs=64`、`max_context_len=1024`、`gpu_memory_utilization=0.80`、关闭 Prefix Cache、`max_tokens=128`、`temperature=0.0`、`ignore_eos=true`（先预热 8 条）
- **MiniInfer 栈**：`OpenAIServer` + `epoll + SO_REUSEPORT` C++ `HttpServer`（含 `drain_outbox_` 16 KB 用户态写缓冲合包）+ C++ `StreamDetokenizer` + C++20 `Scheduler` + `CppControlPlane` ZOS (`overlap_depth=1`) + Decode CUDA Graph
- **vLLM 栈**：`vllm serve` (0.31.0, FastAPI/Uvicorn + Async EngineCore + `torch.compile` / Piecewise+Full CUDA Graph)

### 5.2 同温同频背靠背对比（加入用户态写缓冲合包后）

| 并发 (请求数) | 引擎 | Output tok/s | 对比 | TTFT P50 / P99 (ms) | ITL P50 / P99 (ms) | E2E P50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **c=1** (4 req) | **MiniInfer** | **130.5** | **+11.3%** | 33.96 / 34.52 | **6.11 / 9.96** | **981.9** |
| | vLLM 0.31.0 | 117.2 | 1.00× | **18.25 / 19.33** | 7.55 / 11.50 | 1,114.9 |
| **c=16** (32 req) | **MiniInfer** | **1,658.8** | **+8.0%** | 78.07 / 82.37 | 10.14 / **12.26** | **1,235.2** |
| | vLLM 0.31.0 | 1,535.9 | 1.00× | **77.99 / 80.30** | **8.88** / 13.30 | 1,401.4 |
| **c=64** (64 req) | **MiniInfer** | **4,235.2** | **+22.3%** | **196.99 / 249.46** | **13.25 / 17.94** | **1,915.3** |
| | vLLM 0.31.0 | 3,462.0 | 1.00× | 310.57 / 310.92 | 16.28 / 22.22 | 2,349.2 |

> 注：笔记本 GPU 存在动态功耗/温度墙波动；冷机状态下同组测试 MiniInfer 可达 **5,045.2 tok/s**（vs vLLM **4,410.4 tok/s**，+14.4%），背靠背热机状态下 MiniInfer 在 c=64 领先 **+22.3%**。

- **启动时间与 Host 内存**：MiniInfer **~8 s** 启动、RSS **1.98 GiB**；vLLM 0.31.0 **52 s** 启动、RSS **3.42 GiB**（API + EngineCore 合计，MiniInfer 省 **42% 内存**、启动快 **6.5×**）。

---

## 6. 最终实现与代码位置

- **C++20 `epoll + SO_REUSEPORT + eventfd` + 用户态写缓冲合包**：[http_server.h](file:///home/lzy/MiniInfer/csrc/server/http_server.h)（`buffer_write_` + `drain_outbox_` 按连接合并多 chunk / `[DONE]` 帧为单次 `::send()`，超过 `kCoalesceFlushBytes = 16 KB` 即时流式刷出）
- **Python 绑定与真实引擎适配**：[python_module.cpp](file:///home/lzy/MiniInfer/csrc/server/bindings/python_module.cpp)、[cpp_http_server.py](file:///home/lzy/MiniInfer/miniinfer/server/cpp_http_server.py)
- **单元测试**：[test_http_server.cpp](file:///home/lzy/MiniInfer/csrc/server/tests/test_http_server.cpp)（6/6 ASAN+UBSAN）、[test_frontend.cpp](file:///home/lzy/MiniInfer/csrc/frontend/tests/test_frontend.cpp)（5/5 ASAN+UBSAN）、[test_cpp_tokenizer_and_server.py](file:///home/lzy/MiniInfer/tests/csrc/test_cpp_tokenizer_and_server.py)（2/2）
