// Type-State FSM for requests (TokenSpeed pattern):
// Resources (ReqPoolIndex, BlockTables, prefix hashes, results_in_flight) live ONLY inside
// page-holding states (`HoldsForwardResources`). Transitioning to Retracted or Finished
// physically destroys the bundle, so leaking a slot or block table is impossible at compile time.
#pragma once
#include <concepts>
#include <cstdint>
#include <deque>
#include <utility>
#include <variant>
#include <vector>

#include "cache/coordinator.h"
#include "util.h"

namespace miniinfer::fsm {

class ReqPoolAllocator;

// 1-based move-only RAII request-pool slot (slot 0 reserved for padding/dummy).
class ReqPoolIndex {
 public:
  ReqPoolIndex() noexcept = default;
  ReqPoolIndex(const ReqPoolIndex&) = delete;
  ReqPoolIndex& operator=(const ReqPoolIndex&) = delete;
  ReqPoolIndex(ReqPoolIndex&& o) noexcept
      : alloc_(std::exchange(o.alloc_, nullptr)), slot_(std::exchange(o.slot_, 0)) {}
  ReqPoolIndex& operator=(ReqPoolIndex&& o) noexcept {
    if (this != &o) {
      reset();
      alloc_ = std::exchange(o.alloc_, nullptr);
      slot_ = std::exchange(o.slot_, 0);
    }
    return *this;
  }
  ~ReqPoolIndex() noexcept { reset(); }

  bool valid() const noexcept { return slot_ > 0; }
  int32_t slot() const noexcept { return slot_; }
  inline void reset() noexcept;

 private:
  friend class ReqPoolAllocator;
  ReqPoolIndex(ReqPoolAllocator* a, int32_t s) noexcept : alloc_(a), slot_(s) {}
  ReqPoolAllocator* alloc_{nullptr};
  int32_t slot_{0};
};

class ReqPoolAllocator {
 public:
  explicit ReqPoolAllocator(int32_t capacity) : capacity_(capacity) {
    Require(capacity > 0, "req pool capacity must be > 0");
    for (int32_t i = 1; i <= capacity; ++i) free_.push_back(i);
  }
  ReqPoolAllocator(const ReqPoolAllocator&) = delete;
  ReqPoolAllocator& operator=(const ReqPoolAllocator&) = delete;
  ~ReqPoolAllocator() { MI_FATAL(static_cast<int32_t>(free_.size()) == capacity_, "ReqPoolAllocator leaked slots"); }

  int32_t Available() const noexcept { return static_cast<int32_t>(free_.size()); }
  int32_t Capacity() const noexcept { return capacity_; }

  std::optional<ReqPoolIndex> Acquire() {
    if (free_.empty())
      return std::nullopt;
    int32_t s = free_.front();
    free_.pop_front();
    return ReqPoolIndex(this, s);
  }

 private:
  friend class ReqPoolIndex;
  void release(int32_t s) noexcept {
    MI_FATAL(s > 0 && s <= capacity_, "invalid req pool slot");
    free_.push_back(s);
  }
  int32_t capacity_;
  std::deque<int32_t> free_;
};

inline void ReqPoolIndex::reset() noexcept {
  if (alloc_ && slot_ > 0)
    alloc_->release(slot_);
  alloc_ = nullptr;
  slot_ = 0;
}

struct TokenWindow {
  int32_t begin{0};   // first newly computed token in this chunk
  int32_t size{0};    // newly computed tokens in this chunk
  int32_t replay{0};  // SWA bounded-replay prefix re-fed ahead of `begin` (not counted as progress)
};

// Move-only resource bundle owned exclusively by active page-holding states.
struct ForwardResources {
  ReqPoolIndex req_pool_index;  // 该请求使用的请求槽
  std::vector<BlockTable> block_tables;
  std::vector<uint64_t> prefix_hashes;  // 请求完整前缀页的哈希
  int32_t published_pages{0};           // 已发布到 PrefixCacheIndex 的前缀页水位线
  uint64_t access_epoch{0};
  int32_t results_in_flight{0};
  int32_t speculative_tokens{0};             // 尚未落地到 req.tokens 的在途 decode 推测 token 数
  bool finishing{false};                     // 上一步已结束但仍有在途推测 forward，延迟释放物理块
  int32_t admitted_remaining_new_tokens{0};  // budget open at admission (for ReserveCoversGeneration)
  int32_t prepaid_headroom{0};

  ForwardResources() = default;
  ForwardResources(const ForwardResources&) = delete;
  ForwardResources& operator=(const ForwardResources&) = delete;
  ForwardResources(ForwardResources&&) noexcept = default;
  ForwardResources& operator=(ForwardResources&&) noexcept = default;

  void TrackForward() noexcept { ++results_in_flight; }
  void LandForward() noexcept {
    MI_FATAL(results_in_flight > 0, "forward result landed with none in flight");
    --results_in_flight;
  }
  bool ReserveCoversGeneration() const noexcept { return prepaid_headroom >= admitted_remaining_new_tokens; }
};

template <typename S>
concept HoldsForwardResources = requires(S& s) {
  { s.resources } -> std::same_as<ForwardResources&>;
};

struct Submitted {};

struct Prefilling {
  ForwardResources resources;
  TokenWindow window;
};

struct PrefillDone {
  ForwardResources resources;
  TokenWindow window;
};

struct Decoding {
  ForwardResources resources;
};

struct Retracted {
  int64_t retraction_epoch{0};  // 撤回顺序，可用于决定谁先重新接纳
  bool resumes_generation{false};  // 该请求之前是否已经生成过 token。重新接纳时，已经开始生成的请求可以被优先恢复。
};

struct Finished {};

using State = std::variant<Submitted, Prefilling, PrefillDone, Decoding, Retracted, Finished>;

inline ForwardResources* ResourcesOf(State& s) noexcept {
  return std::visit(
      [](auto& st) -> ForwardResources* {
        if constexpr (HoldsForwardResources<std::decay_t<decltype(st)>>)
          return &st.resources;
        else
          return nullptr;
      },
      s);
}

inline const ForwardResources* ResourcesOf(const State& s) noexcept {
  return std::visit(
      [](const auto& st) -> const ForwardResources* {
        if constexpr (HoldsForwardResources<std::decay_t<decltype(st)>>)
          return &st.resources;
        else
          return nullptr;
      },
      s);
}

}  // namespace miniinfer::fsm
