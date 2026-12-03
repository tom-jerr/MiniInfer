// One physical pool of LCM parent blocks shared by every cache group (full KV,
// sliding window, recurrent state). A parent is bound to one group while any of
// its child slots is occupied; when the last child is released the parent
// returns to the global free list, so capacity floats between groups with no
// page moves. Parent 0 is reserved as the kernel null page.
//
// CacheBlockRef is the only owner handle: the last copy to die gives the slot
// back. Single-threaded by design (plain counters, no atomics).
#pragma once
#include <cstdint>
#include <deque>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "util.h"

namespace miniinfer {

struct BlockLocation {
  int32_t lcm_block_id{0};
  int32_t slot{0};
  bool operator==(const BlockLocation&) const = default;
};

class BlockPool;

namespace detail {
struct BlockControl {
  BlockPool* pool;
  BlockLocation loc;
  uint32_t count{1};
};
}  // namespace detail

/**
 * @brief 管理 slot 生命周期的句柄
 */
class CacheBlockRef {
 public:
  CacheBlockRef() noexcept = default;
  CacheBlockRef(const CacheBlockRef& o) noexcept : c_(o.c_) {
    if (c_)
      ++c_->count;
  }
  CacheBlockRef(CacheBlockRef&& o) noexcept : c_(std::exchange(o.c_, nullptr)) {}
  CacheBlockRef& operator=(CacheBlockRef o) noexcept {
    std::swap(c_, o.c_);
    return *this;
  }
  ~CacheBlockRef() noexcept { reset(); }

  explicit operator bool() const noexcept { return c_ != nullptr; }
  BlockLocation location() const noexcept {
    MI_FATAL(c_, "empty ref");
    return c_->loc;
  }
  uint32_t use_count() const noexcept { return c_ ? c_->count : 0; }
  bool unique() const noexcept { return use_count() == 1; }
  bool same_block(const CacheBlockRef& o) const noexcept { return c_ == o.c_; }
  inline void reset() noexcept;

 private:
  friend class BlockPool;
  explicit CacheBlockRef(detail::BlockControl* c) noexcept : c_(c) {}
  detail::BlockControl* c_{nullptr};
};

/**
 * @brief 管理 parent block 和 block 内部 slot
 * num_lcm_blocks：parent block 的总数。
 * slots_per_group[g]：缓存组 g 的每个 parent 能切出多少个 slot，也叫该组的 packing 数。
 */
class BlockPool {
 public:
  BlockPool(int32_t num_lcm_blocks, std::vector<int32_t> slots_per_group)
      : parents_(num_lcm_blocks + 1), groups_(slots_per_group.size()) {
    Require(num_lcm_blocks > 0, "num_lcm_blocks must be > 0");
    for (size_t g = 0; g < groups_.size(); ++g) {
      Require(slots_per_group[g] > 0, "slots_per_group must be > 0");
      groups_[g].packing = slots_per_group[g];
    }
    for (int32_t id = 1; id <= num_lcm_blocks; ++id) free_parents_.push_back(id);
  }
  BlockPool(const BlockPool&) = delete;
  BlockPool& operator=(const BlockPool&) = delete;
  ~BlockPool() { MI_FATAL(NumOccupiedSlots() == 0, "BlockPool destroyed with live refs"); }

  int32_t NumLcmBlocks() const noexcept { return static_cast<int32_t>(parents_.size()) - 1; }
  int32_t NumEmptyLcmBlocks() const noexcept { return static_cast<int32_t>(free_parents_.size()); }
  size_t NumGroups() const noexcept { return groups_.size(); }

  // Slots a group could still take: holes in its bound parents + whole empty parents.
  int64_t Available(uint32_t g) const {
    const Group& gr = group(g);
    return static_cast<int64_t>(gr.free_slots) + static_cast<int64_t>(free_parents_.size()) * gr.packing;
  }
  int64_t FreeHoles(uint32_t g) const { return static_cast<int64_t>(group(g).free_slots); }

  int32_t NumOccupiedSlots() const noexcept {
    int32_t n = 0;
    for (const Parent& p : parents_) n += p.occupied;
    return n;
  }
  int32_t Occupied(int32_t lcm_block_id) const { return parent(lcm_block_id).occupied; }
  std::optional<uint32_t> BoundGroup(int32_t lcm_block_id) const { return parent(lcm_block_id).bound; }
  int32_t Packing(uint32_t g) const { return group(g).packing; }

  // All-or-nothing: returns {} (and changes nothing) when n slots do not fit.
  std::vector<CacheBlockRef> Acquire(uint32_t g, int32_t n) {
    std::vector<CacheBlockRef> out;
    if (n <= 0 || Available(g) < n)
      return out;
    out.reserve(n);
    for (int32_t i = 0; i < n; ++i) out.push_back(takeOne(g));
    return out;
  }

 private:
  friend class CacheBlockRef;
  struct Parent {
    std::optional<uint32_t> bound;  // 绑定的缓存组。parent 一旦绑定，只能给该组使用；占用降到零时才解绑
    std::vector<bool> occ;  // 每个 slot 是否已占用。
    int32_t occupied{0};    // 当前已占用的 slot 数。
  };
  struct Group {
    int32_t packing{0};     // 每个 parent 中有多少 slot
    int64_t free_slots{0};  // 已绑定给该组的 parent 中，空闲 slot 的总数
    // Bound parents that still have a hole, fullest first: packs groups densely
    // so whole parents empty out (and become reusable by other groups).
    std::set<std::pair<int32_t, int32_t>> open;  // (-occupied, id)
  };

  Group& group(uint32_t g) {
    MI_FATAL(g < groups_.size(), "bad group id");
    return groups_[g];
  }
  const Group& group(uint32_t g) const {
    MI_FATAL(g < groups_.size(), "bad group id");
    return groups_[g];
  }
  Parent& parent(int32_t id) {
    MI_FATAL(id > 0 && id < static_cast<int32_t>(parents_.size()), "bad parent id");
    return parents_[id];
  }
  const Parent& parent(int32_t id) const {
    MI_FATAL(id > 0 && id < static_cast<int32_t>(parents_.size()), "bad parent id");
    return parents_[id];
  }

  CacheBlockRef takeOne(uint32_t g) {
    Group& gr = group(g);
    int32_t id;
    if (!gr.open.empty()) {
      id = gr.open.begin()->second;
      gr.open.erase(gr.open.begin());
    } else {
      MI_FATAL(!free_parents_.empty(), "Available() lied");
      id = free_parents_.front();
      free_parents_.pop_front();
      Parent& p = parent(id);
      p.bound = g;
      p.occ.assign(gr.packing, false);
      gr.free_slots += gr.packing;
    }
    Parent& p = parent(id);
    int32_t slot = 0;
    while (p.occ[slot]) ++slot;
    p.occ[slot] = true;
    ++p.occupied;
    --gr.free_slots;
    if (p.occupied < gr.packing)
      gr.open.insert({-p.occupied, id});
    return CacheBlockRef(new detail::BlockControl{this, BlockLocation{id, slot}});
  }

  void release(BlockLocation loc) noexcept {
    Parent& p = parent(loc.lcm_block_id);
    MI_FATAL(p.bound && loc.slot >= 0 && loc.slot < static_cast<int32_t>(p.occ.size()) && p.occ[loc.slot],
             "release of a slot that is not occupied");
    Group& gr = groups_[*p.bound];
    if (p.occupied < gr.packing)
      gr.open.erase({-p.occupied, loc.lcm_block_id});
    p.occ[loc.slot] = false;
    --p.occupied;
    ++gr.free_slots;
    if (p.occupied == 0) {
      gr.free_slots -= gr.packing;
      p.bound.reset();
      p.occ.clear();
      free_parents_.push_back(loc.lcm_block_id);
    } else {
      gr.open.insert({-p.occupied, loc.lcm_block_id});
    }
  }

  std::vector<Parent> parents_;
  std::vector<Group> groups_;
  std::deque<int32_t> free_parents_;
};

inline void CacheBlockRef::reset() noexcept {
  if (!c_)
    return;
  if (--c_->count == 0) {
    c_->pool->release(c_->loc);
    delete c_;
  }
  c_ = nullptr;
}

}  // namespace miniinfer
