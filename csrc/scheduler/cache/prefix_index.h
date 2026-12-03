// Flat content-addressed prefix index (no radix tree), bucketed per namespace.
//
// Eviction policy lives on the namespace, not on each block:
//   - changing a session's tier / value / retention is O(1) (one NamespaceMeta);
//   - a victim is the lowest-ranked namespace, and it is drained from its own LRU
//     tail, so a dead session empties as a unit instead of being nibbled.
// A block is evictable only when the cache is its sole owner (ref.unique()):
// requests and in-flight transfers hold their own CacheBlockRef.
#pragma once
#include <cstdint>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

#include "cache/block_pool.h"

namespace miniinfer {

/**
 * @brief 一条缓存记录的身份
 */
struct CacheKey {
  uint64_t ns{0};  // namespace (cache_salt hash); 0 = public
  uint32_t group{0};
  uint64_t hash{0};    // chained prefix hash of the page
  uint32_t offset{0};  // sub-page offset when block_granularity < prefix_granularity
  bool operator==(const CacheKey&) const = default;
};

struct CacheKeyHash {
  size_t operator()(const CacheKey& k) const noexcept {
    uint64_t h = k.hash ^ (k.ns * 0x9e3779b97f4a7c15ULL);
    h ^= (static_cast<uint64_t>(k.group) << 32 | k.offset) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return static_cast<size_t>(h);
  }
};

// 0 = Expired/Superseded (evicted first), 1 = Suspended, 2 = ActiveWaiting, 3 = ActiveHot.
struct NamespaceMeta {
  uint8_t tier{1};
  uint8_t lossy_depth{0};      // 0 = exact; a repos product is source + 1
  float keep_value{0.0f};      // larger = keep longer
  int64_t retain_until_ns{0};  // soft TTL: past it, ActiveWaiting is treated as Suspended

  uint8_t effective_tier(int64_t now_ns) const noexcept {
    return (tier == 2 && retain_until_ns > 0 && now_ns >= retain_until_ns) ? 1 : tier;
  }
};

/**
 * @brief 前缀缓存索引
 *
 * BlockPool::Acquire
        │
        └── CacheBlockRef
                │
                ├── PrefixCacheIndex::Register：索引复制并持有引用
                ├── PrefixCacheIndex::Find：调用者获得一个引用副本
                └── PrefixCacheIndex::EvictOne：删除索引自己的引用
                            │
                            └── 仅当引用计数归零时，slot 才归还 BlockPool
 */
class PrefixCacheIndex {
 public:
  // Publishes `ref`; the index takes its own reference. Returns false if the key exists.
  bool Register(const CacheKey& key, const CacheBlockRef& ref, uint64_t epoch) {
    if (by_key_.count(key))
      return false;
    Bucket& b = buckets_[key.ns];
    b.lru.push_front(Entry{key, ref, epoch});
    by_key_.emplace(key, Slot{&b, b.lru.begin()});
    return true;
  }

  // Lookup that also refreshes recency.
  std::optional<CacheBlockRef> Find(const CacheKey& key, uint64_t epoch) {
    auto it = by_key_.find(key);
    if (it == by_key_.end())
      return std::nullopt;
    Bucket& b = *it->second.bucket;
    it->second.it->epoch = epoch;
    b.lru.splice(b.lru.begin(), b.lru, it->second.it);
    return it->second.it->ref;
  }
  bool Contains(const CacheKey& key) const { return by_key_.count(key) != 0; }
  size_t Size() const noexcept { return by_key_.size(); }

  void SetMeta(uint64_t ns, const NamespaceMeta& m) { meta_[ns] = m; }
  NamespaceMeta Meta(uint64_t ns) const {
    auto it = meta_.find(ns);
    return it == meta_.end() ? NamespaceMeta{} : it->second;
  }

  // Evicts one cache-only block from the lowest-ranked namespace. Returns false when
  // every cached block is also held by a request or a transfer.
  // `group` restricts the victim to one cache group (admission frees the group it needs).
  bool EvictOne(int64_t now_ns, std::optional<uint32_t> group = std::nullopt) {
    Bucket* best = nullptr;
    std::list<Entry>::iterator best_it;
    uint64_t best_ns = 0;
    std::tuple<uint8_t, float, uint64_t> best_rank{};
    for (auto& [ns, b] : buckets_) {
      auto it = lruEvictable(b, group);
      if (it == b.lru.end())
        continue;
      const NamespaceMeta m = Meta(ns);
      std::tuple<uint8_t, float, uint64_t> rank{m.effective_tier(now_ns), m.keep_value, it->epoch};
      if (!best || rank < best_rank) {
        best = &b;
        best_it = it;
        best_ns = ns;
        best_rank = rank;
      }
    }
    if (!best)
      return false;
    by_key_.erase(best_it->key);
    best->lru.erase(best_it);  // drops the index's ref; the pool slot frees if it was the last
    if (best->lru.empty()) {
      buckets_.erase(best_ns);
    }
    return true;
  }

  int32_t Evict(int32_t n, int64_t now_ns, std::optional<uint32_t> group = std::nullopt) {
    int32_t done = 0;
    while (done < n && EvictOne(now_ns, group)) ++done;
    return done;
  }

  // Cache-only blocks of a group: the most admission could free by evicting. O(entries):
  // for admission decisions under pressure, never per-step accounting.
  int64_t EvictableCount(uint32_t group) const {
    int64_t n = 0;
    for (const auto& [ns, b] : buckets_)
      for (const Entry& e : b.lru) n += (e.key.group == group && e.ref.unique());
    return n;
  }

 private:
  struct Entry {
    CacheKey key;
    CacheBlockRef ref;
    uint64_t epoch;
  };
  struct Bucket {
    std::list<Entry> lru;
  };  // front = most recent
  struct Slot {
    Bucket* bucket;
    std::list<Entry>::iterator it;
  };

  static std::list<Entry>::iterator lruEvictable(Bucket& b, std::optional<uint32_t> group) {
    for (auto it = b.lru.end(); it != b.lru.begin();) {
      --it;
      if (it->ref.unique() && (!group || it->key.group == *group))
        return it;
    }
    return b.lru.end();
  }

  std::unordered_map<uint64_t, Bucket> buckets_;             // 每个 ns 对应一个 LRU 链表。
  std::unordered_map<CacheKey, Slot, CacheKeyHash> by_key_;  // 从完整的 CacheKey 快速查到对应的 LRU 条目
  std::unordered_map<uint64_t, NamespaceMeta> meta_;         // 从 ns 查到该命名空间的淘汰元数据
};

}  // namespace miniinfer
