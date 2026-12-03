// Cache coordinator: the scheduler's sole entry into physical blocks and prefix reuse.
// Unifies Full KV, Sliding Window (cacheable or bounded-replay), and Mamba/GDN State
// over one shared LCM BlockPool and one namespace-bucketed PrefixCacheIndex.
//
// Vocabulary rule: only `prefix_granularity` and per-group `block_granularity` exist here
// (never `page_size`).
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "cache/block_pool.h"
#include "cache/prefix_index.h"
#include "util.h"

namespace miniinfer {

enum class AttnKind : uint8_t { kFull = 0, kSlidingWindow = 1, kMambaState = 2 };

struct CacheGroupConfig {
  AttnKind kind{AttnKind::kFull};
  int32_t block_granularity{16};     // tokens per block-table slot; divides prefix_granularity
  int32_t sliding_window_tokens{0};  // required > 0 iff kSlidingWindow
  int32_t slots_per_parent{1};       // 每个共享 parent block 能容纳该组多少个 slot
  bool replayable{false};            // only valid for kSlidingWindow (bounded replay, no prefix cache)
};

// Immutable copy-on-write snapshot of a BlockTable's 1-based physical block IDs.
struct SharedBlockIds {
  std::shared_ptr<const std::vector<int32_t>> storage;

  int32_t operator[](size_t i) const noexcept { return (*storage)[i]; }
  size_t size() const noexcept { return storage ? storage->size() : 0; }
  bool empty() const noexcept { return size() == 0; }
  const int32_t* data() const noexcept { return storage ? storage->data() : nullptr; }
  const int32_t* begin() const noexcept { return data(); }
  const int32_t* end() const noexcept { return data() + size(); }
  bool operator==(const std::vector<int32_t>& rhs) const noexcept { return storage ? (*storage == rhs) : rhs.empty(); }
};

// Absolute-indexed per-request slot table. Expired SWA/Mamba slots are punched to empty refs (0)
// without shifting later slots, preserving token-position identity.
struct BlockTable {
  std::vector<CacheBlockRef> slots;
  int32_t reclaimed_prefix_blocks{0};
  int32_t available_tokens{0};                         // pre-reserved token headroom inside already-allocated tail
  std::shared_ptr<std::vector<int32_t>> exported_ids;  // incremental COW mirror of slots' packed IDs

  int32_t NumSlots() const noexcept { return static_cast<int32_t>(slots.size()); }
  int32_t LiveBlocks() const noexcept {
    int32_t n = 0;
    for (const auto& r : slots) n += static_cast<bool>(r);
    return n;
  }

  std::vector<int32_t>& MutableExportedIds() {
    if (!exported_ids) {
      exported_ids = std::make_shared<std::vector<int32_t>>();
    } else if (exported_ids.use_count() > 1) {
      exported_ids = std::make_shared<std::vector<int32_t>>(*exported_ids);
    }
    return *exported_ids;
  }

  SharedBlockIds SnapshotIds() const noexcept {
    static const auto kEmpty = std::make_shared<const std::vector<int32_t>>();
    return SharedBlockIds{exported_ids ? std::shared_ptr<const std::vector<int32_t>>(exported_ids) : kEmpty};
  }
};

// Chained 64-bit SplitMix64 prefix hasher seeded by namespace_id.
// shortcut: fast non-cryptographic 64-bit chain for single-node; upgrade to SHA-256 when L3
// cross-host sharing lands.
inline uint64_t SplitMix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t HashPrefixBlock(uint64_t prev_hash, uint64_t ns, std::span<const int32_t> tokens) noexcept {
  uint64_t h = SplitMix64(prev_hash ^ SplitMix64(ns + 0x243f6a8885a308d3ULL));
  for (int32_t t : tokens) {
    h = SplitMix64(h ^ static_cast<uint64_t>(static_cast<uint32_t>(t)));
  }
  return h;
}

inline std::vector<uint64_t> HashFullPrefixBlocks(uint64_t ns, std::span<const int32_t> tokens,
                                                  int32_t prefix_granularity) {
  const int32_t num_blocks = static_cast<int32_t>(tokens.size()) / prefix_granularity;
  std::vector<uint64_t> out;
  out.reserve(num_blocks);
  uint64_t h = 0;
  for (int32_t i = 0; i < num_blocks; ++i) {
    h = HashPrefixBlock(h, ns, tokens.subspan(i * prefix_granularity, prefix_granularity));
    out.push_back(h);
  }
  return out;
}

/**
 * @brief 它描述某个请求在某个缓存组里的需求
 */
struct GroupDemand {
  int32_t token_end{0};          // absolute token extent to cover
  int32_t reserve_tokens{0};     // extra decode/headroom tokens beyond token_end
  int32_t sparse_start_tok{-1};  // >= 0: materialize only from this token (null holes below)
};

struct ProbeResult {
  int32_t hit_tokens{0};
  std::vector<uint64_t> hashes;
};

struct RepositionOp {
  uint32_t group_id{0};
  std::vector<CacheBlockRef> src_refs;  // held until ForwardThread finishes rotate_kv/copy_state_rows
  std::vector<CacheBlockRef> dst_refs;
  std::vector<int32_t> old_positions;
  bool is_state_group{false};
};

struct AdmitOutcome {
  std::vector<std::vector<int32_t>> fresh_block_ids;  // per group, newly allocated IDs to zero
};

/**
 * @brief 缓存协调器
 * 请求到达
    └─ ProbePrefix：查找可复用的完整前缀
       └─ Admit：命中块复用，其余块从 BlockPool 分配
            └─ 计算完成后 Publish：把完整前缀登记到索引

 *  decode 继续增长
    └─ ReclaimExpired：释放请求对过期 SWA/Mamba slot 的引用

 *  需要重排或压缩上下文
    └─ BuildReposition：准备源、目标引用和位置映射
        └─ 执行线程完成实际数据复制
 */
class CacheCoordinator {
 public:
  CacheCoordinator(int32_t prefix_granularity, int32_t num_lcm_blocks, std::vector<CacheGroupConfig> groups)
      : prefix_granularity_(prefix_granularity),
        groups_(std::move(groups)),
        pool_(num_lcm_blocks, extractPackings(groups_)) {
    Require(prefix_granularity_ > 0, "prefix_granularity must be > 0");
    Require(!groups_.empty(), "at least one cache group is required");
    for (size_t i = 0; i < groups_.size(); ++i) {
      const auto& g = groups_[i];
      Require(g.block_granularity > 0 && prefix_granularity_ % g.block_granularity == 0,
              "block_granularity must divide prefix_granularity");
      if (g.kind == AttnKind::kSlidingWindow) {
        Require(g.sliding_window_tokens > 0, "SWA group requires sliding_window_tokens > 0");
      } else {
        Require(!g.replayable, "only SWA groups can be replayable");
      }
      if (g.replayable) {
        replay_window_tokens_ = std::max(replay_window_tokens_, g.sliding_window_tokens);
      }
    }
    // Match prefix-closed groups first, then non-closed (SWA/Mamba); replayable groups are
    // excluded.
    for (uint32_t i = 0; i < groups_.size(); ++i)
      if (!groups_[i].replayable && groups_[i].kind == AttnKind::kFull)
        match_order_.push_back(i);
    for (uint32_t i = 0; i < groups_.size(); ++i)
      if (!groups_[i].replayable && groups_[i].kind != AttnKind::kFull)
        match_order_.push_back(i);
  }

  int32_t PrefixGranularity() const noexcept { return prefix_granularity_; }
  int32_t ReplayWindowTokens() const noexcept { return replay_window_tokens_; }
  int32_t ReplayTokens(int32_t hit_tokens) const noexcept { return std::min(replay_window_tokens_, hit_tokens); }
  size_t NumGroups() const noexcept { return groups_.size(); }
  const CacheGroupConfig& Group(uint32_t g) const { return groups_[g]; }
  const BlockPool& Pool() const noexcept { return pool_; }
  PrefixCacheIndex& Index() noexcept { return index_; }
  const PrefixCacheIndex& Index() const noexcept { return index_; }
  uint64_t NextEpoch() noexcept { return ++epoch_; }

  void SetNamespaceMeta(uint64_t ns, const NamespaceMeta& meta) { index_.SetMeta(ns, meta); }
  NamespaceMeta GetNamespaceMeta(uint64_t ns) const { return index_.Meta(ns); }

  // Number of expired leading slots for a group at `num_computed_tokens`.
  int32_t ExpiredBlocksAt(uint32_t g, int32_t num_computed_tokens) const noexcept {
    const auto& cfg = groups_[g];
    if (cfg.kind == AttnKind::kFull)
      return 0;
    const int32_t window =
        (cfg.kind == AttnKind::kSlidingWindow) ? cfg.sliding_window_tokens : 2 * cfg.block_granularity;
    const int32_t skipped = num_computed_tokens - window + 1;
    return skipped <= 0 ? 0 : skipped / cfg.block_granularity;
  }

  // Punches expired leading slots to null holes (0); cached copies remain in PrefixCacheIndex.
  void ReclaimExpired(std::vector<BlockTable>& tables, int32_t num_computed_tokens) const {
    for (uint32_t g = 0; g < groups_.size(); ++g) {
      const int32_t exp = std::min(ExpiredBlocksAt(g, num_computed_tokens), tables[g].NumSlots());
      if (exp <= tables[g].reclaimed_prefix_blocks)
        continue;
      auto& ids = tables[g].MutableExportedIds();
      for (int32_t s = tables[g].reclaimed_prefix_blocks; s < exp; ++s) {
        tables[g].slots[s].reset();
        if (s < static_cast<int32_t>(ids.size()))
          ids[s] = 0;
      }
      tables[g].reclaimed_prefix_blocks = exp;
    }
  }

  // Read-only prefix probe with SweepThenConverge across Full, SWA, and Mamba groups.
  ProbeResult ProbePrefix(uint64_t ns, std::span<const int32_t> tokens, int32_t max_hit_tokens) const {
    ProbeResult res;
    const int32_t capped = std::min<int32_t>(static_cast<int32_t>(tokens.size()), max_hit_tokens);
    res.hashes = HashFullPrefixBlocks(ns, tokens.subspan(0, capped), prefix_granularity_);
    if (res.hashes.empty() || match_order_.empty())
      return res;

    int32_t bound_pages = static_cast<int32_t>(res.hashes.size());
    // Sweep prefix-closed groups first, then converge non-closed groups until fixed point.
    bool changed = true;
    while (changed && bound_pages > 0) {
      changed = false;
      for (uint32_t g : match_order_) {
        const int32_t matched = matchGroup(g, ns, res.hashes, bound_pages);
        if (matched < bound_pages) {
          bound_pages = matched;
          changed = true;
          if (bound_pages == 0)
            break;
        }
      }
    }
    res.hit_tokens = bound_pages * prefix_granularity_;
    return res;
  }

  // Publish newly completed prefix blocks in [start_page, full_pages) (skipping replayable
  // groups).
  void Publish(uint64_t ns, const std::vector<BlockTable>& tables, const std::vector<uint64_t>& hashes,
               int32_t num_computed_tokens, uint64_t access_epoch, int32_t start_page = 0) {
    const int32_t full_pages =
        std::min<int32_t>(static_cast<int32_t>(hashes.size()), num_computed_tokens / prefix_granularity_);
    const int32_t begin_page = std::max<int32_t>(0, start_page);
    if (begin_page >= full_pages)
      return;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
      if (groups_[g].replayable)
        continue;
      const int32_t sub = prefix_granularity_ / groups_[g].block_granularity;
      for (int32_t p = begin_page; p < full_pages; ++p) {
        for (int32_t o = 0; o < sub; ++o) {
          const int32_t slot = p * sub + o;
          if (slot < tables[g].NumSlots() && tables[g].slots[slot]) {
            index_.Register(CacheKey{ns, g, hashes[p], static_cast<uint32_t>(o)}, tables[g].slots[slot], access_epoch);
          }
        }
      }
    }
  }

  // Dry-run admission + commit. Returns std::nullopt with ZERO mutation if capacity cannot be met
  // even after evicting cache-only blocks.
  std::optional<AdmitOutcome> Admit(uint64_t ns, const ProbeResult* first_chunk_probe, std::vector<BlockTable>& tables,
                                    const std::vector<GroupDemand>& demands, uint64_t access_epoch, int64_t now_ns) {
    MI_FATAL(tables.size() == groups_.size() && demands.size() == groups_.size(), "group count mismatch");
    const int32_t hit_pages = first_chunk_probe ? first_chunk_probe->hit_tokens / prefix_granularity_ : 0;

    // 1. Compute exact slot needs per group (without mutating anything).
    struct GroupPlan {
      int32_t target_slots{0};
      int32_t start_slot{0};
      std::vector<std::pair<int32_t, CacheBlockRef>> matched_refs;  // (slot, ref)
      int32_t fresh_needed{0};
    };
    std::vector<GroupPlan> plans(groups_.size());
    std::vector<int32_t> need_per_group(groups_.size(), 0);

    for (uint32_t g = 0; g < groups_.size(); ++g) {
      const auto& cfg = groups_[g];
      const auto& d = demands[g];
      const int32_t bg = cfg.block_granularity;
      const int32_t total_toks = d.token_end + d.reserve_tokens;
      const int32_t target_slots = (total_toks + bg - 1) / bg;
      plans[g].target_slots = target_slots;

      int32_t start_slot = tables[g].NumSlots();
      if (d.sparse_start_tok >= 0) {
        start_slot = std::max(start_slot, d.sparse_start_tok / bg);
      }
      plans[g].start_slot = start_slot;

      // Match cached prefix blocks on first chunk (only for non-replayable groups).
      const int32_t sub = prefix_granularity_ / bg;
      const int32_t hit_slots = (!cfg.replayable && first_chunk_probe) ? hit_pages * sub : 0;
      for (int32_t s = start_slot; s < target_slots; ++s) {
        if (s < hit_slots) {
          const int32_t p = s / sub;
          const uint32_t o = static_cast<uint32_t>(s % sub);
          if (auto ref = index_.Find(CacheKey{ns, g, first_chunk_probe->hashes[p], o}, access_epoch)) {
            plans[g].matched_refs.push_back({s, std::move(*ref)});
            continue;
          }
        }
        ++plans[g].fresh_needed;
      }
      need_per_group[g] = plans[g].fresh_needed;
    }

    // 2. Dry-run fit check: verify current free capacity + evictable blocks can satisfy all groups.
    if (!canFitWithEviction(need_per_group)) {
      return std::nullopt;  // ZERO mutation: matched_refs drop here cleanly
    }

    // 3. Evict jointly across groups so multiple groups never double-count shared empty LCM
    // parents.
    auto jointParentsNeeded = [&]() -> int64_t {
      int64_t parents = 0;
      for (uint32_t g = 0; g < groups_.size(); ++g) {
        const int64_t rem = std::max<int64_t>(0, need_per_group[g] - pool_.FreeHoles(g));
        const int32_t p = pool_.Packing(g);
        parents += (rem + p - 1) / p;
      }
      return parents;
    };
    while (pool_.NumEmptyLcmBlocks() < jointParentsNeeded()) {
      bool evicted = false;
      // First try evicting from a group that still has unmet demand (may open local holes
      // directly).
      for (uint32_t g = 0; g < groups_.size(); ++g) {
        if (need_per_group[g] > pool_.FreeHoles(g) && index_.EvictOne(now_ns, g)) {
          evicted = true;
          break;
        }
      }
      if (!evicted && !index_.EvictOne(now_ns, std::nullopt)) {
        return std::nullopt;  // tables untouched; matched_refs drop cleanly
      }
    }

    // 4. Acquire all fresh blocks atomically before touching `tables`.
    std::vector<std::vector<CacheBlockRef>> acquired(groups_.size());
    for (uint32_t g = 0; g < groups_.size(); ++g) {
      if (need_per_group[g] > 0) {
        acquired[g] = pool_.Acquire(g, need_per_group[g]);
        if (static_cast<int32_t>(acquired[g].size()) != need_per_group[g]) {
          return std::nullopt;  // RAII frees all already-acquired refs cleanly
        }
      }
    }

    // 5. Commit into `tables` (infallible).
    AdmitOutcome out;
    out.fresh_block_ids.resize(groups_.size());
    for (uint32_t g = 0; g < groups_.size(); ++g) {
      const int32_t packing = pool_.Packing(g);
      const bool grows = tables[g].NumSlots() < plans[g].target_slots;
      const bool writes = plans[g].start_slot < plans[g].target_slots;
      if (grows || writes) {
        if (grows) {
          tables[g].slots.resize(plans[g].target_slots);
        }
        auto& ids = tables[g].MutableExportedIds();
        if (static_cast<int32_t>(ids.size()) < tables[g].NumSlots()) {
          ids.resize(tables[g].NumSlots(), 0);
        }
        // Place matched refs first.
        size_t mi = 0;
        size_t ai = 0;
        for (int32_t s = plans[g].start_slot; s < plans[g].target_slots; ++s) {
          if (mi < plans[g].matched_refs.size() && plans[g].matched_refs[mi].first == s) {
            auto loc = plans[g].matched_refs[mi].second.location();
            ids[s] = (loc.lcm_block_id - 1) * packing + loc.slot + 1;
            tables[g].slots[s] = std::move(plans[g].matched_refs[mi].second);
            ++mi;
          } else {
            auto loc = acquired[g][ai].location();
            const int32_t id = (loc.lcm_block_id - 1) * packing + loc.slot + 1;
            ids[s] = id;
            out.fresh_block_ids[g].push_back(id);
            tables[g].slots[s] = std::move(acquired[g][ai]);
            ++ai;
          }
        }
      }
      const int32_t covered = tables[g].NumSlots() * groups_[g].block_granularity;
      tables[g].available_tokens = std::max(0, covered - demands[g].token_end);
    }
    return out;
  }

  // Single-step synchronous reposition (repos): allocates new blocks under `dst_ns`,
  // registers them with `lossy_depth = src.lossy_depth + 1`, marks `src_ns` superseded if
  // requested, and returns RepositionOps for ForwardThread to execute rotate_kv / copy_state_rows.
  std::optional<std::vector<RepositionOp>> BuildReposition(uint64_t src_ns, std::span<const int32_t> src_tokens,
                                                           const std::vector<int32_t>& keep_positions, uint64_t dst_ns,
                                                           bool reclaim_source, int64_t now_ns) {
    if (src_ns == dst_ns || keep_positions.empty())
      return std::nullopt;
    const int32_t src_pages = static_cast<int32_t>(src_tokens.size()) / prefix_granularity_;
    if (src_pages == 0)
      return std::nullopt;
    auto src_hashes = HashFullPrefixBlocks(src_ns, src_tokens, prefix_granularity_);

    std::vector<int32_t> dst_tokens;
    dst_tokens.reserve(keep_positions.size());
    for (int32_t pos : keep_positions) {
      if (pos < 0 || pos >= static_cast<int32_t>(src_tokens.size()))
        return std::nullopt;
      dst_tokens.push_back(src_tokens[pos]);
    }
    auto dst_hashes = HashFullPrefixBlocks(dst_ns, dst_tokens, prefix_granularity_);
    if (dst_hashes.empty())
      return std::nullopt;

    const uint64_t ep = NextEpoch();
    std::vector<RepositionOp> ops;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
      if (groups_[g].replayable)
        continue;
      const int32_t bg = groups_[g].block_granularity;
      const int32_t sub = prefix_granularity_ / bg;
      const int32_t dst_blocks = static_cast<int32_t>(dst_hashes.size()) * sub;

      // Collect source refs for every referenced source block.
      RepositionOp op;
      op.group_id = g;
      op.is_state_group = (groups_[g].kind == AttnKind::kMambaState);
      op.old_positions = keep_positions;

      for (int32_t p = 0; p < src_pages; ++p) {
        for (int32_t o = 0; o < sub; ++o) {
          auto ref = index_.Find(CacheKey{src_ns, g, src_hashes[p], static_cast<uint32_t>(o)}, ep);
          if (!ref) {
            if (groups_[g].kind == AttnKind::kFull)
              return std::nullopt;  // source evicted
            continue;
          }
          op.src_refs.push_back(std::move(*ref));
        }
      }
      if (op.src_refs.empty())
        continue;

      const int32_t alloc_count = op.is_state_group ? 1 : dst_blocks;
      while (pool_.Available(g) < alloc_count) {
        if (!index_.EvictOne(now_ns, g) && !index_.EvictOne(now_ns, std::nullopt))
          return std::nullopt;
      }
      op.dst_refs = pool_.Acquire(g, alloc_count);
      if (static_cast<int32_t>(op.dst_refs.size()) != alloc_count)
        return std::nullopt;
      ops.push_back(std::move(op));
    }

    // Register destination blocks under dst_ns with incremented lossy_depth.
    NamespaceMeta dst_meta = index_.Meta(dst_ns);
    dst_meta.lossy_depth = static_cast<uint8_t>(std::min<int>(255, index_.Meta(src_ns).lossy_depth + 1));
    dst_meta.tier = 2;  // ActiveWaiting
    index_.SetMeta(dst_ns, dst_meta);

    for (const auto& op : ops) {
      const int32_t sub = prefix_granularity_ / groups_[op.group_id].block_granularity;
      if (op.is_state_group) {
        const int32_t last_p = static_cast<int32_t>(dst_hashes.size()) - 1;
        index_.Register(CacheKey{dst_ns, op.group_id, dst_hashes[last_p], static_cast<uint32_t>(sub - 1)},
                        op.dst_refs[0], ep);
      } else {
        for (size_t i = 0; i < op.dst_refs.size(); ++i) {
          index_.Register(CacheKey{dst_ns, op.group_id, dst_hashes[i / sub], static_cast<uint32_t>(i % sub)},
                          op.dst_refs[i], ep);
        }
      }
    }
    if (reclaim_source) {
      NamespaceMeta sm = index_.Meta(src_ns);
      sm.tier = 0;  // Superseded -> evicted first once any active refs drop
      index_.SetMeta(src_ns, sm);
    }
    return ops;
  }

 private:
  static std::vector<int32_t> extractPackings(const std::vector<CacheGroupConfig>& gs) {
    std::vector<int32_t> p;
    p.reserve(gs.size());
    for (const auto& g : gs) p.push_back(g.slots_per_parent);
    return p;
  }

  int32_t matchGroup(uint32_t g, uint64_t ns, const std::vector<uint64_t>& hashes, int32_t bound_pages) const {
    const auto& cfg = groups_[g];
    const int32_t sub = prefix_granularity_ / cfg.block_granularity;
    auto hasPage = [&](int32_t p) {
      for (int32_t o = 0; o < sub; ++o) {
        if (!index_.Contains(CacheKey{ns, g, hashes[p], static_cast<uint32_t>(o)}))
          return false;
      }
      return true;
    };
    if (cfg.kind == AttnKind::kFull) {
      int32_t p = 0;
      while (p < bound_pages && hasPage(p)) ++p;
      return p;
    }
    // Non-prefix-closed (SWA or Mamba): scan right-to-left for a resumable boundary.
    const int32_t req_tokens =
        (cfg.kind == AttnKind::kSlidingWindow) ? std::max(1, cfg.sliding_window_tokens - 1) : cfg.block_granularity;
    const int32_t req_pages = std::max(1, (req_tokens + prefix_granularity_ - 1) / prefix_granularity_);
    for (int32_t end = bound_pages; end >= 1; --end) {
      const int32_t start = std::max(0, end - req_pages);
      bool ok = true;
      for (int32_t p = start; p < end; ++p) {
        if (!hasPage(p)) {
          ok = false;
          break;
        }
      }
      if (ok)
        return end;
    }
    return 0;
  }

  bool canFitWithEviction(const std::vector<int32_t>& need) const {
    // Fast path: if free holes + empty LCM parents already cover all groups, skip prefix-index scans.
    int64_t raw_parents_needed = 0;
    for (uint32_t g = 0; g < groups_.size(); ++g) {
      const int64_t rem = std::max<int64_t>(0, need[g] - pool_.FreeHoles(g));
      const int32_t p = pool_.Packing(g);
      raw_parents_needed += (rem + p - 1) / p;
    }
    if (raw_parents_needed <= pool_.NumEmptyLcmBlocks())
      return true;

    // Check each group against its local holes + evictable slots + shared empty parents.
    int64_t extra_parents_needed = 0;
    std::vector<int64_t> evictable(groups_.size(), -1);
    auto evictableOf = [&](uint32_t g) -> int64_t {
      if (evictable[g] < 0)
        evictable[g] = index_.EvictableCount(g);
      return evictable[g];
    };
    for (uint32_t g = 0; g < groups_.size(); ++g) {
      if (need[g] <= pool_.FreeHoles(g))
        continue;
      const int64_t local_cap = pool_.FreeHoles(g) + evictableOf(g);
      if (need[g] > local_cap) {
        const int64_t rem = need[g] - local_cap;
        const int32_t p = pool_.Packing(g);
        extra_parents_needed += (rem + p - 1) / p;
      }
    }
    int64_t reclaimable_parents = pool_.NumEmptyLcmBlocks();
    if (extra_parents_needed <= reclaimable_parents)
      return true;
    // Upper bound on empty parents obtainable by evicting other groups' bound parents.
    for (int32_t id = 1; id <= pool_.NumLcmBlocks(); ++id) {
      if (auto bg = pool_.BoundGroup(id)) {
        if (pool_.Occupied(id) <= evictableOf(*bg))
          ++reclaimable_parents;
      }
    }
    return extra_parents_needed <= reclaimable_parents;
  }

  int32_t prefix_granularity_;
  int32_t replay_window_tokens_{0};
  std::vector<CacheGroupConfig> groups_;
  std::vector<uint32_t> match_order_;
  BlockPool pool_;
  PrefixCacheIndex index_;
  uint64_t epoch_{0};
};

}  // namespace miniinfer
