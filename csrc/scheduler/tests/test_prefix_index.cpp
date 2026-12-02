#include <random>

#include "cache/prefix_index.h"
#include "mitest.h"

using namespace miniinfer;

namespace {
CacheKey K(uint64_t ns, uint64_t h) { return CacheKey{ns, 0, h, 0}; }
}  // namespace

TEST(index_register_find_and_duplicate) {
    BlockPool pool(2, {4});
    PrefixCacheIndex idx;
    auto b = pool.Acquire(0, 1);
    CHECK(idx.Register(K(0, 1), b[0], 1));
    CHECK(!idx.Register(K(0, 1), b[0], 2));      // same key: rejected
    CHECK(idx.Find(K(0, 1), 3).has_value());
    CHECK(!idx.Find(K(0, 2), 3).has_value());
    CHECK(b[0].use_count() == 2);                // caller + index
}

TEST(index_only_cache_owned_blocks_are_evictable) {
    BlockPool pool(1, {4});
    PrefixCacheIndex idx;
    auto b = pool.Acquire(0, 2);
    idx.Register(K(0, 1), b[0], 1);
    idx.Register(K(0, 2), b[1], 2);
    b.erase(b.begin());                          // drop caller ref of block 0 only
    CHECK(idx.EvictOne(0));                      // block 0 is cache-only -> evicted
    CHECK(!idx.EvictOne(0));                     // block 1 still held by caller -> pinned
    CHECK(pool.NumOccupiedSlots() == 1);
    b.clear();
    CHECK(idx.EvictOne(0));
    CHECK(pool.NumOccupiedSlots() == 0);
}

TEST(index_superseded_namespace_evicts_before_hot) {
    BlockPool pool(2, {4});
    PrefixCacheIndex idx;
    idx.SetMeta(1, NamespaceMeta{.tier = 3});    // hot
    idx.SetMeta(2, NamespaceMeta{.tier = 0});    // superseded by repos
    {
        auto b = pool.Acquire(0, 2);
        idx.Register(K(1, 10), b[0], 1);         // hot, OLDER
        idx.Register(K(2, 20), b[1], 5);         // superseded, newer
    }
    CHECK(idx.EvictOne(0));
    CHECK(!idx.Contains(K(2, 20)));              // tier beats recency
    CHECK(idx.Contains(K(1, 10)));
}

TEST(index_policy_change_is_O1_and_immediate) {
    BlockPool pool(2, {4});
    PrefixCacheIndex idx;
    {
        auto b = pool.Acquire(0, 2);
        idx.Register(K(1, 10), b[0], 1);         // ns1 older
        idx.Register(K(2, 20), b[1], 2);
    }
    idx.SetMeta(1, NamespaceMeta{.tier = 3});    // session 1 returns: now protected
    CHECK(idx.EvictOne(0));
    CHECK(!idx.Contains(K(2, 20)));
    CHECK(idx.Contains(K(1, 10)));
}

TEST(index_soft_ttl_lazily_demotes_waiting_namespace) {
    BlockPool pool(2, {4});
    PrefixCacheIndex idx;
    idx.SetMeta(1, NamespaceMeta{.tier = 2, .retain_until_ns = 1000});   // waiting on a tool
    idx.SetMeta(2, NamespaceMeta{.tier = 1});                           // suspended
    {
        auto b = pool.Acquire(0, 2);
        idx.Register(K(1, 10), b[0], 1);
        idx.Register(K(2, 20), b[1], 2);
    }
    CHECK(idx.EvictOne(500));                    // inside TTL: the waiting one is protected
    CHECK(idx.Contains(K(1, 10)));
    {
        auto b = pool.Acquire(0, 1);
        idx.Register(K(2, 21), b[0], 3);
    }
    CHECK(idx.EvictOne(2000));                   // TTL expired: ns1 is now tier 1, older -> goes
    CHECK(!idx.Contains(K(1, 10)));
    CHECK(idx.Contains(K(2, 21)));
}

TEST(index_namespace_drains_from_its_own_lru_tail) {
    BlockPool pool(2, {8});
    PrefixCacheIndex idx;
    {
        auto b = pool.Acquire(0, 3);
        idx.Register(K(1, 1), b[0], 1);
        idx.Register(K(1, 2), b[1], 2);
        idx.Register(K(1, 3), b[2], 3);
    }
    idx.Find(K(1, 1), 10);                       // touch the oldest
    CHECK(idx.EvictOne(0));
    CHECK(!idx.Contains(K(1, 2)));               // 2 is now the coldest
    CHECK(idx.Contains(K(1, 1)) && idx.Contains(K(1, 3)));
}

TEST(index_random_invariants) {
    std::mt19937 rng(7);
    BlockPool pool(8, {4, 2});
    PrefixCacheIndex idx;
    std::vector<CacheBlockRef> held;
    uint64_t next = 1, epoch = 1;
    for (int step = 0; step < 20000; ++step) {
        switch (rng() % 5) {
            case 0: case 1: {
                auto g = pool.Acquire(rng() % 2, 1);
                if (g.empty()) { idx.Evict(1, static_cast<int64_t>(epoch)); break; }
                idx.Register(K(rng() % 4, next++), g[0], ++epoch);
                if (rng() % 3 == 0) held.push_back(g[0]);
                break;
            }
            case 2: idx.SetMeta(rng() % 4, NamespaceMeta{.tier = static_cast<uint8_t>(rng() % 4)}); break;
            case 3: if (!held.empty()) { held[rng() % held.size()] = held.back(); held.pop_back(); } break;
            default: idx.Evict(1 + rng() % 3, static_cast<int64_t>(epoch)); break;
        }
        // Real invariant: the pool can never hold more slots than it has capacity for,
        // and an evict-on-exhaustion retry must always make progress when anything is cache-only.
        CHECK(pool.NumOccupiedSlots() <= 8 * 4);
        CHECK(pool.NumEmptyLcmBlocks() >= 0 && pool.NumEmptyLcmBlocks() <= 8);
    }
    held.clear();
    while (idx.EvictOne(0)) {}
    CHECK(idx.Size() == 0);
    CHECK(pool.NumOccupiedSlots() == 0);         // the actual leak check: every slot came home
}
