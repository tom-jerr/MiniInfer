#include <random>

#include "cache/block_pool.h"
#include "mitest.h"

using namespace miniinfer;

TEST(block_pool_release_returns_parent_to_global_list) {
    BlockPool pool(4, {4, 2});
    CHECK(pool.NumEmptyLcmBlocks() == 4);
    {
        auto a = pool.Acquire(0, 3);
        CHECK(a.size() == 3);
        CHECK(pool.NumEmptyLcmBlocks() == 3);   // one parent bound to group 0
        CHECK(pool.FreeHoles(0) == 1);
    }
    CHECK(pool.NumEmptyLcmBlocks() == 4);       // all refs died: parent is global again
    CHECK(pool.FreeHoles(0) == 0);
}

TEST(block_pool_capacity_floats_between_groups) {
    BlockPool pool(2, {4, 4});
    auto a = pool.Acquire(0, 8);                // group 0 takes the whole pool
    CHECK(a.size() == 8);
    CHECK(pool.Available(1) == 0);
    a.clear();
    auto b = pool.Acquire(1, 8);                // ...and then group 1 can take it all
    CHECK(b.size() == 8);
}

TEST(block_pool_acquire_is_all_or_nothing) {
    BlockPool pool(1, {4});
    auto keep = pool.Acquire(0, 3);
    CHECK(pool.Acquire(0, 2).empty());          // only 1 slot left: nothing changes
    CHECK(pool.Available(0) == 1);
    CHECK(pool.Acquire(0, 1).size() == 1);
}

TEST(block_pool_refcount_copy_keeps_slot) {
    BlockPool pool(1, {2});
    auto v = pool.Acquire(0, 1);
    CacheBlockRef copy = v[0];
    CHECK(copy.use_count() == 2);
    v.clear();
    CHECK(pool.NumOccupiedSlots() == 1);        // copy still pins it
    CHECK(copy.unique());
    copy.reset();
    CHECK(pool.NumOccupiedSlots() == 0);
}

TEST(block_pool_bad_group_is_fatal_misuse_not_corruption) {
    CHECK_THROWS(BlockPool(0, {1}));
    CHECK_THROWS(BlockPool(1, {0}));
}

// Random acquire/release across groups: occupancy must always equal live refs,
// and nothing is occupied once everything is released.
TEST(block_pool_random_invariants) {
    std::mt19937 rng(12345);
    BlockPool pool(16, {4, 8, 3});
    std::vector<CacheBlockRef> live;
    for (int step = 0; step < 20000; ++step) {
        if (live.empty() || rng() % 3 != 0) {
            auto got = pool.Acquire(rng() % 3, 1 + rng() % 5);
            for (auto& r : got) live.push_back(std::move(r));
        } else {
            size_t i = rng() % live.size();
            live[i] = std::move(live.back());
            live.pop_back();
        }
        if (step % 97 == 0) {
            CHECK(pool.NumOccupiedSlots() == static_cast<int32_t>(live.size()));
            int32_t bound = 0;
            for (int32_t id = 1; id <= pool.NumLcmBlocks(); ++id) bound += pool.Occupied(id) > 0;
            CHECK(bound + pool.NumEmptyLcmBlocks() == pool.NumLcmBlocks());
        }
    }
    live.clear();
    CHECK(pool.NumOccupiedSlots() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == 16);
}
