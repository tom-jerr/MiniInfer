#include <numeric>
#include <random>

#include "mitest.h"
#include "scheduler/scheduler.h"

using namespace miniinfer;

namespace {
std::vector<int32_t> Seq(int32_t n, int32_t start = 1) {
  std::vector<int32_t> v(n);
  std::iota(v.begin(), v.end(), start);
  return v;
}

SchedulerConfig DenseConfig(int32_t num_lcm = 16, int32_t pg = 16, int32_t max_toks = 128) {
  SchedulerConfig cfg;
  cfg.prefix_granularity = pg;
  cfg.max_scheduled_tokens = max_toks;
  cfg.max_batch_size = 8;
  cfg.num_lcm_blocks = num_lcm;
  cfg.retraction_safe_steps = 16;
  cfg.cache_groups = {CacheGroupConfig{.kind = AttnKind::kFull, .block_granularity = pg, .slots_per_parent = 1}};
  return cfg;
}
}  // namespace

TEST(fsm_type_state_frees_resources_on_finish_and_abort) {
  Scheduler sched(DenseConfig(8, 16, 128));
  sched.Submit(RequestSpec{.request_id = "r1", .tokens = Seq(32), .max_new_tokens = 2});
  auto p1 = sched.NextExecutionPlan(10);
  CHECK(p1.prefills.size() == 1);
  CHECK(p1.prefills[0].req_pool_index == 1);
  CHECK(sched.Telemetry().req_pool_free == 7);

  // Abort mid-flight: Type-State transition to Finished destroys ForwardResources via RAII.
  sched.Advance({AbortEvent{"r1"}});
  auto p2 = sched.NextExecutionPlan(20);
  CHECK(p2.Empty());
  CHECK(sched.Telemetry().req_pool_free == 8);
  CHECK(sched.Telemetry().active_requests == 0);
}

TEST(scheduler_prefix_reuse_and_namespace_isolation) {
  Scheduler sched(DenseConfig(16, 16, 128));
  auto prompt = Seq(48, 100);
  sched.Submit(RequestSpec{.request_id = "r1", .tokens = prompt, .max_new_tokens = 1, .namespace_id = 1});
  auto p1 = sched.NextExecutionPlan(10);
  CHECK(p1.prefills.size() == 1 && p1.prefills[0].already_scheduled_len == 0);
  sched.Advance({ForwardResultEvent{"r1", {999}, true}});  // publishes 3 full prefix pages (48 tokens)

  // Same namespace: hits 32 tokens (leaves 16+1? Wait: max_hit = 47 -> 2 full pages = 32 tokens!).
  auto turn2 = prompt;
  turn2.push_back(777);
  sched.Submit(RequestSpec{.request_id = "r2", .tokens = turn2, .max_new_tokens = 1, .namespace_id = 1});
  auto p2 = sched.NextExecutionPlan(20);
  CHECK(p2.prefills.size() == 1);
  CHECK(p2.prefills[0].already_scheduled_len == 48);  // 48-token prefix reused!
  CHECK(p2.prefills[0].extend_len == 1);
  sched.Advance({ForwardResultEvent{"r2", {888}, true}});

  // Different namespace: must NOT hit namespace 1's cached prefix!
  sched.Submit(RequestSpec{.request_id = "r3", .tokens = turn2, .max_new_tokens = 1, .namespace_id = 2});
  auto p3 = sched.NextExecutionPlan(30);
  CHECK(p3.prefills.size() == 1);
  CHECK(p3.prefills[0].already_scheduled_len == 0);
}

TEST(scheduler_swa_replayable_bounded_replay_and_final_window) {
  SchedulerConfig cfg;
  cfg.prefix_granularity = 16;
  cfg.max_scheduled_tokens = 64;  // >= W(16) + max(W, P) = 32
  cfg.max_batch_size = 4;
  cfg.num_lcm_blocks = 32;
  cfg.cache_groups = {
      CacheGroupConfig{.kind = AttnKind::kFull, .block_granularity = 16, .slots_per_parent = 2},
      CacheGroupConfig{.kind = AttnKind::kSlidingWindow,
                       .block_granularity = 16,
                       .sliding_window_tokens = 16,
                       .slots_per_parent = 2,
                       .replayable = true},
  };
  Scheduler sched(cfg);

  // Warm Full KV cache with 48 tokens.
  auto p_base = Seq(48, 1);
  sched.Submit(RequestSpec{.request_id = "warm", .tokens = p_base, .max_new_tokens = 1});
  auto pl1 = sched.NextExecutionPlan(10);
  CHECK(pl1.prefills.size() == 1 && pl1.prefills[0].replay_len == 0);
  sched.Advance({ForwardResultEvent{"warm", {500}, true}});

  // Follow-up turn: hits 48 tokens in Full KV, so replayable SWA must re-feed [32, 48) (replay_len
  // = 16).
  auto p_next = p_base;
  for (int i = 0; i < 10; ++i) p_next.push_back(600 + i);
  sched.Submit(RequestSpec{.request_id = "hit", .tokens = p_next, .max_new_tokens = 1});
  auto pl2 = sched.NextExecutionPlan(20);
  CHECK(pl2.prefills.size() == 1);
  CHECK(pl2.prefills[0].replay_len == 16);
  CHECK(pl2.prefills[0].already_scheduled_len == 32);  // 48 - 16
  CHECK(pl2.prefills[0].extend_len == 26);             // 16 replay + 10 new
  // SWA block table (group 1) must have null holes (0) below replay start slot (32/16 = 2).
  CHECK(pl2.prefills[0].block_tables[1][0] == 0);
  CHECK(pl2.prefills[0].block_tables[1][1] == 0);
  CHECK(pl2.prefills[0].block_tables[1][2] != 0);
  sched.Advance({ForwardResultEvent{"hit", {700}, true}});

  // ChunkKeepingFinalWindow: 70-token cold prompt with budget 64 would leave 6 < W(16),
  // so first chunk must shorten to leave >= 16 tokens for the final chunk.
  sched.Submit(RequestSpec{.request_id = "long", .tokens = Seq(70, 900), .max_new_tokens = 1});
  auto pl3 = sched.NextExecutionPlan(30);
  CHECK(pl3.prefills.size() == 1);
  CHECK(70 - pl3.prefills[0].extend_len >= 16);
}

TEST(scheduler_sched_rank_and_pd_pacing) {
  SchedulerConfig cfg = DenseConfig(32, 16, 128);
  cfg.pd_pacing_min_decodes = 2;
  cfg.pd_pacing_chunk_cap = 32;
  Scheduler sched(cfg);

  // Start 2 decode requests.
  sched.Submit(RequestSpec{.request_id = "d1", .tokens = Seq(16, 1), .max_new_tokens = 10});
  sched.Submit(RequestSpec{.request_id = "d2", .tokens = Seq(16, 50), .max_new_tokens = 10});
  auto p1 = sched.NextExecutionPlan(10);
  CHECK(p1.prefills.size() == 2);
  sched.Advance({ForwardResultEvent{"d1", {101}, false}, ForwardResultEvent{"d2", {102}, false}});

  // Submit two waiting requests with explicit sched_rank (smaller runs first).
  sched.Submit(RequestSpec{.request_id = "low", .tokens = Seq(64, 200), .max_new_tokens = 2, .sched_rank = 100});
  sched.Submit(RequestSpec{.request_id = "high", .tokens = Seq(64, 300), .max_new_tokens = 2, .sched_rank = 1});

  auto p2 = sched.NextExecutionPlan(20);
  CHECK(p2.decodes.size() == 2);
  CHECK(p2.prefills.size() == 1);
  CHECK(p2.prefills[0].request_id == "high");  // sched_rank 1 beats 100
  CHECK(p2.prefills[0].extend_len == 32);      // pd_pacing capped chunk from 64 -> 32!
}

TEST(scheduler_same_round_retract_and_grant_with_inflight_guard) {
  // Tight pool: 6 blocks total. Each 32-token request with max_new_tokens=32 (> safe_steps=16)
  // needs 2 prompt + 1 decode + 1 headroom = 4 blocks on first admission, so 2 cannot fit
  // simultaneously.
  SchedulerConfig cfg = DenseConfig(6, 16, 128);
  cfg.retraction_safe_steps = 16;
  cfg.enable_mixed_prefill_decode = false;  // isolate prefill vs decode
  Scheduler sched(cfg);

  sched.Submit(RequestSpec{.request_id = "v1", .tokens = Seq(32, 1), .max_new_tokens = 32});
  auto p1 = sched.NextExecutionPlan(10);
  CHECK(p1.prefills.size() == 1);

  // While v1 has results_in_flight == 1, v2 arrives: v1 MUST NOT be retracted mid-flight!
  sched.Submit(RequestSpec{.request_id = "v2", .tokens = Seq(32, 100), .max_new_tokens = 32});
  auto p2 = sched.NextExecutionPlan(20);
  CHECK(p2.retracted_ids.empty());
  CHECK(p2.prefills.empty());

  // Land v1's forward -> v1 is now quiescent (results_in_flight == 0) and decoding,
  // and its prepaid headroom (16) < max_new_tokens (32), so it is eligible for retraction.
  sched.Advance({ForwardResultEvent{"v1", {500}, false}});
  auto p3 = sched.NextExecutionPlan(30);
  CHECK(p3.retracted_ids.size() == 1 && p3.retracted_ids[0] == "v1");
  CHECK(p3.prefills.size() == 1 && p3.prefills[0].request_id == "v2");  // granted in the SAME round!
}

TEST(scheduler_single_step_reposition_op_and_lossy_depth) {
  Scheduler sched(DenseConfig(16, 16, 128));
  auto prompt = Seq(48, 1);
  sched.Submit(RequestSpec{.request_id = "r1", .tokens = prompt, .max_new_tokens = 1, .namespace_id = 10});
  (void)sched.NextExecutionPlan(10);
  sched.Advance({ForwardResultEvent{"r1", {99}, true}});

  // Drop middle 16 tokens [16..32), keeping [0..16) and [32..48) -> 32 tokens under dst_ns = 20.
  std::vector<int32_t> keep;
  for (int32_t i = 0; i < 16; ++i) keep.push_back(i);
  for (int32_t i = 32; i < 48; ++i) keep.push_back(i);
  CHECK(sched.RequestReposition(10, prompt, keep, 20, /*reclaim_source=*/true, 20));
  CHECK(sched.GetNamespaceMeta(20).lossy_depth == 1);
  CHECK(sched.GetNamespaceMeta(10).tier == 0);  // Superseded

  auto plan = sched.NextExecutionPlan(30);
  CHECK(plan.repos_ops.size() == 1);
  CHECK(plan.repos_ops[0].src_refs.size() == 3);
  CHECK(plan.repos_ops[0].dst_refs.size() == 2);

  // Subsequent turn under dst_ns = 20 hits the 32-token compacted prefix!
  std::vector<int32_t> next_turn;
  for (int32_t pos : keep) next_turn.push_back(prompt[pos]);
  next_turn.push_back(888);
  sched.Submit(RequestSpec{.request_id = "r2", .tokens = next_turn, .max_new_tokens = 1, .namespace_id = 20});
  auto p2 = sched.NextExecutionPlan(40);
  CHECK(p2.prefills.size() == 1);
  CHECK(p2.prefills[0].already_scheduled_len == 32);
  CHECK(p2.prefills[0].extend_len == 1);
}

// Seeded randomized stress test across Full + MambaState groups: verifies zero leaks on drain.
TEST(scheduler_random_hybrid_fuzz_zero_leaks) {
  SchedulerConfig cfg;
  cfg.prefix_granularity = 16;
  cfg.max_scheduled_tokens = 128;
  cfg.max_batch_size = 6;
  cfg.num_lcm_blocks = 24;
  cfg.retraction_safe_steps = 16;
  cfg.cache_groups = {
      CacheGroupConfig{.kind = AttnKind::kFull, .block_granularity = 16, .slots_per_parent = 2},
      CacheGroupConfig{.kind = AttnKind::kMambaState, .block_granularity = 16, .slots_per_parent = 2},
  };
  Scheduler sched(cfg);
  std::mt19937 rng(2026);
  int next_req = 1;
  int64_t now = 100;

  for (int step = 0; step < 2000; ++step) {
    now += 10;
    if (rng() % 3 == 0) {
      int32_t len = 16 + static_cast<int32_t>(rng() % 48);
      int32_t gen = 1 + static_cast<int32_t>(rng() % 20);
      uint64_t ns = rng() % 4;
      sched.Submit(RequestSpec{
          .request_id = "q" + std::to_string(next_req++),
          .tokens = Seq(len, static_cast<int32_t>(ns * 100)),
          .max_new_tokens = gen,
          .namespace_id = ns,
      });
    }
    auto plan = sched.NextExecutionPlan(now);
    std::vector<ReqFinishedEvent> evs;
    for (const auto& pf : plan.prefills) {
      if (rng() % 25 == 0) {
        evs.push_back(AbortEvent{pf.request_id});
      } else {
        evs.push_back(ForwardResultEvent{pf.request_id, {static_cast<int32_t>(rng() % 1000)}, false});
      }
    }
    for (const auto& dc : plan.decodes) {
      evs.push_back(ForwardResultEvent{dc.request_id, {static_cast<int32_t>(rng() % 1000)}, false});
    }
    sched.Advance(evs);
  }

  // Drain everything cleanly.
  for (int i = 0; i < 500; ++i) {
    auto plan = sched.NextExecutionPlan(now += 10);
    if (plan.Empty() && sched.Telemetry().waiting_requests == 0 && sched.Telemetry().retracted_requests == 0)
      break;
    std::vector<ReqFinishedEvent> evs;
    for (const auto& pf : plan.prefills) evs.push_back(ForwardResultEvent{pf.request_id, {1}, false});
    for (const auto& dc : plan.decodes) evs.push_back(ForwardResultEvent{dc.request_id, {1}, false});
    sched.Advance(evs);
  }
  auto t = sched.Telemetry();
  CHECK(t.active_requests == 0);
  CHECK(t.waiting_requests == 0);
  CHECK(t.retracted_requests == 0);
  CHECK(t.req_pool_free == cfg.max_batch_size);
}

TEST(scheduler_incremental_publish_and_cow_block_table_snapshots) {
  SchedulerConfig cfg;
  cfg.prefix_granularity = 16;
  cfg.max_scheduled_tokens = 32;  // force 3 prefill chunks for 96-token prompt
  cfg.max_batch_size = 4;
  cfg.num_lcm_blocks = 32;
  cfg.retraction_safe_steps = 16;
  cfg.cache_groups = {
      CacheGroupConfig{.kind = AttnKind::kFull, .block_granularity = 16, .slots_per_parent = 2},
      CacheGroupConfig{.kind = AttnKind::kSlidingWindow,
                       .block_granularity = 16,
                       .sliding_window_tokens = 32,
                       .slots_per_parent = 2,
                       .replayable = false},
  };
  Scheduler sched(cfg);

  auto prompt = Seq(96, 1);
  sched.Submit(RequestSpec{.request_id = "r1", .tokens = prompt, .max_new_tokens = 1, .namespace_id = 7});

  auto p1 = sched.NextExecutionPlan(10);
  CHECK(p1.prefills.size() == 1 && p1.prefills[0].extend_len == 32);
  sched.Advance({ForwardResultEvent{"r1", {}, false}});

  auto p2 = sched.NextExecutionPlan(20);
  CHECK(p2.prefills.size() == 1 && p2.prefills[0].already_scheduled_len == 32 && p2.prefills[0].extend_len == 32);
  sched.Advance({ForwardResultEvent{"r1", {}, false}});

  auto p3 = sched.NextExecutionPlan(30);
  CHECK(p3.prefills.size() == 1 && p3.prefills[0].already_scheduled_len == 64 && p3.prefills[0].extend_len == 32);
  sched.Advance({ForwardResultEvent{"r1", {999}, true}});

  // Full group never mutated after chunk 1 -> all 3 chunks share the exact same COW buffer.
  CHECK(p1.prefills[0].block_tables[0].data() == p2.prefills[0].block_tables[0].data());
  CHECK(p2.prefills[0].block_tables[0].data() == p3.prefills[0].block_tables[0].data());

  // SWA group grew and reclaimed expired slots on later chunks -> COW preserves earlier snapshots.
  CHECK(p1.prefills[0].block_tables[1].size() == 2);
  CHECK(p1.prefills[0].block_tables[1][0] != 0);
  CHECK(p3.prefills[0].block_tables[1].size() > p1.prefills[0].block_tables[1].size());
  CHECK(p3.prefills[0].block_tables[1][0] == 0);
  CHECK(p1.prefills[0].block_tables[1][0] != 0);  // old snapshot untouched by later ReclaimExpired

  // Follow-up turn reuses all 96 incrementally-published tokens.
  auto turn2 = prompt;
  turn2.push_back(777);
  sched.Submit(RequestSpec{.request_id = "r2", .tokens = turn2, .max_new_tokens = 1, .namespace_id = 7});
  auto p4 = sched.NextExecutionPlan(40);
  CHECK(p4.prefills.size() == 1);
  CHECK(p4.prefills[0].already_scheduled_len == 96);
  CHECK(p4.prefills[0].extend_len == 1);
}

TEST(scheduler_next_chunk_fast_path_preserves_full_headroom) {
  // Dense Full-only config: 80-token prompt + 48 new tokens with safe_steps=64 reserves
  // ceil((80 + 1 + 48) / 16) = 9 blocks on chunk 1. Subsequent chunks must hit the fast path
  // (zero fresh blocks) and preserve full headroom into decode.
  SchedulerConfig cfg = DenseConfig(/*num_lcm=*/12, /*pg=*/16, /*max_toks=*/32);
  cfg.retraction_safe_steps = 64;
  Scheduler sched(cfg);

  sched.Submit(RequestSpec{.request_id = "r1", .tokens = Seq(80, 1), .max_new_tokens = 48});
  auto p1 = sched.NextExecutionPlan(10);
  CHECK(p1.prefills.size() == 1 && p1.prefills[0].extend_len == 32);
  CHECK(p1.fresh_blocks_to_zero[0].size() == 9);
  const int32_t* full_ptr = p1.prefills[0].block_tables[0].data();
  sched.Advance({ForwardResultEvent{"r1", {}, false}});

  auto p2 = sched.NextExecutionPlan(20);
  CHECK(p2.prefills.size() == 1 && p2.prefills[0].extend_len == 32);
  CHECK(p2.fresh_blocks_to_zero[0].empty());
  CHECK(p2.prefills[0].block_tables[0].data() == full_ptr);
  sched.Advance({ForwardResultEvent{"r1", {}, false}});

  auto p3 = sched.NextExecutionPlan(30);
  CHECK(p3.prefills.size() == 1 && p3.prefills[0].extend_len == 16);
  CHECK(p3.fresh_blocks_to_zero[0].empty());
  CHECK(p3.prefills[0].block_tables[0].data() == full_ptr);
  sched.Advance({ForwardResultEvent{"r1", {900}, false}});

  // Decode remaining 47 tokens: all fit inside the 9 pre-allocated blocks without allocating.
  int64_t t = 40;
  for (int step = 1; step < 48; ++step) {
    auto pd = sched.NextExecutionPlan(t += 10);
    CHECK(pd.decodes.size() == 1);
    CHECK(pd.fresh_blocks_to_zero[0].empty());
    CHECK(pd.decodes[0].block_tables[0].data() == full_ptr);
    sched.Advance({ForwardResultEvent{"r1", {900 + step}, false}});
  }
  CHECK(sched.Telemetry().active_requests == 0);
}

TEST(coordinator_admit_preserves_headroom_and_hybrid_slow_path_fallback) {
  // Direct coordinator check: when tables[g].NumSlots() > target_slots, available_tokens must
  // reflect actual allocated slots, not the smaller chunk target_slots.
  CacheCoordinator coord(16, 16,
                         {CacheGroupConfig{.kind = AttnKind::kFull, .block_granularity = 16, .slots_per_parent = 1}});
  std::vector<BlockTable> tables(1);
  auto out1 = coord.Admit(0, nullptr, tables, {GroupDemand{.token_end = 32, .reserve_tokens = 128}}, 1, 10);
  CHECK(out1.has_value());
  CHECK(tables[0].NumSlots() == 10);
  CHECK(tables[0].available_tokens == 128);

  auto out2 = coord.Admit(0, nullptr, tables, {GroupDemand{.token_end = 64, .reserve_tokens = 0}}, 1, 20);
  CHECK(out2.has_value());
  CHECK(out2->fresh_block_ids[0].empty());
  CHECK(tables[0].NumSlots() == 10);
  CHECK(tables[0].available_tokens == 10 * 16 - 64);

  // Hybrid Full + MambaState: chunk 2/3 must fall back to Admit for Mamba while keeping Full
  // untouched and preserving Full's pre-allocated headroom through decode.
  SchedulerConfig cfg;
  cfg.prefix_granularity = 16;
  cfg.max_scheduled_tokens = 32;
  cfg.max_batch_size = 4;
  cfg.num_lcm_blocks = 32;
  cfg.retraction_safe_steps = 48;
  cfg.cache_groups = {
      CacheGroupConfig{.kind = AttnKind::kFull, .block_granularity = 16, .slots_per_parent = 2},
      CacheGroupConfig{.kind = AttnKind::kMambaState, .block_granularity = 16, .slots_per_parent = 2},
  };
  Scheduler sched(cfg);
  sched.Submit(RequestSpec{.request_id = "h1", .tokens = Seq(96, 1), .max_new_tokens = 32});

  auto hp1 = sched.NextExecutionPlan(10);
  CHECK(hp1.prefills.size() == 1 && hp1.fresh_blocks_to_zero[0].size() == 9);
  const int32_t* full_ptr = hp1.prefills[0].block_tables[0].data();
  sched.Advance({ForwardResultEvent{"h1", {}, false}});

  auto hp2 = sched.NextExecutionPlan(20);
  CHECK(hp2.prefills.size() == 1);
  CHECK(hp2.fresh_blocks_to_zero[0].empty());
  CHECK(!hp2.fresh_blocks_to_zero[1].empty());
  CHECK(hp2.prefills[0].block_tables[0].data() == full_ptr);
  sched.Advance({ForwardResultEvent{"h1", {}, false}});

  auto hp3 = sched.NextExecutionPlan(30);
  CHECK(hp3.prefills.size() == 1);
  CHECK(hp3.fresh_blocks_to_zero[0].empty());
  CHECK(!hp3.fresh_blocks_to_zero[1].empty());
  CHECK(hp3.prefills[0].block_tables[0].data() == full_ptr);
  CHECK(hp3.prefills[0].block_tables[1].size() == 7);  // 96 + 16 growth reserve -> 7 slots
  sched.Advance({ForwardResultEvent{"h1", {500}, false}});

  int64_t t = 40;
  for (int step = 1; step < 32; ++step) {
    auto hd = sched.NextExecutionPlan(t += 10);
    CHECK(hd.decodes.size() == 1);
    CHECK(hd.fresh_blocks_to_zero[0].empty());
    CHECK(hd.decodes[0].block_tables[0].data() == full_ptr);
    sched.Advance({ForwardResultEvent{"h1", {500 + step}, false}});
  }
  CHECK(sched.Telemetry().active_requests == 0);
}

TEST(scheduler_decode_stall_retract_breaks_deadlock_when_waiting_empty) {
  // Tight pool (6 blocks): 2 requests each need 2 prompt + 1 headroom = 3 blocks on admission.
  // Both get admitted (waiting == 0, empty == 0), then both need a 4th block during decode.
  // Previously deadlocked forever; now must retract one quiescent victim and finish both cleanly.
  SchedulerConfig cfg = DenseConfig(/*num_lcm=*/6, /*pg=*/16, /*max_toks=*/128);
  cfg.retraction_safe_steps = 1;
  cfg.enable_mixed_prefill_decode = false;
  Scheduler sched(cfg);

  sched.Submit(RequestSpec{.request_id = "d1", .tokens = Seq(32, 1), .max_new_tokens = 24});
  sched.Submit(RequestSpec{.request_id = "d2", .tokens = Seq(32, 100), .max_new_tokens = 24});

  int64_t now = 10;
  int retractions = 0;
  int steps = 0;
  while (steps++ < 200) {
    auto t = sched.Telemetry();
    if (t.active_requests == 0 && t.waiting_requests == 0 && t.retracted_requests == 0)
      break;
    auto plan = sched.NextExecutionPlan(now += 10);
    retractions += static_cast<int>(plan.retracted_ids.size());
    CHECK(!plan.Empty() || !plan.retracted_ids.empty());
    std::vector<ReqFinishedEvent> evs;
    for (const auto& pf : plan.prefills) {
      evs.push_back(ForwardResultEvent{pf.request_id, {700 + steps}, false});
    }
    for (const auto& dc : plan.decodes) {
      evs.push_back(ForwardResultEvent{dc.request_id, {800 + steps}, false});
    }
    sched.Advance(evs);
  }
  CHECK(retractions >= 1);
  auto t = sched.Telemetry();
  CHECK(t.active_requests == 0);
  CHECK(t.waiting_requests == 0);
  CHECK(t.retracted_requests == 0);
  CHECK(t.req_pool_free == cfg.max_batch_size);
}

TEST(scheduler_overlap_depth1_speculative_decode_and_deferred_finish) {
  SchedulerConfig cfg = DenseConfig(/*num_lcm=*/16, /*pg=*/16, /*max_toks=*/128);
  cfg.overlap_depth = 1;
  cfg.enable_mixed_prefill_decode = false;
  Scheduler sched(cfg);

  sched.Submit(RequestSpec{.request_id = "z1", .tokens = Seq(16, 1), .max_new_tokens = 2});
  auto p0 = sched.NextExecutionPlan(10);
  CHECK(p0.prefills.size() == 1);
  sched.Advance({ForwardResultEvent{"z1", {101}, false}});  // generated=1, transitions to Decoding

  // Step 1 (results_in_flight 0 -> 1): input comes from CPU last_token_id (101).
  auto d1 = sched.NextExecutionPlan(20);
  CHECK(d1.decodes.size() == 1);
  CHECK(!d1.decodes[0].input_from_inflight);
  CHECK(d1.decodes[0].seq_len == 17);

  // Step 2 (speculative, launched BEFORE Step 1 commits! results_in_flight 1 -> 2):
  // input comes from GPU future_token_buf and seq_len advances speculatively to 18.
  auto d2 = sched.NextExecutionPlan(30);
  CHECK(d2.decodes.size() == 1);
  CHECK(d2.decodes[0].input_from_inflight);
  CHECK(d2.decodes[0].seq_len == 18);

  // Depth=1 cap: cannot launch a 3rd in-flight step while 2 are in flight.
  auto d3 = sched.NextExecutionPlan(40);
  CHECK(d3.Empty());

  // Commit Step 1: hits max_new_tokens=2 -> MUST defer freeing resources while Step 2 is in flight!
  sched.Advance({ForwardResultEvent{"z1", {102}, true}});
  CHECK(sched.Telemetry().active_requests == 1);
  CHECK(sched.Telemetry().req_pool_free == cfg.max_batch_size - 1);

  // Commit Step 2 (speculative extra token): discarded, resources now released cleanly.
  sched.Advance({ForwardResultEvent{"z1", {999}, false}});
  CHECK(sched.Telemetry().active_requests == 0);
  CHECK(sched.Telemetry().req_pool_free == cfg.max_batch_size);
}
