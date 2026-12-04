// Core single-writer C++20 scheduler (TokenSpeed pattern + Agentic primitives):
//   - Type-state FSM (HoldsForwardResources) guarantees zero leaked slots/pages.
//   - Dry-run AdmissionPlanner + same-round Retract-and-Grant + escalating headroom.
//   - SWA cacheable & bounded-replay (`replayable=true` + ChunkKeepingFinalWindow).
//   - Single-step RepositionOp queued into ExecutionPlan for ForwardThread FIFO.
//   - Strategy-agnostic `sched_rank` + 3-line `pd_pacing`.
#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "cache/coordinator.h"
#include "fsm/states.h"
#include "util.h"

namespace miniinfer {

struct SchedulerConfig {
  int32_t prefix_granularity{16};  // 	前缀缓存和公共前缀哈希的基本粒度，单位是 token
  int32_t max_scheduled_tokens{2048};
  int32_t max_batch_size{64};
  int32_t num_lcm_blocks{64};  // 缓存池中可分配的共享 parent block 数量
  int32_t decode_input_tokens{1};
  int32_t overlap_depth{0};           // 0 = synchronous, 1 = ZOS 1-step speculative decode overlap
  int32_t retraction_safe_steps{64};  // 首次接纳请求时，为后续生成预留的安全步数
  int32_t pd_pacing_min_decodes{0};   // 0 = disabled
  int32_t pd_pacing_chunk_cap{256};
  bool enable_mixed_prefill_decode{true};
  std::vector<CacheGroupConfig> cache_groups;
};

struct RequestSpec {
  std::string request_id;
  std::vector<int32_t> tokens;
  int32_t max_new_tokens{16};
  uint64_t namespace_id{0};           // cache_salt hash (0 = public)
  std::optional<int64_t> sched_rank;  // smaller schedules earlier; nullopt = FIFO submission order
};

struct ScheduledPrefill {
  std::string request_id;
  int32_t req_pool_index{0};
  int32_t already_scheduled_len{0};  // begin - replay
  int32_t extend_len{0};             // size + replay
  int32_t replay_len{0};             // > 0 only on SWA replayable first chunk after prefix hit
  std::vector<int32_t> input_ids;
  std::vector<SharedBlockIds> block_tables;
};

struct ScheduledDecode {
  std::string request_id;
  int32_t req_pool_index{0};
  int32_t seq_len{0};
  int32_t last_token_id{0};
  bool input_from_inflight{false};
  std::vector<SharedBlockIds> block_tables;
};

struct ExecutionPlan {
  std::vector<ScheduledPrefill> prefills;
  std::vector<ScheduledDecode> decodes;
  std::vector<RepositionOp> repos_ops;
  std::vector<std::vector<int32_t>> fresh_blocks_to_zero;  // per group
  std::vector<std::string> retracted_ids;
  std::vector<std::string> finished_ids;

  bool Empty() const noexcept { return prefills.empty() && decodes.empty() && repos_ops.empty(); }
};

struct ForwardResultEvent {
  std::string request_id;
  std::vector<int32_t> sampled_tokens;  // empty for intermediate prefill chunks
  bool finished{false};
};

struct AbortEvent {
  std::string request_id;
};

using ReqFinishedEvent = std::variant<ForwardResultEvent, AbortEvent>;

struct BlockPoolSnapshot {
  int32_t num_lcm_blocks{0};
  int32_t empty_lcm_blocks{0};
  int32_t occupied_slots{0};
  size_t cached_entries{0};
  int32_t waiting_requests{0};
  int32_t active_requests{0};
  int32_t retracted_requests{0};
  int32_t req_pool_free{0};
};

// Config-only capacity bound shared by pool sizing and startup request validation.
struct CapacityModel {
  /**
   * @brief SingleRequestGroupBlocks 估算某个请求在某个缓存组里需要多少块：
      - Full attention：按 prompt 长度加上 decode 输入需求估算。
      - Sliding window attention：按窗口内的驻留 token 估算，并额外留一个块。
      - Mamba state：当前代码固定按 3 个块估算，注释把它解释为 checkpoint、后续延续区和增长预留块。
   * @param  cfg              SchedulerConfig
   * @param  g                Full/SWA/Mamba 缓存组的索引
   * @param  prompt_len       Prompt 的长度
   * @return int32_t
   */
  static int32_t SingleRequestGroupBlocks(const SchedulerConfig& cfg, uint32_t g, int32_t prompt_len) {
    const auto& grp = cfg.cache_groups[g];
    const int32_t bg = grp.block_granularity;
    const int32_t decode_horizon = (1 + cfg.overlap_depth) * cfg.decode_input_tokens;
    if (grp.kind == AttnKind::kFull) {
      return (prompt_len + decode_horizon + bg - 1) / bg;
    }
    if (grp.kind == AttnKind::kSlidingWindow) {
      const int32_t resident = std::min(grp.sliding_window_tokens, prompt_len) + decode_horizon;
      return (resident + bg - 1) / bg + 1;
    }
    // kMambaState: aligned checkpoint + final continuation + 1 growth reserve block.
    return 3;
  }

  static bool FitsPool(const SchedulerConfig& cfg, int32_t prompt_len) {
    int64_t parents = 0;
    for (uint32_t g = 0; g < cfg.cache_groups.size(); ++g) {
      const int32_t blocks = SingleRequestGroupBlocks(cfg, g, prompt_len);
      const int32_t pack = cfg.cache_groups[g].slots_per_parent;
      parents += (blocks + pack - 1) / pack;
    }
    return parents <= cfg.num_lcm_blocks;
  }
};

class Scheduler {
 public:
  explicit Scheduler(SchedulerConfig cfg)
      : cfg_(std::move(cfg)),
        coordinator_(cfg_.prefix_granularity, cfg_.num_lcm_blocks, cfg_.cache_groups),
        req_pool_(cfg_.max_batch_size) {
    Require(cfg_.max_scheduled_tokens > 0, "max_scheduled_tokens must be > 0");
    Require(cfg_.max_batch_size > 0, "max_batch_size must be > 0");
    Require(cfg_.decode_input_tokens > 0, "decode_input_tokens must be > 0");
    Require(cfg_.overlap_depth >= 0 && cfg_.overlap_depth <= 1, "overlap_depth must be 0 or 1");
    const int32_t w = coordinator_.ReplayWindowTokens();
    if (w > 0) {
      Require(cfg_.max_scheduled_tokens >= w + std::max(w, cfg_.prefix_granularity),
              "max_scheduled_tokens must be >= W + max(W, prefix_granularity) for replayable SWA");
    }
  }

  void Submit(RequestSpec spec) {
    Require(!spec.request_id.empty(), "request_id must not be empty");
    Require(!spec.tokens.empty(), "prompt tokens must not be empty");
    Require(spec.max_new_tokens >= 0, "max_new_tokens must be >= 0");
    Require(!req_id_map_.count(spec.request_id), "duplicate request_id");
    Require(CapacityModel::FitsPool(cfg_, static_cast<int32_t>(spec.tokens.size())),
            "prompt exceeds single-request pool capacity");

    auto req = std::make_unique<Request>();
    req->id = std::move(spec.request_id);
    req->tokens = std::move(spec.tokens);
    req->prompt_len = static_cast<int32_t>(req->tokens.size());
    req->max_new_tokens = spec.max_new_tokens;
    req->ns = spec.namespace_id;
    req->sched_rank = spec.sched_rank.value_or(++submit_seq_);
    req->state = fsm::Submitted{};

    req_id_map_[req->id] = req.get();
    requests_.push_back(std::move(req));
  }

  void SetNamespaceMeta(uint64_t ns, const NamespaceMeta& meta) { coordinator_.SetNamespaceMeta(ns, meta); }
  NamespaceMeta GetNamespaceMeta(uint64_t ns) const { return coordinator_.GetNamespaceMeta(ns); }

  bool RequestReposition(uint64_t src_ns, std::span<const int32_t> src_tokens,
                         const std::vector<int32_t>& keep_positions, uint64_t dst_ns, bool reclaim_source,
                         int64_t now_ns) {
    auto ops = coordinator_.BuildReposition(src_ns, src_tokens, keep_positions, dst_ns, reclaim_source, now_ns);
    if (!ops)
      return false;
    for (auto& op : *ops) pending_repos_.push_back(std::move(op));
    return true;
  }

  /**
   * @brief 调度入口
   * 1. gcFinshed() 删除上轮已经完成或 abort 的请求；然后创建新的计划，准备每组“新分配块需要清零”的列表，并把之前排队的
   * reposition 操作移进本轮计划
   * 2. 先调用 scheduleDecodes()。这么做可以让已有生成请求先得到服务，避免长 prompt 一直占满调度轮次；然后执行可能的
   * prefill
   * @param  now_ns           My Param doc
   * @return ExecutionPlan
   */
  ExecutionPlan NextExecutionPlan(int64_t now_ns) {
    gcFinished();
    ExecutionPlan plan;
    plan.fresh_blocks_to_zero.resize(coordinator_.NumGroups());
    plan.repos_ops.swap(pending_repos_);

    int32_t token_budget = cfg_.max_scheduled_tokens;
    int32_t active_decodes = 0;
    Request* decode_blocker = nullptr;

    // 1. Decode phase (in mixed mode decodes run first so long prefills never starve streaming
    // clients).
    if (cfg_.enable_mixed_prefill_decode) {
      scheduleDecodes(plan, token_budget, active_decodes, decode_blocker, now_ns);
    }

    // 2. Apply 3-line pd_pacing cap on prefill budget when decode concurrency is high.
    int32_t prefill_budget = token_budget;
    if (cfg_.pd_pacing_min_decodes > 0 && active_decodes >= cfg_.pd_pacing_min_decodes) {
      const int32_t min_chunk = std::max(cfg_.prefix_granularity, coordinator_.ReplayWindowTokens() + 1);
      prefill_budget = std::min(prefill_budget, std::max(min_chunk, cfg_.pd_pacing_chunk_cap));
    }

    // 3. Prefill phase (readmissions -> resident chunks -> waiting ordered by sched_rank).
    // In non-mixed mode prefills always run first and alone; decodes take the round only if no
    // prefill scheduled.
    bool prefill_progressed = false;
    Request* capacity_blocker = nullptr;
    schedulePrefills(plan, prefill_budget, prefill_progressed, capacity_blocker, now_ns);

    // 4. Same-round Retract-and-Grant: fires only when no prefill made progress and an admission
    // failed. Must run BEFORE non-mixed decode fallback so a quiescent decode victim is not marked
    // in-flight first.
    if (!prefill_progressed && capacity_blocker != nullptr) {
      if (maybeRetractAndGrant(plan, capacity_blocker, prefill_budget, now_ns)) {
        prefill_progressed = true;
      }
    }

    // 5. Non-mixed decode fallback when no prefill scheduled.
    if (!cfg_.enable_mixed_prefill_decode && !prefill_progressed) {
      scheduleDecodes(plan, token_budget, active_decodes, decode_blocker, now_ns);
    }

    // 6. Decode-stall Retract-and-Grant: breaks deadlock when waiting==0 (or no prefill progressed)
    // and all decoding requests stalled for capacity.
    if (!prefill_progressed && active_decodes == 0 && decode_blocker != nullptr) {
      maybeRetractForDecode(plan, decode_blocker, token_budget, active_decodes, now_ns);
    }

    return plan;
  }

  // Single centralized feedback entry point (EventLoop tail).
  void Advance(const std::vector<ReqFinishedEvent>& events) {
    for (const auto& ev : events) {
      if (auto* fr = std::get_if<ForwardResultEvent>(&ev)) {
        auto it = req_id_map_.find(fr->request_id);
        if (it == req_id_map_.end())
          continue;
        Request& req = *it->second;
        auto* res = fsm::ResourcesOf(req.state);
        if (!res)
          continue;  // already aborted/finished
        const bool was_decoding = std::holds_alternative<fsm::Decoding>(req.state);
        res->LandForward();
        if (was_decoding && res->speculative_tokens > 0) {
          res->speculative_tokens = std::max(0, res->speculative_tokens - cfg_.decode_input_tokens);
        }
        // Deferred finish: an earlier step already finished while this speculative step was in
        // flight on GPU. Discard the extra sampled token and free pages once all in-flight land.
        if (res->finishing) {
          if (res->results_in_flight == 0) {
            publishRequest(req, req.NumComputedTokens());
            req.state = fsm::Finished{};
          }
          continue;
        }

        for (int32_t tok : fr->sampled_tokens) req.tokens.push_back(tok);

        const int32_t generated = req.GeneratedTokens();
        const bool done = fr->finished || (req.max_new_tokens > 0 && generated >= req.max_new_tokens) ||
                          (req.max_new_tokens == 0 && std::holds_alternative<fsm::PrefillDone>(req.state));
        if (done) {
          if (res->results_in_flight == 0) {
            publishRequest(req, req.NumComputedTokens());
            req.state = fsm::Finished{};  // RAII drops ReqPoolIndex + BlockTables
          } else {
            res->finishing = true;  // keep pages pinned until speculative GPU forward lands
          }
        } else if (std::holds_alternative<fsm::PrefillDone>(req.state) && !fr->sampled_tokens.empty()) {
          auto& pd = std::get<fsm::PrefillDone>(req.state);
          req.state = fsm::Decoding{std::move(pd.resources)};
        }
      } else if (auto* ab = std::get_if<AbortEvent>(&ev)) {
        auto it = req_id_map_.find(ab->request_id);
        if (it == req_id_map_.end())
          continue;
        it->second->state = fsm::Finished{};  // RAII drops all resources immediately
      }
    }
  }

  BlockPoolSnapshot Telemetry() const {
    BlockPoolSnapshot t;
    t.num_lcm_blocks = coordinator_.Pool().NumLcmBlocks();
    t.empty_lcm_blocks = coordinator_.Pool().NumEmptyLcmBlocks();
    t.occupied_slots = coordinator_.Pool().NumOccupiedSlots();
    t.cached_entries = coordinator_.Index().Size();
    t.req_pool_free = req_pool_.Available();
    for (const auto& r : requests_) {
      if (std::holds_alternative<fsm::Submitted>(r->state))
        ++t.waiting_requests;
      else if (std::holds_alternative<fsm::Retracted>(r->state))
        ++t.retracted_requests;
      else if (fsm::ResourcesOf(r->state))
        ++t.active_requests;
    }
    return t;
  }

  const CacheCoordinator& Coordinator() const noexcept { return coordinator_; }

 private:
  struct Request {
    std::string id;
    std::vector<int32_t> tokens;
    int32_t prompt_len{0};
    int32_t max_new_tokens{0};
    uint64_t ns{0};
    int64_t sched_rank{0};
    int32_t retraction_count{0};
    fsm::State state{fsm::Submitted{}};

    int32_t TotalTokens() const noexcept { return static_cast<int32_t>(tokens.size()); }
    int32_t GeneratedTokens() const noexcept { return TotalTokens() - prompt_len; }
    int32_t RemainingNewTokens() const noexcept { return std::max(0, max_new_tokens - GeneratedTokens()); }
    int32_t AdmissionHeadroom(int32_t safe_steps) const noexcept {
      return std::min(RemainingNewTokens(), safe_steps * (1 + retraction_count));
    }
    int32_t NumComputedTokens() const noexcept {
      if (auto* pf = std::get_if<fsm::Prefilling>(&state))
        return pf->window.begin + pf->window.size;
      if (auto* pd = std::get_if<fsm::PrefillDone>(&state))
        return pd->window.begin + pd->window.size;
      if (std::holds_alternative<fsm::Decoding>(state))
        return std::max(0, TotalTokens() - 1);
      return 0;
    }
  };

  void gcFinished() {
    for (auto it = requests_.begin(); it != requests_.end();) {
      if (std::holds_alternative<fsm::Finished>((*it)->state)) {
        req_id_map_.erase((*it)->id);
        it = requests_.erase(it);
      } else {
        ++it;
      }
    }
  }

  bool hasDecodingRequests() const noexcept {
    for (const auto& r : requests_) {
      if (std::holds_alternative<fsm::Decoding>(r->state) || std::holds_alternative<fsm::PrefillDone>(r->state))
        return true;
    }
    return false;
  }

  void publishRequest(Request& req, int32_t computed_tokens) {
    auto* res = fsm::ResourcesOf(req.state);
    if (!res)
      return;
    const int32_t full_pages = computed_tokens / cfg_.prefix_granularity;
    if (full_pages <= res->published_pages)
      return;
    if (full_pages > static_cast<int32_t>(res->prefix_hashes.size())) {
      uint64_t prev = res->prefix_hashes.empty() ? 0 : res->prefix_hashes.back();
      for (int32_t p = static_cast<int32_t>(res->prefix_hashes.size()); p < full_pages; ++p) {
        prev = HashPrefixBlock(
            prev, req.ns,
            std::span<const int32_t>(req.tokens).subspan(p * cfg_.prefix_granularity, cfg_.prefix_granularity));
        res->prefix_hashes.push_back(prev);
      }
    }
    coordinator_.Publish(req.ns, res->block_tables, res->prefix_hashes, computed_tokens, res->access_epoch,
                         res->published_pages);
    res->published_pages = full_pages;
  }

  void recordFresh(ExecutionPlan& plan, const AdmitOutcome& out) {
    for (size_t g = 0; g < out.fresh_block_ids.size(); ++g) {
      plan.fresh_blocks_to_zero[g].insert(plan.fresh_blocks_to_zero[g].end(), out.fresh_block_ids[g].begin(),
                                          out.fresh_block_ids[g].end());
    }
  }

  std::vector<SharedBlockIds> exportTables(const std::vector<BlockTable>& tables) const {
    std::vector<SharedBlockIds> out;
    out.reserve(tables.size());
    for (const auto& t : tables) {
      out.push_back(t.SnapshotIds());
    }
    return out;
  }

  // Chunk sizing: aligns intermediate chunks to prefix_granularity and enforces
  // ChunkKeepingFinalWindow (no final chunk shorter than replay window W).
  int32_t sizePrefillChunk(int32_t begin, int32_t total_prompt, int32_t budget_for_new) const {
    const int32_t remain = total_prompt - begin;
    if (remain <= 0 || budget_for_new <= 0)
      return 0;
    if (remain <= budget_for_new)
      return remain;  // completes prompt in one chunk

    int32_t take = budget_for_new;
    const int32_t w = coordinator_.ReplayWindowTokens();
    if (w > 0 && remain - take < w) {
      // Shorten chunk so at least W tokens remain for the final chunk.
      take = std::max(0, remain - w);
    }
    // Align intermediate chunk end to prefix_granularity when possible.
    const int32_t aligned_end = ((begin + take) / cfg_.prefix_granularity) * cfg_.prefix_granularity;
    if (aligned_end > begin)
      take = aligned_end - begin;
    return take;
  }

  int32_t continuationReserveTokens(uint32_t g, bool completes) const noexcept {
    if (!completes)
      return 0;
    const auto& grp = coordinator_.Group(g);
    const int32_t decode_horizon = (1 + cfg_.overlap_depth) * cfg_.decode_input_tokens;
    return grp.kind == AttnKind::kMambaState ? std::max(grp.block_granularity, decode_horizon) : decode_horizon;
  }

  std::vector<GroupDemand> buildPrefillDemands(const Request& req, int32_t chunk_end, bool completes,
                                               bool is_first_chunk, int32_t hit_tokens, int32_t replay_len,
                                               int32_t headroom) const {
    std::vector<GroupDemand> demands(coordinator_.NumGroups());
    const int32_t decode_horizon = (1 + cfg_.overlap_depth) * cfg_.decode_input_tokens;
    for (uint32_t g = 0; g < coordinator_.NumGroups(); ++g) {
      const auto& grp = coordinator_.Group(g);
      GroupDemand d;
      d.token_end = chunk_end;
      if (grp.kind == AttnKind::kFull) {
        if (is_first_chunk) {
          d.reserve_tokens = std::max(0, req.TotalTokens() - chunk_end) + decode_horizon + headroom;
        } else {
          d.reserve_tokens = continuationReserveTokens(g, completes);
        }
      } else if (grp.kind == AttnKind::kSlidingWindow) {
        d.reserve_tokens = continuationReserveTokens(g, completes);
        if (grp.replayable && is_first_chunk) {
          d.sparse_start_tok = hit_tokens - replay_len;
        }
      } else {
        // kMambaState: sparse suffix keeping the latest aligned checkpoint at `hit_tokens`
        // (slot `hit_tokens / bg - 1`); completing chunk reserves 1 growth block.
        if (is_first_chunk && hit_tokens > 0)
          d.sparse_start_tok = std::max(0, hit_tokens - grp.block_granularity);
        d.reserve_tokens = continuationReserveTokens(g, completes);
      }
      demands[g] = d;
    }
    return demands;
  }

  bool tryScheduleSingleDecode(Request& req, ExecutionPlan& plan, int32_t& token_budget, int32_t& active_decodes,
                               int64_t now_ns) {
    if (token_budget < cfg_.decode_input_tokens)
      return false;
    auto& dec = std::get<fsm::Decoding>(req.state);
    // 1. Publish newly completed confirmed prefix pages & reclaim expired SWA/Mamba slots.
    publishRequest(req, req.NumComputedTokens());
    coordinator_.ReclaimExpired(dec.resources.block_tables, req.NumComputedTokens());

    // 2. Effective sequence length includes any speculative decode token already in flight on GPU.
    const int32_t effective_seq_len = req.TotalTokens() + dec.resources.speculative_tokens;

    // 3. Fast path: consume reserved headroom in place without calling Admit.
    bool needs_alloc = false;
    for (const auto& bt : dec.resources.block_tables) {
      if (bt.available_tokens < cfg_.decode_input_tokens) {
        needs_alloc = true;
        break;
      }
    }
    if (!needs_alloc) {
      for (auto& bt : dec.resources.block_tables) bt.available_tokens -= cfg_.decode_input_tokens;
    } else {
      std::vector<GroupDemand> demands(coordinator_.NumGroups());
      for (uint32_t g = 0; g < coordinator_.NumGroups(); ++g) {
        demands[g].token_end = effective_seq_len;
        demands[g].reserve_tokens = cfg_.decode_input_tokens;
      }
      auto out =
          coordinator_.Admit(req.ns, nullptr, dec.resources.block_tables, demands, dec.resources.access_epoch, now_ns);
      if (!out)
        return false;  // stalled for capacity
      recordFresh(plan, *out);
    }

    const bool from_inflight = (dec.resources.results_in_flight > 0);
    dec.resources.TrackForward();
    dec.resources.speculative_tokens += cfg_.decode_input_tokens;
    token_budget -= cfg_.decode_input_tokens;
    ++active_decodes;
    plan.decodes.push_back(ScheduledDecode{
        .request_id = req.id,
        .req_pool_index = dec.resources.req_pool_index.slot(),
        .seq_len = effective_seq_len,
        .last_token_id = req.tokens.back(),
        .input_from_inflight = from_inflight,
        .block_tables = exportTables(dec.resources.block_tables),
    });
    return true;
  }

  /**
   * @brief 每个处于 Decoding 状态的请求都会尝试占用一个 decode 输入预算
   */
  void scheduleDecodes(ExecutionPlan& plan, int32_t& token_budget, int32_t& active_decodes, Request*& decode_blocker,
                       int64_t now_ns) {
    for (auto& rptr : requests_) {
      Request& req = *rptr;
      if (!std::holds_alternative<fsm::Decoding>(req.state))
        continue;
      if (token_budget < cfg_.decode_input_tokens)
        break;
      auto& dec = std::get<fsm::Decoding>(req.state);
      if (dec.resources.finishing || dec.resources.results_in_flight > cfg_.overlap_depth)
        continue;
      if (!tryScheduleSingleDecode(req, plan, token_budget, active_decodes, now_ns)) {
        if (!decode_blocker)
          decode_blocker = &req;
      }
    }
  }

  bool tryScheduleFirstChunk(Request& req, ExecutionPlan& plan, int32_t& prefill_budget, bool& wait_next_chunk,
                             int64_t now_ns) {
    if (req_pool_.Available() == 0)
      return false;
    const int32_t total = req.TotalTokens();
    // Leave at least 1 token to forward (so decode gets a sampled token).
    const int32_t max_hit = std::max(0, total - 1);
    ProbeResult probe = coordinator_.ProbePrefix(req.ns, req.tokens, max_hit);
    const int32_t replay = coordinator_.ReplayTokens(probe.hit_tokens);
    const int32_t budget_for_new = prefill_budget - replay;
    const int32_t chunk = sizePrefillChunk(probe.hit_tokens, total, budget_for_new);
    if (chunk <= 0)
      return false;

    const int32_t chunk_end = probe.hit_tokens + chunk;
    const bool completes = (chunk_end == total);
    const int32_t headroom = req.AdmissionHeadroom(cfg_.retraction_safe_steps);
    auto demands = buildPrefillDemands(req, chunk_end, completes, true, probe.hit_tokens, replay, headroom);

    auto slot = req_pool_.Acquire();
    if (!slot)
      return false;
    std::vector<BlockTable> tables(coordinator_.NumGroups());
    const uint64_t ep = coordinator_.NextEpoch();
    auto out = coordinator_.Admit(req.ns, &probe, tables, demands, ep, now_ns);
    if (!out)
      return false;  // RAII drops `slot` and `tables` cleanly

    recordFresh(plan, *out);
    fsm::ForwardResources res;
    res.req_pool_index = std::move(*slot);
    res.block_tables = std::move(tables);
    const int32_t hit_pages = probe.hit_tokens / cfg_.prefix_granularity;
    res.prefix_hashes.assign(probe.hashes.begin(), probe.hashes.begin() + hit_pages);
    res.published_pages = hit_pages;
    res.access_epoch = ep;
    res.admitted_remaining_new_tokens = req.RemainingNewTokens();
    res.prepaid_headroom = headroom;
    res.TrackForward();

    fsm::TokenWindow win{probe.hit_tokens, chunk, replay};
    const int32_t input_begin = win.begin - win.replay;
    const int32_t input_len = win.size + win.replay;
    std::vector<int32_t> input_ids(req.tokens.begin() + input_begin, req.tokens.begin() + input_begin + input_len);

    plan.prefills.push_back(ScheduledPrefill{
        .request_id = req.id,
        .req_pool_index = res.req_pool_index.slot(),
        .already_scheduled_len = input_begin,
        .extend_len = input_len,
        .replay_len = win.replay,
        .input_ids = std::move(input_ids),
        .block_tables = exportTables(res.block_tables),
    });
    prefill_budget -= input_len;
    if (completes) {
      req.state = fsm::PrefillDone{std::move(res), win};
    } else {
      req.state = fsm::Prefilling{std::move(res), win};
      wait_next_chunk = true;
    }
    return true;
  }

  bool tryScheduleNextChunk(Request& req, ExecutionPlan& plan, int32_t& prefill_budget, bool& wait_next_chunk,
                            int64_t now_ns) {
    auto& pf = std::get<fsm::Prefilling>(req.state);
    const int32_t begin = pf.window.begin + pf.window.size;
    publishRequest(req, begin);
    coordinator_.ReclaimExpired(pf.resources.block_tables, begin);

    const int32_t total = req.TotalTokens();
    const int32_t chunk = sizePrefillChunk(begin, total, prefill_budget);
    if (chunk <= 0) {
      wait_next_chunk = true;
      return false;
    }

    const int32_t chunk_end = begin + chunk;
    const bool completes = (chunk_end == total);

    // Fast path: if every group's existing block table already covers `chunk_end + reserve`,
    // update `available_tokens` in place and skip `Admit()` (mirrors `scheduleDecodes`).
    bool needs_alloc = false;
    for (uint32_t g = 0; g < coordinator_.NumGroups(); ++g) {
      const int32_t covered = pf.resources.block_tables[g].NumSlots() * coordinator_.Group(g).block_granularity;
      if (covered < chunk_end + continuationReserveTokens(g, completes)) {
        needs_alloc = true;
        break;
      }
    }
    if (!needs_alloc) {
      for (uint32_t g = 0; g < coordinator_.NumGroups(); ++g) {
        const int32_t covered = pf.resources.block_tables[g].NumSlots() * coordinator_.Group(g).block_granularity;
        pf.resources.block_tables[g].available_tokens = covered - chunk_end;
      }
    } else {
      auto demands = buildPrefillDemands(req, chunk_end, completes, false, 0, 0, 0);
      auto out =
          coordinator_.Admit(req.ns, nullptr, pf.resources.block_tables, demands, pf.resources.access_epoch, now_ns);
      if (!out)
        return false;
      recordFresh(plan, *out);
    }

    pf.resources.TrackForward();
    fsm::TokenWindow win{begin, chunk, 0};
    std::vector<int32_t> input_ids(req.tokens.begin() + begin, req.tokens.begin() + chunk_end);
    plan.prefills.push_back(ScheduledPrefill{
        .request_id = req.id,
        .req_pool_index = pf.resources.req_pool_index.slot(),
        .already_scheduled_len = begin,
        .extend_len = chunk,
        .replay_len = 0,
        .input_ids = std::move(input_ids),
        .block_tables = exportTables(pf.resources.block_tables),
    });
    prefill_budget -= chunk;
    if (completes) {
      req.state = fsm::PrefillDone{std::move(pf.resources), win};
    } else {
      pf.window = win;
      wait_next_chunk = true;
    }
    return true;
  }

  void schedulePrefills(ExecutionPlan& plan, int32_t& prefill_budget, bool& progressed, Request*& capacity_blocker,
                        int64_t now_ns) {
    bool wait_next_chunk = false;

    // Phase A: Readmit at most one Retracted request (resumes_generation first, then oldest
    // retraction_epoch).
    Request* best_retracted = nullptr;
    for (auto& rptr : requests_) {
      if (auto* ret = std::get_if<fsm::Retracted>(&rptr->state)) {
        if (!best_retracted) {
          best_retracted = rptr.get();
          continue;
        }
        const auto& cur = std::get<fsm::Retracted>(best_retracted->state);
        if (std::tuple{!ret->resumes_generation, ret->retraction_epoch} <
            std::tuple{!cur.resumes_generation, cur.retraction_epoch}) {
          best_retracted = rptr.get();
        }
      }
    }
    if (best_retracted) {
      if (tryScheduleFirstChunk(*best_retracted, plan, prefill_budget, wait_next_chunk, now_ns)) {
        progressed = true;
      } else {
        // Readmission that doesn't fit waits (never triggers retraction -> no ping-pong).
        return;
      }
      if (wait_next_chunk)
        return;
    }

    // Phase B: Resident incomplete Prefilling chunks.
    for (auto& rptr : requests_) {
      if (!std::holds_alternative<fsm::Prefilling>(rptr->state))
        continue;
      if (tryScheduleNextChunk(*rptr, plan, prefill_budget, wait_next_chunk, now_ns)) {
        progressed = true;
      } else if (!capacity_blocker && prefill_budget > 0) {
        capacity_blocker = rptr.get();
      }
      if (wait_next_chunk || capacity_blocker)
        return;
    }

    // Phase C: Waiting Submitted requests ordered by `sched_rank` (default FIFO).
    std::vector<Request*> waiting;
    for (auto& rptr : requests_)
      if (std::holds_alternative<fsm::Submitted>(rptr->state))
        waiting.push_back(rptr.get());
    std::stable_sort(waiting.begin(), waiting.end(),
                     [](const Request* a, const Request* b) { return a->sched_rank < b->sched_rank; });

    for (Request* r : waiting) {
      if (prefill_budget <= 0)
        break;
      if (tryScheduleFirstChunk(*r, plan, prefill_budget, wait_next_chunk, now_ns)) {
        progressed = true;
      } else {
        if (!capacity_blocker)
          capacity_blocker = r;
        break;
      }
      if (wait_next_chunk)
        break;
    }
  }

  bool hasAnyInFlight() const noexcept {
    for (const auto& rptr : requests_) {
      const auto* res = fsm::ResourcesOf(rptr->state);
      if (res && res->results_in_flight > 0)
        return true;
    }
    return false;
  }

  Request* chooseVictim(const Request* exclude, bool allow_exempt = false) const {
    // Tier 1: incomplete prefills (largest first). Tier 2: decodes (fewest generated tokens first).
    // Always exempt: any request with results_in_flight > 0 (never corrupt in-flight GPU pages).
    // Normally exempt: ReserveCoversGeneration() (relaxed only as last-resort deadlock breaker).
    Request* best = nullptr;
    std::tuple<int, int32_t> best_key{};
    for (const auto& rptr : requests_) {
      const Request* r = rptr.get();
      if (r == exclude)
        continue;
      const auto* res = fsm::ResourcesOf(r->state);
      if (!res || res->results_in_flight > 0 || (!allow_exempt && res->ReserveCoversGeneration()))
        continue;
      const bool is_incomplete_pf = std::holds_alternative<fsm::Prefilling>(r->state);
      std::tuple<int, int32_t> key =
          is_incomplete_pf ? std::tuple{0, -r->NumComputedTokens()} : std::tuple{1, r->GeneratedTokens()};
      if (!best || key < best_key) {
        best = const_cast<Request*>(r);
        best_key = key;
      }
    }
    return best;
  }

  bool maybeRetractForDecode(ExecutionPlan& plan, Request* blocker, int32_t& token_budget, int32_t& active_decodes,
                             int64_t now_ns) {
    while (true) {
      Request* victim = chooseVictim(blocker, /*allow_exempt=*/false);
      if (!victim) {
        if (hasAnyInFlight())
          return false;  // wait for in-flight forwards to land rather than killing busy pages
        victim = chooseVictim(blocker, /*allow_exempt=*/true);
        if (!victim) {
          const auto* bres = fsm::ResourcesOf(blocker->state);
          if (!bres || bres->results_in_flight > 0)
            return false;
          victim = blocker;
        }
      }
      publishRequest(*victim, victim->NumComputedTokens());
      const bool resumes = victim->GeneratedTokens() > 0;
      victim->retraction_count += 1;
      victim->state = fsm::Retracted{++retraction_epoch_, resumes};
      plan.retracted_ids.push_back(victim->id);
      if (victim == blocker)
        return true;
      if (tryScheduleSingleDecode(*blocker, plan, token_budget, active_decodes, now_ns))
        return true;
    }
  }

  bool maybeRetractAndGrant(ExecutionPlan& plan, Request* blocker, int32_t& prefill_budget, int64_t now_ns) {
    while (Request* victim = chooseVictim(blocker)) {
      publishRequest(*victim, victim->NumComputedTokens());
      const bool resumes = victim->GeneratedTokens() > 0;
      victim->retraction_count += 1;
      victim->state = fsm::Retracted{++retraction_epoch_, resumes};  // RAII frees victim's blocks + slot
      plan.retracted_ids.push_back(victim->id);

      bool holds = false;
      const bool granted = std::holds_alternative<fsm::Prefilling>(blocker->state)
                               ? tryScheduleNextChunk(*blocker, plan, prefill_budget, holds, now_ns)
                               : tryScheduleFirstChunk(*blocker, plan, prefill_budget, holds, now_ns);
      if (granted)
        return true;
    }
    return false;
  }

  SchedulerConfig cfg_;
  CacheCoordinator coordinator_;
  fsm::ReqPoolAllocator req_pool_;
  std::vector<std::unique_ptr<Request>> requests_;
  std::unordered_map<std::string, Request*> req_id_map_;
  std::vector<RepositionOp> pending_repos_;
  int64_t submit_seq_{0};
  int64_t retraction_epoch_{0};
};

}  // namespace miniinfer
