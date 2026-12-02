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
    int32_t prefix_granularity{16};
    int32_t max_scheduled_tokens{2048};
    int32_t max_batch_size{64};
    int32_t num_lcm_blocks{64};
    int32_t decode_input_tokens{1};
    int32_t retraction_safe_steps{64};
    int32_t pd_pacing_min_decodes{0};       // 0 = disabled
    int32_t pd_pacing_chunk_cap{256};
    bool enable_mixed_prefill_decode{true};
    std::vector<CacheGroupConfig> cache_groups;
};

struct RequestSpec {
    std::string request_id;
    std::vector<int32_t> tokens;
    int32_t max_new_tokens{16};
    uint64_t namespace_id{0};               // cache_salt hash (0 = public)
    std::optional<int64_t> sched_rank;      // smaller schedules earlier; nullopt = FIFO submission order
};

struct ScheduledPrefill {
    std::string request_id;
    int32_t req_pool_index{0};
    int32_t already_scheduled_len{0};       // begin - replay
    int32_t extend_len{0};                  // size + replay
    int32_t replay_len{0};                  // > 0 only on SWA replayable first chunk after prefix hit
    std::vector<int32_t> input_ids;
    std::vector<std::vector<int32_t>> block_tables;
};

struct ScheduledDecode {
    std::string request_id;
    int32_t req_pool_index{0};
    int32_t seq_len{0};
    int32_t last_token_id{0};
    std::vector<std::vector<int32_t>> block_tables;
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
    std::vector<int32_t> sampled_tokens;    // empty for intermediate prefill chunks
    bool finished{false};
};

struct AbortEvent {
    std::string request_id;
};

using FeedbackEvent = std::variant<ForwardResultEvent, AbortEvent>;

struct TelemetrySnapshot {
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
    static int32_t SingleRequestGroupBlocks(const SchedulerConfig& cfg, uint32_t g, int32_t prompt_len) {
        const auto& grp = cfg.cache_groups[g];
        const int32_t bg = grp.block_granularity;
        if (grp.kind == AttnKind::kFull) {
            return (prompt_len + cfg.decode_input_tokens + bg - 1) / bg;
        }
        if (grp.kind == AttnKind::kSlidingWindow) {
            const int32_t resident = std::min(grp.sliding_window_tokens, prompt_len) + cfg.decode_input_tokens;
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
        Require(!by_id_.count(spec.request_id), "duplicate request_id");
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

        by_id_[req->id] = req.get();
        requests_.push_back(std::move(req));
    }

    void SetNamespaceMeta(uint64_t ns, const NamespaceMeta& meta) { coordinator_.SetNamespaceMeta(ns, meta); }
    NamespaceMeta GetNamespaceMeta(uint64_t ns) const { return coordinator_.GetNamespaceMeta(ns); }

    bool RequestReposition(uint64_t src_ns, std::span<const int32_t> src_tokens,
                           const std::vector<int32_t>& keep_positions, uint64_t dst_ns,
                           bool reclaim_source, int64_t now_ns) {
        auto ops = coordinator_.BuildReposition(src_ns, src_tokens, keep_positions, dst_ns, reclaim_source, now_ns);
        if (!ops) return false;
        for (auto& op : *ops) pending_repos_.push_back(std::move(op));
        return true;
    }

    ExecutionPlan NextExecutionPlan(int64_t now_ns) {
        gcFinished();
        ExecutionPlan plan;
        plan.fresh_blocks_to_zero.resize(coordinator_.NumGroups());
        plan.repos_ops.swap(pending_repos_);

        int32_t token_budget = cfg_.max_scheduled_tokens;
        int32_t active_decodes = 0;

        // 1. Decode phase (in mixed mode decodes run first so long prefills never starve streaming clients).
        if (cfg_.enable_mixed_prefill_decode) {
            scheduleDecodes(plan, token_budget, active_decodes, now_ns);
        }

        // 2. Apply 3-line pd_pacing cap on prefill budget when decode concurrency is high.
        int32_t prefill_budget = token_budget;
        if (cfg_.pd_pacing_min_decodes > 0 && active_decodes >= cfg_.pd_pacing_min_decodes) {
            const int32_t min_chunk = std::max(cfg_.prefix_granularity, coordinator_.ReplayWindowTokens() + 1);
            prefill_budget = std::min(prefill_budget, std::max(min_chunk, cfg_.pd_pacing_chunk_cap));
        }

        // 3. Prefill phase (readmissions -> resident chunks -> waiting ordered by sched_rank).
        // In non-mixed mode prefills always run first and alone; decodes take the round only if no prefill scheduled.
        bool prefill_progressed = false;
        Request* capacity_blocker = nullptr;
        schedulePrefills(plan, prefill_budget, prefill_progressed, capacity_blocker, now_ns);

        // 4. Same-round Retract-and-Grant: fires only when no prefill made progress and an admission failed.
        // Must run BEFORE non-mixed decode fallback so a quiescent decode victim is not marked in-flight first.
        if (!prefill_progressed && capacity_blocker != nullptr) {
            if (maybeRetractAndGrant(plan, capacity_blocker, prefill_budget, now_ns)) {
                prefill_progressed = true;
            }
        }

        // 5. Non-mixed decode fallback when no prefill scheduled.
        if (!cfg_.enable_mixed_prefill_decode && !prefill_progressed) {
            scheduleDecodes(plan, token_budget, active_decodes, now_ns);
        }

        return plan;
    }

    // Single centralized feedback entry point (EventLoop tail).
    void Advance(const std::vector<FeedbackEvent>& events) {
        for (const auto& ev : events) {
            if (auto* fr = std::get_if<ForwardResultEvent>(&ev)) {
                auto it = by_id_.find(fr->request_id);
                if (it == by_id_.end()) continue;
                Request& req = *it->second;
                auto* res = fsm::ResourcesOf(req.state);
                if (!res) continue;  // already aborted/finished
                res->LandForward();
                for (int32_t tok : fr->sampled_tokens) req.tokens.push_back(tok);

                const int32_t generated = req.GeneratedTokens();
                const bool done = fr->finished || (req.max_new_tokens > 0 && generated >= req.max_new_tokens) ||
                                  (req.max_new_tokens == 0 && std::holds_alternative<fsm::PrefillDone>(req.state));
                if (done) {
                    publishRequest(req, req.NumComputedTokens());
                    req.state = fsm::Finished{};  // RAII drops ReqPoolIndex + BlockTables
                } else if (std::holds_alternative<fsm::PrefillDone>(req.state) && !fr->sampled_tokens.empty()) {
                    auto& pd = std::get<fsm::PrefillDone>(req.state);
                    req.state = fsm::Decoding{std::move(pd.resources)};
                }
            } else if (auto* ab = std::get_if<AbortEvent>(&ev)) {
                auto it = by_id_.find(ab->request_id);
                if (it == by_id_.end()) continue;
                it->second->state = fsm::Finished{};  // RAII drops all resources immediately
            }
        }
    }

    TelemetrySnapshot Telemetry() const {
        TelemetrySnapshot t;
        t.num_lcm_blocks = coordinator_.Pool().NumLcmBlocks();
        t.empty_lcm_blocks = coordinator_.Pool().NumEmptyLcmBlocks();
        t.occupied_slots = coordinator_.Pool().NumOccupiedSlots();
        t.cached_entries = coordinator_.Index().Size();
        t.req_pool_free = req_pool_.Available();
        for (const auto& r : requests_) {
            if (std::holds_alternative<fsm::Submitted>(r->state)) ++t.waiting_requests;
            else if (std::holds_alternative<fsm::Retracted>(r->state)) ++t.retracted_requests;
            else if (fsm::ResourcesOf(r->state)) ++t.active_requests;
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
            if (auto* pf = std::get_if<fsm::Prefilling>(&state)) return pf->window.begin + pf->window.size;
            if (auto* pd = std::get_if<fsm::PrefillDone>(&state)) return pd->window.begin + pd->window.size;
            if (std::holds_alternative<fsm::Decoding>(state)) return std::max(0, TotalTokens() - 1);
            return 0;
        }
    };

    void gcFinished() {
        for (auto it = requests_.begin(); it != requests_.end();) {
            if (std::holds_alternative<fsm::Finished>((*it)->state)) {
                by_id_.erase((*it)->id);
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
        if (!res) return;
        const int32_t full_pages = computed_tokens / cfg_.prefix_granularity;
        if (full_pages > static_cast<int32_t>(res->prefix_hashes.size())) {
            uint64_t prev = res->prefix_hashes.empty() ? 0 : res->prefix_hashes.back();
            for (int32_t p = static_cast<int32_t>(res->prefix_hashes.size()); p < full_pages; ++p) {
                prev = HashPrefixBlock(prev, req.ns,
                                       std::span<const int32_t>(req.tokens).subspan(p * cfg_.prefix_granularity, cfg_.prefix_granularity));
                res->prefix_hashes.push_back(prev);
            }
        }
        coordinator_.Publish(req.ns, res->block_tables, res->prefix_hashes, computed_tokens, res->access_epoch);
    }

    void recordFresh(ExecutionPlan& plan, const AdmitOutcome& out) {
        for (size_t g = 0; g < out.fresh_block_ids.size(); ++g) {
            plan.fresh_blocks_to_zero[g].insert(plan.fresh_blocks_to_zero[g].end(),
                                                out.fresh_block_ids[g].begin(), out.fresh_block_ids[g].end());
        }
    }

    std::vector<std::vector<int32_t>> exportTables(const std::vector<BlockTable>& tables) const {
        std::vector<std::vector<int32_t>> out;
        out.reserve(tables.size());
        for (uint32_t g = 0; g < tables.size(); ++g) {
            out.push_back(tables[g].ExportIds(coordinator_.Pool().Packing(g)));
        }
        return out;
    }

    // Chunk sizing: aligns intermediate chunks to prefix_granularity and enforces
    // ChunkKeepingFinalWindow (no final chunk shorter than replay window W).
    int32_t sizePrefillChunk(int32_t begin, int32_t total_prompt, int32_t budget_for_new) const {
        const int32_t remain = total_prompt - begin;
        if (remain <= 0 || budget_for_new <= 0) return 0;
        if (remain <= budget_for_new) return remain;  // completes prompt in one chunk

        int32_t take = budget_for_new;
        const int32_t w = coordinator_.ReplayWindowTokens();
        if (w > 0 && remain - take < w) {
            // Shorten chunk so at least W tokens remain for the final chunk.
            take = std::max(0, remain - w);
        }
        // Align intermediate chunk end to prefix_granularity when possible.
        const int32_t aligned_end = ((begin + take) / cfg_.prefix_granularity) * cfg_.prefix_granularity;
        if (aligned_end > begin) take = aligned_end - begin;
        return take;
    }

    std::vector<GroupDemand> buildPrefillDemands(const Request& req, int32_t chunk_end, bool completes,
                                                 bool is_first_chunk, int32_t hit_tokens, int32_t replay_len,
                                                 int32_t headroom) const {
        std::vector<GroupDemand> demands(coordinator_.NumGroups());
        for (uint32_t g = 0; g < coordinator_.NumGroups(); ++g) {
            const auto& grp = coordinator_.Group(g);
            GroupDemand d;
            d.token_end = chunk_end;
            if (grp.kind == AttnKind::kFull) {
                if (is_first_chunk) {
                    d.reserve_tokens = std::max(0, req.TotalTokens() - chunk_end) + cfg_.decode_input_tokens + headroom;
                } else if (completes) {
                    d.reserve_tokens = cfg_.decode_input_tokens;
                }
            } else if (grp.kind == AttnKind::kSlidingWindow) {
                d.reserve_tokens = completes ? cfg_.decode_input_tokens : 0;
                if (grp.replayable && is_first_chunk) {
                    d.sparse_start_tok = hit_tokens - replay_len;
                }
            } else {
                // kMambaState: sparse suffix from latest aligned checkpoint; completing chunk reserves 1 growth block.
                if (is_first_chunk && hit_tokens > 0) d.sparse_start_tok = hit_tokens;
                d.reserve_tokens = completes ? std::max(grp.block_granularity, cfg_.decode_input_tokens) : 0;
            }
            demands[g] = d;
        }
        return demands;
    }

    void scheduleDecodes(ExecutionPlan& plan, int32_t& token_budget, int32_t& active_decodes, int64_t now_ns) {
        for (auto& rptr : requests_) {
            Request& req = *rptr;
            if (!std::holds_alternative<fsm::Decoding>(req.state)) continue;
            if (token_budget < cfg_.decode_input_tokens) break;
            auto& dec = std::get<fsm::Decoding>(req.state);

            // Publish newly completed prefix pages and reclaim expired SWA/Mamba slots.
            publishRequest(req, req.NumComputedTokens());
            coordinator_.ReclaimExpired(dec.resources.block_tables, req.NumComputedTokens());

            // Fast path: consume reserved headroom in place without calling Admit.
            bool needs_alloc = false;
            for (const auto& bt : dec.resources.block_tables) {
                if (bt.available_tokens < cfg_.decode_input_tokens) { needs_alloc = true; break; }
            }
            if (!needs_alloc) {
                for (auto& bt : dec.resources.block_tables) bt.available_tokens -= cfg_.decode_input_tokens;
            } else {
                std::vector<GroupDemand> demands(coordinator_.NumGroups());
                for (uint32_t g = 0; g < coordinator_.NumGroups(); ++g) {
                    demands[g].token_end = req.TotalTokens();
                    demands[g].reserve_tokens = cfg_.decode_input_tokens;
                }
                auto out = coordinator_.Admit(req.ns, nullptr, dec.resources.block_tables, demands,
                                              dec.resources.access_epoch, now_ns);
                if (!out) continue;  // stalled; victim/retraction handles if prefill also stalls
                recordFresh(plan, *out);
            }

            dec.resources.TrackForward();
            token_budget -= cfg_.decode_input_tokens;
            ++active_decodes;
            plan.decodes.push_back(ScheduledDecode{
                .request_id = req.id,
                .req_pool_index = dec.resources.req_pool_index.slot(),
                .seq_len = req.TotalTokens(),
                .last_token_id = req.tokens.back(),
                .block_tables = exportTables(dec.resources.block_tables),
            });
        }
    }

    bool tryScheduleFirstChunk(Request& req, ExecutionPlan& plan, int32_t& prefill_budget,
                               bool& holds_line, int64_t now_ns) {
        if (req_pool_.Available() == 0) return false;
        const int32_t total = req.TotalTokens();
        // Leave at least 1 token to forward (so decode gets a sampled token).
        const int32_t max_hit = std::max(0, total - 1);
        ProbeResult probe = coordinator_.ProbePrefix(req.ns, req.tokens, max_hit);
        const int32_t replay = coordinator_.ReplayTokens(probe.hit_tokens);
        const int32_t budget_for_new = prefill_budget - replay;
        const int32_t chunk = sizePrefillChunk(probe.hit_tokens, total, budget_for_new);
        if (chunk <= 0) return false;

        const int32_t chunk_end = probe.hit_tokens + chunk;
        const bool completes = (chunk_end == total);
        const int32_t headroom = req.AdmissionHeadroom(cfg_.retraction_safe_steps);
        auto demands = buildPrefillDemands(req, chunk_end, completes, true, probe.hit_tokens, replay, headroom);

        auto slot = req_pool_.Acquire();
        if (!slot) return false;
        std::vector<BlockTable> tables(coordinator_.NumGroups());
        const uint64_t ep = coordinator_.NextEpoch();
        auto out = coordinator_.Admit(req.ns, &probe, tables, demands, ep, now_ns);
        if (!out) return false;  // RAII drops `slot` and `tables` cleanly

        recordFresh(plan, *out);
        fsm::ForwardResources res;
        res.req_pool_index = std::move(*slot);
        res.block_tables = std::move(tables);
        res.prefix_hashes.assign(probe.hashes.begin(),
                                 probe.hashes.begin() + (probe.hit_tokens / cfg_.prefix_granularity));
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
            holds_line = true;
        }
        return true;
    }

    bool tryScheduleNextChunk(Request& req, ExecutionPlan& plan, int32_t& prefill_budget,
                              bool& holds_line, int64_t now_ns) {
        auto& pf = std::get<fsm::Prefilling>(req.state);
        const int32_t begin = pf.window.begin + pf.window.size;
        publishRequest(req, begin);
        coordinator_.ReclaimExpired(pf.resources.block_tables, begin);

        const int32_t total = req.TotalTokens();
        const int32_t chunk = sizePrefillChunk(begin, total, prefill_budget);
        if (chunk <= 0) { holds_line = true; return false; }

        const int32_t chunk_end = begin + chunk;
        const bool completes = (chunk_end == total);
        auto demands = buildPrefillDemands(req, chunk_end, completes, false, 0, 0, 0);
        auto out = coordinator_.Admit(req.ns, nullptr, pf.resources.block_tables, demands,
                                      pf.resources.access_epoch, now_ns);
        if (!out) return false;

        recordFresh(plan, *out);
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
            holds_line = true;
        }
        return true;
    }

    void schedulePrefills(ExecutionPlan& plan, int32_t& prefill_budget,
                          bool& progressed, Request*& capacity_blocker, int64_t now_ns) {
        bool holds_line = false;

        // Phase A: Readmit at most one Retracted request (resumes_generation first, then oldest retraction_epoch).
        Request* best_retracted = nullptr;
        for (auto& rptr : requests_) {
            if (auto* ret = std::get_if<fsm::Retracted>(&rptr->state)) {
                if (!best_retracted) { best_retracted = rptr.get(); continue; }
                const auto& cur = std::get<fsm::Retracted>(best_retracted->state);
                if (std::tuple{!ret->resumes_generation, ret->retraction_epoch} <
                    std::tuple{!cur.resumes_generation, cur.retraction_epoch}) {
                    best_retracted = rptr.get();
                }
            }
        }
        if (best_retracted) {
            if (tryScheduleFirstChunk(*best_retracted, plan, prefill_budget, holds_line, now_ns)) {
                progressed = true;
            } else {
                // Readmission that doesn't fit waits (never triggers retraction -> no ping-pong).
                return;
            }
            if (holds_line) return;
        }

        // Phase B: Resident incomplete Prefilling chunks.
        for (auto& rptr : requests_) {
            if (!std::holds_alternative<fsm::Prefilling>(rptr->state)) continue;
            if (tryScheduleNextChunk(*rptr, plan, prefill_budget, holds_line, now_ns)) {
                progressed = true;
            } else if (!capacity_blocker && prefill_budget > 0) {
                capacity_blocker = rptr.get();
            }
            if (holds_line || capacity_blocker) return;
        }

        // Phase C: Waiting Submitted requests ordered by `sched_rank` (default FIFO).
        std::vector<Request*> waiting;
        for (auto& rptr : requests_)
            if (std::holds_alternative<fsm::Submitted>(rptr->state)) waiting.push_back(rptr.get());
        std::stable_sort(waiting.begin(), waiting.end(),
                         [](const Request* a, const Request* b) { return a->sched_rank < b->sched_rank; });

        for (Request* r : waiting) {
            if (prefill_budget <= 0) break;
            if (tryScheduleFirstChunk(*r, plan, prefill_budget, holds_line, now_ns)) {
                progressed = true;
            } else {
                if (!capacity_blocker) capacity_blocker = r;
                break;
            }
            if (holds_line) break;
        }
    }

    Request* chooseVictim(const Request* exclude) const {
        // Tier 1: incomplete prefills (largest first). Tier 2: decodes (fewest generated tokens first).
        // Exempt: any request with results_in_flight > 0 or ReserveCoversGeneration().
        Request* best = nullptr;
        std::tuple<int, int32_t> best_key{};
        for (const auto& rptr : requests_) {
            const Request* r = rptr.get();
            if (r == exclude) continue;
            const auto* res = fsm::ResourcesOf(r->state);
            if (!res || res->results_in_flight > 0 || res->ReserveCoversGeneration()) continue;
            const bool is_incomplete_pf = std::holds_alternative<fsm::Prefilling>(r->state);
            std::tuple<int, int32_t> key = is_incomplete_pf
                                               ? std::tuple{0, -r->NumComputedTokens()}
                                               : std::tuple{1, r->GeneratedTokens()};
            if (!best || key < best_key) { best = const_cast<Request*>(r); best_key = key; }
        }
        return best;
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
            if (granted) return true;
        }
        return false;
    }

    SchedulerConfig cfg_;
    CacheCoordinator coordinator_;
    fsm::ReqPoolAllocator req_pool_;
    std::vector<std::unique_ptr<Request>> requests_;
    std::unordered_map<std::string, Request*> by_id_;
    std::vector<RepositionOp> pending_repos_;
    int64_t submit_seq_{0};
    int64_t retraction_epoch_{0};
};

}  // namespace miniinfer
