// Thin pybind11 binding using PyTorch's bundled pybind11 headers (zero libtorch linkage).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "scheduler/scheduler.h"

namespace py = pybind11;
using namespace miniinfer;

namespace {
py::list exportBlockTablesAsNumpy(const std::vector<SharedBlockIds>& tables) {
  static const int32_t kEmpty = 0;
  py::list out;
  for (const auto& t : tables) {
    auto holder = std::make_unique<std::shared_ptr<const std::vector<int32_t>>>(t.storage);
    const auto* vec = holder->get();
    const py::ssize_t n = vec ? static_cast<py::ssize_t>(vec->size()) : 0;
    const int32_t* ptr = (vec && !vec->empty()) ? vec->data() : &kEmpty;
    py::capsule base(holder.get(),
                     [](void* p) { delete static_cast<std::shared_ptr<const std::vector<int32_t>>*>(p); });
    holder.release();
    auto arr = py::array_t<int32_t>({n}, {sizeof(int32_t)}, ptr, base);
    py::detail::array_proxy(arr.ptr())->flags &= ~py::detail::npy_api::NPY_ARRAY_WRITEABLE_;
    out.append(std::move(arr));
  }
  return out;
}
}  // namespace

PYBIND11_MODULE(miniinfer_scheduler, m) {
  m.doc() = "MiniInfer C++20 control plane (LCM BlockPool + Type-State FSM + Agentic eviction)";

  py::enum_<AttnKind>(m, "AttnKind")
      .value("Full", AttnKind::kFull)
      .value("SlidingWindow", AttnKind::kSlidingWindow)
      .value("MambaState", AttnKind::kMambaState);

  py::class_<CacheGroupConfig>(m, "CacheGroupConfig")
      .def(py::init<>())
      .def_readwrite("kind", &CacheGroupConfig::kind)
      .def_readwrite("block_granularity", &CacheGroupConfig::block_granularity)
      .def_readwrite("sliding_window_tokens", &CacheGroupConfig::sliding_window_tokens)
      .def_readwrite("slots_per_parent", &CacheGroupConfig::slots_per_parent)
      .def_readwrite("replayable", &CacheGroupConfig::replayable);

  py::class_<SchedulerConfig>(m, "SchedulerConfig")
      .def(py::init<>())
      .def_readwrite("prefix_granularity", &SchedulerConfig::prefix_granularity)
      .def_readwrite("max_scheduled_tokens", &SchedulerConfig::max_scheduled_tokens)
      .def_readwrite("max_batch_size", &SchedulerConfig::max_batch_size)
      .def_readwrite("num_lcm_blocks", &SchedulerConfig::num_lcm_blocks)
      .def_readwrite("decode_input_tokens", &SchedulerConfig::decode_input_tokens)
      .def_readwrite("overlap_depth", &SchedulerConfig::overlap_depth)
      .def_readwrite("retraction_safe_steps", &SchedulerConfig::retraction_safe_steps)
      .def_readwrite("pd_pacing_min_decodes", &SchedulerConfig::pd_pacing_min_decodes)
      .def_readwrite("pd_pacing_chunk_cap", &SchedulerConfig::pd_pacing_chunk_cap)
      .def_readwrite("enable_mixed_prefill_decode", &SchedulerConfig::enable_mixed_prefill_decode)
      .def_readwrite("cache_groups", &SchedulerConfig::cache_groups);

  py::class_<NamespaceMeta>(m, "NamespaceMeta")
      .def(py::init<>())
      .def_readwrite("tier", &NamespaceMeta::tier)
      .def_readwrite("lossy_depth", &NamespaceMeta::lossy_depth)
      .def_readwrite("keep_value", &NamespaceMeta::keep_value)
      .def_readwrite("retain_until_ns", &NamespaceMeta::retain_until_ns);

  py::class_<RequestSpec>(m, "RequestSpec")
      .def(py::init<>())
      .def_readwrite("request_id", &RequestSpec::request_id)
      .def_readwrite("tokens", &RequestSpec::tokens)
      .def_readwrite("max_new_tokens", &RequestSpec::max_new_tokens)
      .def_readwrite("namespace_id", &RequestSpec::namespace_id)
      .def_readwrite("sched_rank", &RequestSpec::sched_rank);

  py::class_<ScheduledPrefill>(m, "ScheduledPrefill")
      .def_readonly("request_id", &ScheduledPrefill::request_id)
      .def_readonly("req_pool_index", &ScheduledPrefill::req_pool_index)
      .def_readonly("already_scheduled_len", &ScheduledPrefill::already_scheduled_len)
      .def_readonly("extend_len", &ScheduledPrefill::extend_len)
      .def_readonly("replay_len", &ScheduledPrefill::replay_len)
      .def_readonly("input_ids", &ScheduledPrefill::input_ids)
      .def_property_readonly("block_tables",
                             [](const ScheduledPrefill& p) { return exportBlockTablesAsNumpy(p.block_tables); });

  py::class_<ScheduledDecode>(m, "ScheduledDecode")
      .def_readonly("request_id", &ScheduledDecode::request_id)
      .def_readonly("req_pool_index", &ScheduledDecode::req_pool_index)
      .def_readonly("seq_len", &ScheduledDecode::seq_len)
      .def_readonly("last_token_id", &ScheduledDecode::last_token_id)
      .def_readonly("input_from_inflight", &ScheduledDecode::input_from_inflight)
      .def_property_readonly("block_tables",
                             [](const ScheduledDecode& d) { return exportBlockTablesAsNumpy(d.block_tables); });

  py::class_<RepositionOp>(m, "RepositionOp")
      .def_readonly("group_id", &RepositionOp::group_id)
      .def_readonly("old_positions", &RepositionOp::old_positions)
      .def_readonly("is_state_group", &RepositionOp::is_state_group)
      .def("src_count", [](const RepositionOp& o) { return o.src_refs.size(); })
      .def("dst_count", [](const RepositionOp& o) { return o.dst_refs.size(); });

  py::class_<ExecutionPlan>(m, "ExecutionPlan")
      .def_readonly("prefills", &ExecutionPlan::prefills)
      .def_readonly("decodes", &ExecutionPlan::decodes)
      .def_readonly("repos_ops", &ExecutionPlan::repos_ops, py::return_value_policy::reference_internal)
      .def_readonly("fresh_blocks_to_zero", &ExecutionPlan::fresh_blocks_to_zero)
      .def_readonly("retracted_ids", &ExecutionPlan::retracted_ids)
      .def_readonly("finished_ids", &ExecutionPlan::finished_ids)
      .def("empty", &ExecutionPlan::Empty);

  py::class_<ForwardResultEvent>(m, "ForwardResultEvent")
      .def(py::init<>())
      .def_readwrite("request_id", &ForwardResultEvent::request_id)
      .def_readwrite("sampled_tokens", &ForwardResultEvent::sampled_tokens)
      .def_readwrite("finished", &ForwardResultEvent::finished);

  py::class_<AbortEvent>(m, "AbortEvent").def(py::init<>()).def_readwrite("request_id", &AbortEvent::request_id);

  py::class_<BlockPoolSnapshot>(m, "TelemetrySnapshot")
      .def_readonly("num_lcm_blocks", &BlockPoolSnapshot::num_lcm_blocks)
      .def_readonly("empty_lcm_blocks", &BlockPoolSnapshot::empty_lcm_blocks)
      .def_readonly("occupied_slots", &BlockPoolSnapshot::occupied_slots)
      .def_readonly("cached_entries", &BlockPoolSnapshot::cached_entries)
      .def_readonly("waiting_requests", &BlockPoolSnapshot::waiting_requests)
      .def_readonly("active_requests", &BlockPoolSnapshot::active_requests)
      .def_readonly("retracted_requests", &BlockPoolSnapshot::retracted_requests)
      .def_readonly("req_pool_free", &BlockPoolSnapshot::req_pool_free);

  py::class_<Scheduler>(m, "Scheduler")
      .def(py::init<SchedulerConfig>())
      .def("submit", &Scheduler::Submit)
      .def("set_namespace_meta", &Scheduler::SetNamespaceMeta)
      .def("get_namespace_meta", &Scheduler::GetNamespaceMeta)
      .def("request_reposition",
           [](Scheduler& self, uint64_t src_ns, const std::vector<int32_t>& src_tokens,
              const std::vector<int32_t>& keep_positions, uint64_t dst_ns, bool reclaim_source, int64_t now_ns) {
             return self.RequestReposition(src_ns, src_tokens, keep_positions, dst_ns, reclaim_source, now_ns);
           })
      .def("next_execution_plan", &Scheduler::NextExecutionPlan, py::arg("now_ns") = 0, py::keep_alive<0, 1>(),
           py::call_guard<py::gil_scoped_release>())
      .def("advance", &Scheduler::Advance)
      .def("telemetry", &Scheduler::Telemetry);
}
