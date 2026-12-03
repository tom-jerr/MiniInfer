#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "detokenizer.h"

namespace py = pybind11;
using namespace miniinfer::tok;

PYBIND11_MODULE(miniinfer_tokenizer, m) {
  m.doc() = "MiniInfer C++20 streaming detokenizer and stop-sequence matcher";

  py::class_<VocabTable>(m, "VocabTable")
      .def(py::init([](const std::vector<py::bytes>& raw_pieces, std::vector<int32_t> special_ids) {
             std::vector<std::string> pieces;
             pieces.reserve(raw_pieces.size());
             for (const auto& b : raw_pieces) {
               pieces.emplace_back(static_cast<std::string>(b));
             }
             return VocabTable(std::move(pieces), std::move(special_ids));
           }),
           py::arg("pieces"), py::arg("special_ids") = std::vector<int32_t>{})
      .def_property_readonly("size", &VocabTable::size);

  py::class_<StreamConfig>(m, "StreamConfig")
      .def(py::init<>())
      .def_readwrite("stop_token_ids", &StreamConfig::stop_token_ids)
      .def_readwrite("stop_strings", &StreamConfig::stop_strings)
      .def_readwrite("skip_special_tokens", &StreamConfig::skip_special_tokens)
      .def_readwrite("include_stop_str", &StreamConfig::include_stop_str);

  py::class_<StepResult>(m, "StepResult")
      .def_readonly("req_id", &StepResult::req_id)
      .def_readonly("delta", &StepResult::delta)
      .def_readonly("stopped", &StepResult::stopped)
      .def_readonly("matched_stop", &StepResult::matched_stop);

  py::class_<StreamDetokenizer>(m, "StreamDetokenizer")
      .def(py::init<VocabTable>(), py::arg("vocab"))
      .def("add_request", &StreamDetokenizer::add_request, py::arg("req_id"), py::arg("config") = StreamConfig{})
      .def("remove_request", &StreamDetokenizer::remove_request, py::arg("req_id"))
      .def("has_request", &StreamDetokenizer::has_request, py::arg("req_id"))
      .def("active_requests", &StreamDetokenizer::active_requests)
      .def("step", &StreamDetokenizer::step, py::arg("req_id"), py::arg("token_id"),
           py::call_guard<py::gil_scoped_release>())
      .def("step_batch", &StreamDetokenizer::step_batch, py::arg("req_ids"), py::arg("token_ids"),
           py::call_guard<py::gil_scoped_release>())
      .def("finish", &StreamDetokenizer::finish, py::arg("req_id"), py::call_guard<py::gil_scoped_release>());
}
