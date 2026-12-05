#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "http_server.h"

namespace py = pybind11;
using namespace miniinfer::srv;

PYBIND11_MODULE(miniinfer_server, m) {
  m.doc() = "MiniInfer C++20 OpenAI-compatible HTTP/1.1 + SSE streaming server";

  m.def("json_escape", &json_escape, py::arg("text"));
  m.def("format_chat_chunk", &format_chat_chunk, py::arg("req_id"), py::arg("model"), py::arg("delta_content"),
        py::arg("finish_reason") = "");
  m.def("format_completion_chunk", &format_completion_chunk, py::arg("req_id"), py::arg("model"), py::arg("delta_text"),
        py::arg("finish_reason") = "");

  py::class_<IncomingRequest>(m, "IncomingRequest")
      .def_readonly("req_id", &IncomingRequest::req_id)
      .def_readonly("method", &IncomingRequest::method)
      .def_readonly("path", &IncomingRequest::path)
      .def_readonly("body", &IncomingRequest::body)
      .def_readonly("stream", &IncomingRequest::stream);

  py::class_<HttpServer>(m, "HttpServer")
      .def(py::init<std::string>(), py::arg("model_name") = "miniinfer")
      .def("start", &HttpServer::start, py::arg("host") = "127.0.0.1", py::arg("port") = 8000,
           py::arg("num_workers") = 4, py::call_guard<py::gil_scoped_release>())
      .def("stop", &HttpServer::stop, py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("port", &HttpServer::port)
      .def_property_readonly("is_running", &HttpServer::is_running)
      .def("set_index_html", &HttpServer::set_index_html, py::arg("html"))
      .def("set_metrics_json", &HttpServer::set_metrics_json, py::arg("json"))
      .def("poll_requests", &HttpServer::poll_requests, py::call_guard<py::gil_scoped_release>())
      .def("wait_requests", &HttpServer::wait_requests, py::arg("timeout_ms") = 50,
           py::call_guard<py::gil_scoped_release>())
      .def("push_chunk", &HttpServer::push_chunk, py::arg("req_id"), py::arg("payload"),
           py::call_guard<py::gil_scoped_release>())
      .def("finish_request", &HttpServer::finish_request, py::arg("req_id"), py::arg("final_json") = "",
           py::arg("status_code") = 200, py::call_guard<py::gil_scoped_release>())
      .def("poll_cancelled", &HttpServer::poll_cancelled, py::call_guard<py::gil_scoped_release>());
}
