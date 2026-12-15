#include "nce/executor.hpp"
#include "nce/operators.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cstring>

namespace py = pybind11;
using namespace pybind11::literals;
using namespace nce;

namespace {
using Array = py::array_t<float, py::array::c_style | py::array::forcecast>;

Tensor from_numpy(const Array& array) {
    std::vector<std::size_t> dims;
    for (py::ssize_t i = 0; i < array.ndim(); ++i) {
        dims.push_back(static_cast<std::size_t>(array.shape(i)));
    }
    Tensor result(Shape(std::move(dims)));
    if (result.bytes()) {
        std::memcpy(result.data(), array.data(), result.bytes());
    }
    return result;
}

py::array_t<float> to_numpy(const Tensor& tensor) {
    py::array_t<float> result(tensor.shape().dimensions());
    if (tensor.bytes()) {
        std::memcpy(result.mutable_data(), tensor.data(), tensor.bytes());
    }
    return result;
}

Tensor run(const Executor& executor, const Graph& graph, NodeId output, const py::dict& feeds) {
    std::vector<Executor::Feed> inputs;
    inputs.reserve(feeds.size());
    for (auto item : feeds) {
        if (!py::isinstance<NodeId>(item.first) || !py::isinstance<Tensor>(item.second)) {
            throw py::type_error("Expected a mapping from NodeId to Tensor");
        }
        inputs.emplace_back(item.first.cast<NodeId>(), item.second.cast<const Tensor&>());
    }
    return executor.run(graph, output, inputs);
}
} // namespace

PYBIND11_MODULE(_native, m) {
    py::class_<Tensor>(m, "Tensor")
        .def(py::init(&from_numpy), "array"_a)
        .def("numpy", &to_numpy, "Return an independent float32 NumPy array.")
        .def_property_readonly("size", &Tensor::size)
        .def_property_readonly("nbytes", &Tensor::bytes)
        .def_property_readonly("shape", [](const Tensor& t) {
            py::tuple dims(t.shape().rank());
            for (std::size_t i = 0; i < t.shape().rank(); ++i) {
                dims[i] = py::int_(t.shape().dimensions()[i]);
            }
            return dims;
        });

    m.def("add", &nce::add, "a"_a, "b"_a);
    m.def("subtract", &nce::subtract, "a"_a, "b"_a);
    m.def("multiply", &nce::multiply, "a"_a, "b"_a);
    m.def("scale", &nce::scale, "x"_a, "factor"_a);
    m.def("relu", &nce::relu, "x"_a);
    m.def("matmul", &nce::matmul, "a"_a, "b"_a);
    m.def("conv2d", &nce::conv2d, "x"_a, "weights"_a, "bias"_a, "stride"_a = 1, "padding"_a = 0);
    m.def("max_pool2d", &nce::max_pool2d, "x"_a, "kernel"_a = 2, "stride"_a = 2, "padding"_a = 0);
    m.def("flatten", &nce::flatten, "x"_a);
    m.def("linear", &nce::linear, "x"_a, "weights"_a, "bias"_a);

    py::class_<NodeId>(m, "NodeId");
    py::class_<Graph> graph(m, "Graph");
    graph.def(py::init<>()).def("input", &Graph::input).def("constant", &Graph::constant);
    graph.def("add", &Graph::add, "a"_a, "b"_a);
    graph.def("subtract", &Graph::subtract, "a"_a, "b"_a);
    graph.def("multiply", &Graph::multiply, "a"_a, "b"_a);
    graph.def("scale", &Graph::scale, "x"_a, "factor"_a);
    graph.def("relu", &Graph::relu, "x"_a);
    graph.def("matmul", &Graph::matmul, "a"_a, "b"_a);
    graph.def("conv2d", &Graph::conv2d, "x"_a, "weights"_a, "bias"_a, "stride"_a = 1, "padding"_a = 0);
    graph.def("max_pool2d", &Graph::max_pool2d, "x"_a, "kernel"_a = 2, "stride"_a = 2, "padding"_a = 0);
    graph.def("flatten", &Graph::flatten, "x"_a);
    graph.def("linear", &Graph::linear, "x"_a, "weights"_a, "bias"_a);

    py::class_<Executor>(m, "Executor")
        .def(py::init<>())
        .def("run", &run, "graph"_a, "output"_a, "feeds"_a = py::dict());
}
