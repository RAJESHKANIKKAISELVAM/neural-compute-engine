#include "nce/graph.hpp"

#include <stdexcept>
#include <utility>

namespace nce {
using detail::Op;

std::size_t Graph::index(const NodeId& id) const {
    if (id.owner_ != owner_ || id.index_ >= nodes_.size()) {
        throw std::invalid_argument("Node does not belong to this graph");
    }
    return id.index_;
}

NodeId Graph::append(detail::Node node) {
    nodes_.push_back(std::move(node));
    return NodeId(owner_, nodes_.size() - 1);
}

NodeId Graph::input() { return append({Op::Input, {}}); }

NodeId Graph::constant(Tensor value) {
    return append({Op::Constant, {}, 0, std::move(value)});
}

NodeId Graph::add(NodeId a, NodeId b) { return append({Op::Add, {index(a), index(b)}}); }

NodeId Graph::subtract(NodeId a, NodeId b) {
    return append({Op::Subtract, {index(a), index(b)}});
}

NodeId Graph::multiply(NodeId a, NodeId b) {
    return append({Op::Multiply, {index(a), index(b)}});
}

NodeId Graph::scale(NodeId x, float factor) { return append({Op::Scale, {index(x)}, factor}); }

NodeId Graph::matmul(NodeId a, NodeId b) {
    return append({Op::Matmul, {index(a), index(b)}});
}

NodeId Graph::relu(NodeId x) { return append({Op::Relu, {index(x)}}); }

NodeId Graph::conv2d(NodeId x, NodeId weights, NodeId bias, std::size_t stride,
                     std::size_t padding) {
    detail::Node node{Op::Conv2d, {index(x), index(weights), index(bias)}};
    node.stride = stride;
    node.padding = padding;
    return append(std::move(node));
}

NodeId Graph::max_pool2d(NodeId x, std::size_t kernel, std::size_t stride, std::size_t padding) {
    detail::Node node{Op::MaxPool2d, {index(x)}};
    node.kernel = kernel;
    node.stride = stride;
    node.padding = padding;
    return append(std::move(node));
}

NodeId Graph::flatten(NodeId x) { return append({Op::Flatten, {index(x)}}); }

NodeId Graph::linear(NodeId x, NodeId weights, NodeId bias) {
    return append({Op::Linear, {index(x), index(weights), index(bias)}});
}

} // namespace nce
