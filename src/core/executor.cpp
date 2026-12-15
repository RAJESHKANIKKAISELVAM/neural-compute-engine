#include "nce/executor.hpp"
#include "nce/operators.hpp"

#include <stdexcept>

namespace nce {
namespace {
using detail::Op;

Tensor evaluate(const detail::Node& node, const std::vector<const Tensor*>& values) {
    const auto& x = *values[node.inputs[0]];
    switch (node.op) {
    case Op::Add:
        return add(x, *values[node.inputs[1]]);
    case Op::Subtract:
        return subtract(x, *values[node.inputs[1]]);
    case Op::Multiply:
        return multiply(x, *values[node.inputs[1]]);
    case Op::Matmul:
        return matmul(x, *values[node.inputs[1]]);
    case Op::Scale:
        return scale(x, node.factor);
    case Op::Relu:
        return relu(x);
    case Op::Conv2d:
        return conv2d(x, *values[node.inputs[1]], *values[node.inputs[2]], node.stride,
                      node.padding);
    case Op::MaxPool2d:
        return max_pool2d(x, node.kernel, node.stride, node.padding);
    case Op::Flatten:
        return flatten(x);
    case Op::Linear:
        return linear(x, *values[node.inputs[1]], *values[node.inputs[2]]);
    default:
        throw std::logic_error("Expected a computation node");
    }
}
} // namespace

Tensor Executor::run(const Graph& graph, NodeId output, const std::vector<Feed>& feeds) const {
    const auto target = graph.index(output);
    const auto& nodes = graph.nodes_;
    std::vector<const Tensor*> values(nodes.size(), nullptr);
    for (const auto& [id, tensor] : feeds) {
        const auto i = graph.index(id);
        if (nodes[i].op != Op::Input || values[i]) {
            throw std::invalid_argument("Each feed must identify a distinct input");
        }
        values[i] = &tensor.get();
    }

    // Reverse traversal counts reachable edges, including repeated operands.
    std::vector<std::size_t> uses(target + 1, 0);
    uses[target] = 1;
    for (std::size_t end = target + 1; end > 0; --end) {
        const auto i = end - 1;
        if (!uses[i]) {
            continue;
        }
        if (nodes[i].op == Op::Input && !values[i]) {
            throw std::invalid_argument("Missing feed for a required input");
        }
        for (auto parent : nodes[i].inputs) {
            ++uses[parent];
        }
    }

    std::vector<std::optional<Tensor>> storage(target + 1);
    for (std::size_t i = 0; i <= target; ++i) {
        if (!uses[i]) {
            continue;
        }
        const auto& node = nodes[i];
        if (node.op == Op::Constant) {
            values[i] = &node.constant.value();
        } else if (node.op != Op::Input) {
            storage[i].emplace(evaluate(node, values));
            values[i] = &storage[i].value();
        }
        for (auto parent : node.inputs) {
            if (--uses[parent] == 0) {
                storage[parent].reset();
                values[parent] = nullptr;
            }
        }
    }
    if (storage[target]) {
        return std::move(*storage[target]);
    }
    return *values[target];
}

} // namespace nce
