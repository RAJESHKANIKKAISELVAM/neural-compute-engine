#pragma once

#include "nce/tensor.hpp"

#include <memory>
#include <optional>

namespace nce {

class NodeId {
    friend class Graph;
    struct Owner {};
    std::shared_ptr<const Owner> owner_;
    std::size_t index_;

    NodeId(const std::shared_ptr<const Owner>& owner, std::size_t index)
        : owner_(owner), index_(index) {}
};

namespace detail {

enum class Op { Input, Constant, Add, Subtract, Multiply, Scale, Matmul, Relu, Conv2d,
                MaxPool2d, Flatten, Linear };

struct Node {
    Op op;
    std::vector<std::size_t> inputs;
    float factor = 0;
    std::optional<Tensor> constant = std::nullopt;
    std::size_t stride = 1;
    std::size_t padding = 0;
    std::size_t kernel = 0;
};

} // namespace detail
} // namespace nce
