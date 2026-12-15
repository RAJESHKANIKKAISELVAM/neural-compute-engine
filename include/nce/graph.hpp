#pragma once

#include "nce/node.hpp"

namespace nce {

// Dependencies always refer to earlier nodes, making insertion order topological.
class Graph {
  public:
    Graph() = default;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    NodeId input();
    NodeId constant(Tensor value);
    NodeId add(NodeId a, NodeId b);
    NodeId subtract(NodeId a, NodeId b);
    NodeId multiply(NodeId a, NodeId b);
    NodeId scale(NodeId x, float factor);
    NodeId matmul(NodeId a, NodeId b);
    NodeId relu(NodeId x);

    NodeId conv2d(NodeId x, NodeId weights, NodeId bias, std::size_t stride = 1,
                  std::size_t padding = 0);
    NodeId max_pool2d(NodeId x, std::size_t kernel = 2, std::size_t stride = 2,
                      std::size_t padding = 0);
    NodeId flatten(NodeId x);
    NodeId linear(NodeId x, NodeId weights, NodeId bias);

  private:
    friend class Executor;
    std::shared_ptr<const NodeId::Owner> owner_ = std::make_shared<NodeId::Owner>();
    std::vector<detail::Node> nodes_;
    std::size_t index(const NodeId& id) const;
    NodeId append(detail::Node node);
};

} // namespace nce
