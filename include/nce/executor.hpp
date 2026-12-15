#pragma once

#include "nce/graph.hpp"

#include <functional>
#include <utility>

namespace nce {

class Executor {
  public:
    using Feed = std::pair<NodeId, std::reference_wrapper<const Tensor>>;

    // Feed tensors must remain alive throughout the call. The result owns its data.
    Tensor run(const Graph& graph, NodeId output, const std::vector<Feed>& feeds = {}) const;
};

} // namespace nce
