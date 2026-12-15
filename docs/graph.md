# Computational graphs

Build a graph once and supply new input tensors on each run.

```cpp
#include "nce/executor.hpp"

int main() {
    nce::Graph graph;
    auto x = graph.input();
    auto weights = graph.constant(nce::Tensor(nce::Shape{2, 1}, 0.5f));
    auto bias = graph.constant(nce::Tensor(nce::Shape{1, 1}, -1.0f));
    auto y = graph.relu(graph.add(graph.matmul(x, weights), bias));

    nce::Tensor sample(nce::Shape{1, 2}, 3.0f);
    nce::Executor executor;
    auto result = executor.run(graph, y, {{x, sample}});
    return result.at({0, 0}) == 2.0f ? 0 : 1;
}
```

## Construction and validation

The graph owns its constants. Each opaque node ID belongs to one graph.
Graphs cannot be copied or moved. Operations accept only existing IDs from
the same graph, so cycles and forward references cannot be constructed.
Insertion order supplies a valid execution order.

Each run selects a single output. Feed tensors are borrowed and must outlive
the call. Supply each reachable input exactly once. Extra feeds for other
inputs in the same graph are allowed. Missing, duplicate, foreign and
non-input bindings raise `std::invalid_argument`. Shapes are checked at
execution by the [operators](operators.md).

## Execution and storage

A reverse pass counts reachable uses of each operand. A forward pass evaluates
each required operation once, releasing intermediate buffers after their final
consumer. Repeated operands count as separate uses. Inputs and constants are
read directly. The returned tensor owns its storage even for a direct input
or constant output.

Scheduling is iterative. For V total nodes, E reachable edges and F feeds,
scheduling takes O(V + E + F) time and O(V) metadata per call. Tensor buffers
and kernel work are additional. The executor keeps no values between calls.
Do not modify a graph or its feed tensors during execution.
