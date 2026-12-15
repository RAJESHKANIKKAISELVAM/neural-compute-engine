# CPU convolutional inference

The C++17 backend runs single-threaded float32 kernels. Include
`nce/operators.hpp` for direct calls or use the same methods on a
[Graph](graph.md) with node IDs in place of tensors.

| Operation | Inputs | Result |
| --- | --- | --- |
| conv2d(x, w, b, stride=1, padding=0) | NCHW images, OIHW filters, [O] bias | [N,O,Hout,Wout] |
| max_pool2d(x, kernel=2, stride=2, padding=0) | NCHW images, square window | [N,C,Hout,Wout] |
| flatten(x) | Batch axis and at least one feature axis | [N, product of feature dimensions] |
| linear(x, w, b) | [N,I], [O,I], [O] | [N,O] scores |

N counts samples, C channels, H height and W width. I and O count input
and output channels or features. Convolution uses unflipped filters
(cross-correlation) and symmetric zero padding. Pooling excludes padded
positions and propagates NaNs. Flatten copies each sample in row-major
order. Linear computes x times the transpose of w plus a per-output bias.

For either spatial axis, the output size is
`floor((input + 2 * padding - kernel) / stride) + 1`.
Stride and padding apply equally to both axes. Windows and strides must
be positive. A window must fit the padded input. Pooling padding must
be smaller than the window. Empty batches are supported.

## Two-image example

This synthetic example exercises the graph without any trained model.
The first image is all ones. The second is all negative ones.

```cpp
#include "nce/executor.hpp"
#include <algorithm>

int main() {
    using namespace nce;
    Graph g;
    auto x = g.input();
    auto filter = g.constant(Tensor(Shape{1, 1, 2, 2}, 1));
    auto bias = g.constant(Tensor(Shape{1}, -2));
    auto features = g.relu(g.conv2d(x, filter, bias, 2, 1));
    auto pooled = g.max_pool2d(features, 3, 1);
    Tensor weights(Shape{2, 1}, 2);
    weights.data()[1] = -1;
    auto scores = g.linear(g.flatten(pooled), g.constant(weights),
                           g.constant(Tensor(Shape{2}, 1)));
    Tensor batch(Shape{2, 1, 4, 4}, 1);
    std::fill_n(batch.data() + 16, 16, -1.0f);
    auto result = Executor{}.run(g, scores, {{x, batch}});
    return result.at({0, 0}) == 5 && result.at({1, 1}) == 1 ? 0 : 1;
}
```

Pooling yields 2 and 0 for the respective samples. The resulting score
rows are [5, -1] and [1, 1]. The test GraphProducesScoresForTwoImages
checks all four values.
