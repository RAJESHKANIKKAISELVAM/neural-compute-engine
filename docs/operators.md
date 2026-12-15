# CPU operators

Include `nce/operators.hpp` and link to `nce`. Every operation returns a new
owning float32 tensor. Inputs remain unchanged.

| Call | Input contract | Output |
| --- | --- | --- |
| `nce::add(a, b)` | Same shape | Element-wise sum |
| `nce::subtract(a, b)` | Same shape | Element-wise a − b |
| `nce::multiply(a, b)` | Same shape | Element-wise product |
| `nce::scale(x, factor)` | Any shape, float factor | Each value times factor |
| `nce::relu(x)` | Any shape | Nonpositive values become +0, NaNs propagate |
| `nce::matmul(a, b)` | [m, k] and [k, n] | [m, n] matrix product |

Shape mismatches throw `std::invalid_argument`. There is no implicit
broadcasting. Matching rank-zero tensors work with element-wise operations.
For a matrix product with k = 0, each output entry is the empty sum, zero.
The [tensor allocation checks](architecture.md) apply to all outputs.

## Example

```cpp
#include "nce/operators.hpp"

int main() {
    nce::Tensor x(nce::Shape{1, 2}, 0.5f);
    nce::Tensor weights(nce::Shape{2, 3}, 2.0f);
    nce::Tensor bias(nce::Shape{1, 3}, -0.25f);
    auto y = nce::relu(nce::add(nce::matmul(x, weights), bias));
    return y.at({0, 2}) == 1.75f ? 0 : 1;
}
```

The matrix loop accumulates in float32 and walks contiguous rows of the
right matrix and output. It performs O(m × k × n) arithmetic and allocates
one result buffer. Chained operations allocate separate intermediate tensors.
