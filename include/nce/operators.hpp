#pragma once

#include "nce/tensor.hpp"

namespace nce {

// Binary element-wise operations require identical shapes.
Tensor add(const Tensor& a, const Tensor& b);
Tensor subtract(const Tensor& a, const Tensor& b);
Tensor multiply(const Tensor& a, const Tensor& b);
Tensor scale(const Tensor& input, float factor);
Tensor relu(const Tensor& input);

// Rank-two matrices only: [m, k] times [k, n] produces [m, n].
Tensor matmul(const Tensor& a, const Tensor& b);

} // namespace nce
