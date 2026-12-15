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

Tensor conv2d(const Tensor& x, const Tensor& weights, const Tensor& bias,
              std::size_t stride = 1, std::size_t padding = 0);
Tensor max_pool2d(const Tensor& x, std::size_t kernel = 2, std::size_t stride = 2,
                  std::size_t padding = 0);
Tensor flatten(const Tensor& x);
Tensor linear(const Tensor& x, const Tensor& weights, const Tensor& bias);

} // namespace nce
