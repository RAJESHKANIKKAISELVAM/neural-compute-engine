#include "nce/operators.hpp"

#include <stdexcept>

namespace nce {

Tensor matmul(const Tensor& a, const Tensor& b) {
    const auto& left = a.shape().dimensions();
    const auto& right = b.shape().dimensions();
    if (left.size() != 2 || right.size() != 2) {
        throw std::invalid_argument("matmul requires two rank-two tensors");
    }
    if (left[1] != right[0]) {
        throw std::invalid_argument("matmul inner dimensions must match");
    }

    const auto rows = left[0];
    const auto inner = left[1];
    const auto cols = right[1];
    Tensor output(Shape{rows, cols});
    if (output.size() == 0 || inner == 0) {
        return output;
    }

    // Walk contiguous rows of the right operand and the result together.
    for (std::size_t i = 0; i < rows; ++i) {
        float* row = output.data() + i * cols;
        for (std::size_t k = 0; k < inner; ++k) {
            const float factor = a.data()[i * inner + k];
            const float* source = b.data() + k * cols;
            for (std::size_t j = 0; j < cols; ++j) {
                row[j] += factor * source[j];
            }
        }
    }
    return output;
}

} // namespace nce
