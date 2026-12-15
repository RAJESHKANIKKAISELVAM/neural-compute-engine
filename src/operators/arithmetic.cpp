#include "nce/operators.hpp"

#include <functional>
#include <stdexcept>

namespace nce {
namespace {

template <typename Operation>
Tensor elementwise(const Tensor& a, const Tensor& b, Operation op) {
    if (a.shape().dimensions() != b.shape().dimensions()) {
        throw std::invalid_argument("Element-wise operands must have identical shapes");
    }
    Tensor output(a.shape());
    for (std::size_t i = 0; i < output.size(); ++i) {
        output.data()[i] = op(a.data()[i], b.data()[i]);
    }
    return output;
}

} // namespace

Tensor add(const Tensor& a, const Tensor& b) {
    return elementwise(a, b, std::plus<float>{});
}

Tensor subtract(const Tensor& a, const Tensor& b) {
    return elementwise(a, b, std::minus<float>{});
}

Tensor multiply(const Tensor& a, const Tensor& b) {
    return elementwise(a, b, std::multiplies<float>{});
}

Tensor scale(const Tensor& input, float factor) {
    Tensor output(input);
    for (std::size_t i = 0; i < output.size(); ++i) {
        output.data()[i] *= factor;
    }
    return output;
}

} // namespace nce
