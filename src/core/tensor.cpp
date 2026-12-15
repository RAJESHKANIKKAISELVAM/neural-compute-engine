#include "nce/tensor.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace nce {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "NCE requires IEEE 754 float32");

Tensor::Tensor(Shape shape, float fill) : shape_(std::move(shape)) {
    const auto count = shape_.elements();
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        throw std::overflow_error("Tensor byte count exceeds size_t");
    }
    if (count > values_.max_size()) {
        throw std::length_error("Tensor exceeds storage capacity");
    }
    values_.assign(count, fill);
}

Tensor::Tensor(Tensor&& other) : Tensor(Shape{0}) { swap(other); }

Tensor& Tensor::operator=(Tensor other) noexcept {
    swap(other);
    return *this;
}

void Tensor::swap(Tensor& other) noexcept {
    std::swap(shape_, other.shape_);
    values_.swap(other.values_);
}

float& Tensor::at(std::initializer_list<std::size_t> indices) {
    return values_[shape_.offset(indices)];
}

const float& Tensor::at(std::initializer_list<std::size_t> indices) const {
    return values_[shape_.offset(indices)];
}

} // namespace nce
