#pragma once

#include "nce/shape.hpp"

namespace nce {

class Tensor {
  public:
    explicit Tensor(Shape shape, float fill = 0.0f);
    Tensor(const Tensor&) = default;
    Tensor(Tensor&& other);
    Tensor& operator=(Tensor other) noexcept;

    const Shape& shape() const noexcept { return shape_; }
    std::size_t size() const noexcept { return values_.size(); }
    std::size_t bytes() const noexcept { return size() * sizeof(float); }
    float* data() noexcept { return values_.data(); }
    const float* data() const noexcept { return values_.data(); }
    float& at(std::initializer_list<std::size_t> indices);
    const float& at(std::initializer_list<std::size_t> indices) const;

  private:
    void swap(Tensor& other) noexcept;
    Shape shape_;
    std::vector<float> values_;
};

} // namespace nce
