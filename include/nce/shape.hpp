#pragma once

#include <cstddef>
#include <initializer_list>
#include <vector>

namespace nce {

class Shape {
  public:
    explicit Shape(std::initializer_list<std::size_t> dimensions = {});
    explicit Shape(std::vector<std::size_t> dimensions);
    std::size_t rank() const noexcept { return dimensions_.size(); }
    const std::vector<std::size_t>& dimensions() const noexcept { return dimensions_; }
    std::size_t elements() const;
    std::size_t offset(std::initializer_list<std::size_t> indices) const;

  private:
    std::vector<std::size_t> dimensions_;
};

} // namespace nce
