#include "nce/shape.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nce {

Shape::Shape(std::initializer_list<std::size_t> dimensions) : Shape(std::vector<std::size_t>(dimensions)) {}

Shape::Shape(std::vector<std::size_t> dimensions) : dimensions_(std::move(dimensions)) {
    (void)elements(); // Reject invalid products before any tensor allocation.
}

std::size_t Shape::elements() const {
    if (std::find(dimensions_.begin(), dimensions_.end(), 0) != dimensions_.end()) {
        return 0;
    }
    std::size_t count = 1;
    for (auto extent : dimensions_) {
        if (count > std::numeric_limits<std::size_t>::max() / extent) {
            throw std::overflow_error("Shape element count exceeds size_t");
        }
        count *= extent;
    }
    return count;
}

std::size_t Shape::offset(std::initializer_list<std::size_t> indices) const {
    if (indices.size() != rank()) {
        throw std::invalid_argument("Expected one index per axis");
    }
    if (elements() == 0) {
        throw std::out_of_range("Empty shape has no valid index");
    }
    std::size_t result = 0;
    std::size_t axis = 0;
    for (auto index : indices) {
        const auto extent = dimensions_[axis++];
        if (index >= extent) {
            throw std::out_of_range("Index exceeds axis bounds");
        }
        result = result * extent + index;
    }
    return result;
}

} // namespace nce
