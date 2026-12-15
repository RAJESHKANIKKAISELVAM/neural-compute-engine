#include "nce/operators.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace nce;

TEST(Matmul, RectangularProduct) {
    Tensor a(Shape{2, 3});
    Tensor b(Shape{3, 2});
    const float left[] = {1, 2, 3, 4, 5, 6};
    const float right[] = {7, 8, 9, 10, 11, 12};
    std::copy_n(left, 6, a.data());
    std::copy_n(right, 6, b.data());
    const auto c = matmul(a, b);
    EXPECT_EQ(c.at({0, 0}), 58.0f);
    EXPECT_EQ(c.at({0, 1}), 64.0f);
    EXPECT_EQ(c.at({1, 0}), 139.0f);
    EXPECT_EQ(c.at({1, 1}), 154.0f);
}

TEST(Matmul, RejectsInvalidRankOrInnerSize) {
    const Tensor a(Shape{2, 3});
    EXPECT_THROW(matmul(a, a), std::invalid_argument);
    EXPECT_THROW(matmul(Tensor(Shape{}), a), std::invalid_argument);
    EXPECT_THROW(matmul(a, Tensor(Shape{3})), std::invalid_argument);
}

TEST(Matmul, EmptyInnerDimensionProducesZeros) {
    const auto c = matmul(Tensor(Shape{2, 0}), Tensor(Shape{0, 3}));
    ASSERT_EQ(c.size(), 6u);
    EXPECT_EQ(c.at({1, 2}), 0.0f);
    EXPECT_EQ(matmul(Tensor(Shape{2, 3}), Tensor(Shape{3, 0})).size(), 0u);
}

TEST(Matmul, ChecksOutputOverflowEvenForEmptyInputs) {
    const Tensor a(Shape{std::numeric_limits<std::size_t>::max(), 0});
    EXPECT_THROW(matmul(a, Tensor(Shape{0, 2})), std::overflow_error);
}
