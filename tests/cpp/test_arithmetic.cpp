#include "nce/operators.hpp"

#include <gtest/gtest.h>
#include <stdexcept>

using namespace nce;

TEST(Arithmetic, SignedValuesAndIndependentResults) {
    Tensor a(Shape{1, 2}, -2.0f);
    a.at({0, 1}) = 0.5f;
    const Tensor b(Shape{1, 2}, 3.0f);
    auto sum = add(a, b);
    const auto difference = subtract(a, b);
    const auto product = multiply(a, b);
    EXPECT_EQ(sum.at({0, 0}), 1.0f);
    EXPECT_EQ(sum.at({0, 1}), 3.5f);
    EXPECT_EQ(difference.at({0, 0}), -5.0f);
    EXPECT_EQ(difference.at({0, 1}), -2.5f);
    EXPECT_EQ(product.at({0, 0}), -6.0f);
    EXPECT_EQ(product.at({0, 1}), 1.5f);
    sum.data()[0] = 20.0f;
    EXPECT_EQ(a.data()[0], -2.0f);
    EXPECT_EQ(b.data()[0], 3.0f);
}

TEST(Arithmetic, ScalarAndScaling) {
    const Tensor a(Shape{}, 2.5f);
    EXPECT_EQ(add(a, a).at({}), 5.0f);
    EXPECT_EQ(scale(a, -2.0f).at({}), -5.0f);
    EXPECT_EQ(a.at({}), 2.5f);
}

TEST(Arithmetic, RejectsDifferentShapesWithEqualCounts) {
    const Tensor a(Shape{2, 3});
    const Tensor b(Shape{3, 2});
    EXPECT_THROW(add(a, b), std::invalid_argument);
    EXPECT_THROW(subtract(a, b), std::invalid_argument);
    EXPECT_THROW(multiply(a, b), std::invalid_argument);
}

TEST(Arithmetic, EmptyAxesKeepTheirPositions) {
    const Tensor a(Shape{2, 0, 4});
    const auto result = scale(add(a, a), 2.0f);
    EXPECT_EQ(result.shape().dimensions(), a.shape().dimensions());
    EXPECT_EQ(result.size(), 0u);
}
