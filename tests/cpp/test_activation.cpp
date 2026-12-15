#include "nce/operators.hpp"

#include <cmath>
#include <gtest/gtest.h>
#include <limits>

using namespace nce;

TEST(Relu, PreservesInputAndPositiveValues) {
    Tensor x(Shape{3}, -1.5f);
    x.data()[1] = -0.0f;
    x.data()[2] = 2.5f;
    const auto y = relu(x);
    EXPECT_EQ(y.at({0}), 0.0f);
    EXPECT_FALSE(std::signbit(y.at({1})));
    EXPECT_EQ(y.at({2}), 2.5f);
    EXPECT_EQ(x.at({0}), -1.5f);
}

TEST(Relu, PropagatesNaN) {
    const Tensor x(Shape{}, std::numeric_limits<float>::quiet_NaN());
    EXPECT_TRUE(std::isnan(relu(x).at({})));
}

TEST(Relu, ComposesWithMatrixAndBias) {
    Tensor x(Shape{1, 2}, 0.5f);
    Tensor weights(Shape{2, 2}, 2.0f);
    weights.at({1, 0}) = -6.0f;
    const Tensor bias(Shape{1, 2}, 0.25f);
    const auto y = relu(add(matmul(x, weights), bias));
    EXPECT_EQ(y.at({0, 0}), 0.0f);
    EXPECT_EQ(y.at({0, 1}), 2.25f);
}
