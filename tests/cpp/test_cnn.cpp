#include "nce/executor.hpp"
#include "nce/operators.hpp"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

using namespace nce;

TEST(Cnn, RectangularCrossCorrelationWithStrideAndPadding) {
    Tensor x(Shape{1, 1, 2, 3});
    for (int i = 0; i < 6; ++i) {
        x.data()[i] = static_cast<float>(i + 1);
    }
    Tensor w(Shape{1, 1, 1, 2}, 1);
    w.data()[1] = 2;
    const auto y = conv2d(x, w, Tensor(Shape{1}, -1), 2, 1);
    ASSERT_EQ(y.size(), 4u);
    EXPECT_EQ(y.at({0, 0, 0, 0}), -1);
    EXPECT_EQ(y.at({0, 0, 1, 0}), 7);
    EXPECT_EQ(y.at({0, 0, 1, 1}), 16);
}

TEST(Cnn, SeparateBatchesChannelsAndFilters) {
    Tensor x(Shape{2, 2, 1, 1});
    Tensor w(Shape{2, 2, 1, 1});
    const float inputs[] = {1, 2, 3, 4};
    const float filters[] = {2, -1, 1, 3};
    std::copy_n(inputs, 4, x.data());
    std::copy_n(filters, 4, w.data());
    const auto y = conv2d(x, w, Tensor(Shape{2}, 1));
    EXPECT_EQ(y.at({0, 0, 0, 0}), 1);
    EXPECT_EQ(y.at({0, 1, 0, 0}), 8);
    EXPECT_EQ(y.at({1, 0, 0, 0}), 3);
    EXPECT_EQ(y.at({1, 1, 0, 0}), 16);
}

TEST(Cnn, MaxPoolIgnoresPaddingAndPropagatesNaN) {
    Tensor x(Shape{1, 1, 2, 2}, -4);
    x.data()[3] = -2;
    const auto y = max_pool2d(x, 2, 1, 1);
    EXPECT_EQ(y.at({0, 0, 0, 0}), -4);
    EXPECT_EQ(y.at({0, 0, 1, 1}), -2);
    EXPECT_EQ(y.at({0, 0, 2, 2}), -2);
    x.data()[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(std::isnan(max_pool2d(x).data()[0]));
}

TEST(Cnn, FlattenKeepsBatchAndOwnsStorage) {
    Tensor x(Shape{2, 2, 1, 3});
    x.at({1, 1, 0, 1}) = 8;
    const auto y = flatten(x);
    x.data()[10] = 0;
    EXPECT_EQ(y.at({1, 4}), 8);
    EXPECT_EQ(y.shape().dimensions()[1], 6u);
}

TEST(Cnn, LinearUsesOneRowPerOutput) {
    Tensor w(Shape{2, 3}, 1);
    w.at({1, 2}) = -2;
    Tensor bias(Shape{2}, 1);
    bias.data()[1] = 3;
    const auto y = linear(Tensor(Shape{2, 3}, 2), w, bias);
    EXPECT_EQ(y.at({0, 0}), 7);
    EXPECT_EQ(y.at({1, 1}), 3);
}

TEST(Cnn, RejectsMalformedInputs) {
    const Tensor x(Shape{1, 1, 2, 2});
    const Tensor w(Shape{1, 1, 2, 2});
    const Tensor b(Shape{1});
    EXPECT_THROW(conv2d(x, w, b, 0), std::invalid_argument);
    EXPECT_THROW(conv2d(x, w, Tensor(Shape{})), std::invalid_argument);
    EXPECT_THROW(conv2d(x, Tensor(Shape{1, 2, 1, 1}), b), std::invalid_argument);
    EXPECT_THROW(max_pool2d(x, 3), std::invalid_argument);
    EXPECT_THROW(max_pool2d(x, 2, 1, 2), std::invalid_argument);
    EXPECT_THROW(flatten(b), std::invalid_argument);
    EXPECT_THROW(linear(flatten(x), Tensor(Shape{1, 3}), b), std::invalid_argument);
    EXPECT_THROW(conv2d(x, w, b, 1, std::numeric_limits<std::size_t>::max()),
                 std::overflow_error);
}

TEST(Cnn, EmptyBatchKeepsFeatureShape) {
    const auto y = flatten(max_pool2d(Tensor(Shape{0, 3, 4, 6})));
    EXPECT_EQ(y.size(), 0u);
    EXPECT_EQ(y.shape().dimensions()[1], 18u);
}

TEST(Cnn, GraphProducesScoresForTwoImages) {
    Graph g;
    auto x = g.input();
    auto filters = g.constant(Tensor(Shape{1, 1, 2, 2}, 1));
    auto bias = g.constant(Tensor(Shape{1}, -2));
    auto features = g.relu(g.conv2d(x, filters, bias, 2, 1));
    auto pooled = g.max_pool2d(features, 3, 1);
    Tensor weights(Shape{2, 1}, 2);
    weights.data()[1] = -1;
    auto scores = g.linear(g.flatten(pooled), g.constant(weights), g.constant(Tensor(Shape{2}, 1)));
    Tensor batch(Shape{2, 1, 4, 4}, 1);
    std::fill_n(batch.data() + 16, 16, -1.0f);
    const auto result = Executor{}.run(g, scores, {{x, batch}});
    EXPECT_EQ(result.at({0, 0}), 5);
    EXPECT_EQ(result.at({0, 1}), -1);
    EXPECT_EQ(result.at({1, 0}), 1);
    EXPECT_EQ(result.at({1, 1}), 1);
}
