#include "nce/executor.hpp"

#include <gtest/gtest.h>
#include <stdexcept>

using namespace nce;

TEST(Graph, DenseLayerWithChangingFeeds) {
    Graph g;
    const auto x = g.input();
    Tensor weights(Shape{2, 2}, 2.0f);
    weights.at({0, 0}) = -4.0f;
    const auto w = g.constant(weights);
    weights.at({0, 0}) = 5.0f;
    const auto b = g.constant(Tensor(Shape{1, 2}, 0.5f));
    const auto y = g.relu(g.add(g.matmul(x, w), b));
    Tensor data(Shape{1, 2}, 1.0f);
    Executor executor;
    const auto first = executor.run(g, y, {{x, data}});
    data.at({0, 0}) = -1.0f;
    const auto second = executor.run(g, y, {{x, data}});
    EXPECT_EQ(first.at({0, 0}), 0.0f);
    EXPECT_EQ(first.at({0, 1}), 4.5f);
    EXPECT_EQ(second.at({0, 0}), 6.5f);
    EXPECT_EQ(second.at({0, 1}), 0.5f);
}

TEST(Graph, SharedBranchesAndRepeatedOperands) {
    Graph g;
    const auto x = g.constant(Tensor(Shape{}, 2.0f));
    const auto twice = g.scale(x, 2.0f);
    const auto square = g.multiply(twice, twice);
    const auto result = g.subtract(square, twice);
    EXPECT_EQ(Executor{}.run(g, result).at({}), 12.0f);
}

TEST(Graph, SkipsUnreachableBranches) {
    Graph g;
    const auto missing = g.input();
    g.matmul(missing, missing);
    const auto x = g.input();
    const auto result = g.scale(x, -3.0f);
    const Tensor data(Shape{}, 2.0f);
    EXPECT_EQ(Executor{}.run(g, result, {{x, data}}).at({}), -6.0f);
}

TEST(Graph, RejectsForeignHandles) {
    Graph a;
    Graph b;
    const auto x = a.input();
    const auto other = b.input();
    const Tensor data(Shape{});
    EXPECT_THROW(a.add(x, other), std::invalid_argument);
    EXPECT_THROW(Executor{}.run(a, other), std::invalid_argument);
    EXPECT_THROW(Executor{}.run(a, x, {{other, data}}), std::invalid_argument);
}

TEST(Graph, ValidatesFeeds) {
    Graph g;
    const auto x = g.input();
    const auto y = g.relu(x);
    const Tensor data(Shape{});
    Executor executor;
    EXPECT_THROW(executor.run(g, y), std::invalid_argument);
    EXPECT_THROW(executor.run(g, y, {{x, data}, {x, data}}), std::invalid_argument);
    EXPECT_THROW(executor.run(g, y, {{y, data}}), std::invalid_argument);
}

TEST(Graph, DirectOutputsAreIndependent) {
    Graph g;
    const auto x = g.input();
    Tensor data(Shape{}, 4.0f);
    const auto c = g.constant(data);
    Executor executor;
    auto direct = executor.run(g, x, {{x, data}});
    direct.data()[0] = 8.0f;
    EXPECT_EQ(data.at({}), 4.0f);
    auto copy = executor.run(g, c);
    copy.data()[0] = 9.0f;
    EXPECT_EQ(executor.run(g, c).at({}), 4.0f);
}

TEST(Graph, ShapeErrorDoesNotPoisonLaterRuns) {
    Graph g;
    const auto x = g.input();
    const auto y = g.matmul(x, x);
    const Tensor invalid(Shape{2, 3});
    const Tensor valid(Shape{1, 1}, 3.0f);
    Executor executor;
    EXPECT_THROW(executor.run(g, y, {{x, invalid}}), std::invalid_argument);
    EXPECT_EQ(executor.run(g, y, {{x, valid}}).at({0, 0}), 9.0f);
}

TEST(Graph, LongChainUsesIterativeExecution) {
    Graph g;
    const auto one = g.constant(Tensor(Shape{}, 1.0f));
    auto current = one;
    for (int i = 0; i < 10000; ++i) {
        current = g.add(current, one);
    }
    EXPECT_EQ(Executor{}.run(g, current).at({}), 10001.0f);
}
