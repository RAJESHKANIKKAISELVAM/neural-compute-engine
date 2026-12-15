#include "nce/tensor.hpp"

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <utility>

using nce::Shape;
using nce::Tensor;
constexpr auto limit = std::numeric_limits<std::size_t>::max();

TEST(Tensor, Scalar) {
    const Tensor scalar(Shape{});
    EXPECT_EQ(scalar.shape().rank(), 0u);
    EXPECT_EQ(scalar.size(), 1u);
    EXPECT_EQ(scalar.at({}), 0.0f);
}

TEST(Tensor, RowMajorStorage) {
    Tensor t(Shape{2, 3, 4}, -1.0f);
    EXPECT_EQ(t.bytes(), 96u);
    EXPECT_EQ(t.shape().dimensions()[1], 3u);
    t.at({1, 1, 2}) = 7.0f;
    EXPECT_EQ(t.data()[18], 7.0f);
    EXPECT_EQ(t.data()[23], -1.0f);
    EXPECT_EQ(&std::as_const(t).at({1, 2, 3}), t.data() + 23);
}

TEST(Tensor, EmptyAxis) {
    Tensor t(Shape{limit, 2, 0});
    EXPECT_EQ(t.size(), 0u);
    EXPECT_THROW(t.at({0, 0, 0}), std::out_of_range);
}

TEST(Tensor, InvalidIndices) {
    Tensor t(Shape{2, 3});
    EXPECT_THROW(t.at({1}), std::invalid_argument);
    EXPECT_THROW(t.at({0, 0, 0}), std::invalid_argument);
    EXPECT_THROW(t.at({0, 3}), std::out_of_range);
    EXPECT_THROW(t.at({2, 0}), std::out_of_range);
}

TEST(Shape, ProductOverflow) {
    EXPECT_THROW((Shape{limit, 2}), std::overflow_error);
    EXPECT_EQ((Shape{limit, 1}.elements()), limit);
}

TEST(Tensor, ByteOverflow) {
    EXPECT_THROW((Tensor(Shape{limit / sizeof(float) + 1})), std::overflow_error);
}

TEST(Tensor, CopyAndMove) {
    Tensor a(Shape{2}, 3.0f);
    Tensor b = a;
    b.data()[0] = 5.0f;
    EXPECT_EQ(a.at({0}), 3.0f);
    Tensor c(Shape{});
    c = std::move(b);
    EXPECT_EQ(c.at({0}), 5.0f);
    EXPECT_EQ(b.shape().elements(), 0u);
    EXPECT_EQ(b.size(), 0u);
    b = a;
    EXPECT_EQ(b.at({1}), 3.0f);
}
