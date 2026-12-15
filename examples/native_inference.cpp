#include "nce/executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace nce;

namespace {
void read_exact(std::istream& source, char* dest, std::size_t bytes) {
    if (!source.read(dest, static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Missing or truncated input");
    }
}

void require_end(std::istream& source) {
    if (source.peek() != std::char_traits<char>::eof() || source.bad()) {
        throw std::runtime_error("Unexpected data or read error");
    }
}

Tensor read_weights(std::istream& source, Shape shape) {
    Tensor values(std::move(shape));
    for (std::size_t i = 0; i < values.size(); ++i) {
        unsigned char b[4];
        read_exact(source, reinterpret_cast<char*>(b), 4);
        const std::uint32_t bits = b[0] | (std::uint32_t{b[1]} << 8) |
                                   (std::uint32_t{b[2]} << 16) | (std::uint32_t{b[3]} << 24);
        std::memcpy(values.data() + i, &bits, sizeof(bits));
        if (!std::isfinite(values.data()[i])) {
            throw std::runtime_error("Nonfinite model parameter");
        }
    }
    return values;
}

Tensor infer(const char* model_path, const char* image_path) {
    std::ifstream model(model_path, std::ios::binary);
    char magic[4];
    read_exact(model, magic, sizeof(magic));
    if (std::memcmp(magic, "NCE1", 4) != 0) {
        throw std::runtime_error("Expected an NCE1 CNN model");
    }
    Graph graph;
    auto input = graph.input();
    auto filters = graph.constant(read_weights(model, Shape{8, 1, 5, 5}));
    auto bias = graph.constant(read_weights(model, Shape{8}));
    auto weights = graph.constant(read_weights(model, Shape{10, 288}));
    auto offset = graph.constant(read_weights(model, Shape{10}));
    require_end(model);
    auto activated = graph.relu(graph.conv2d(input, filters, bias, 2));
    auto features = graph.flatten(graph.max_pool2d(activated));
    auto scores = graph.linear(features, weights, offset);

    std::ifstream image(image_path, std::ios::binary);
    unsigned char pixels[28 * 28];
    read_exact(image, reinterpret_cast<char*>(pixels), sizeof(pixels));
    require_end(image);
    Tensor x(Shape{1, 1, 28, 28});
    for (std::size_t i = 0; i < x.size(); ++i) {
        x.data()[i] = pixels[i] / 255.0f;
    }
    return Executor{}.run(graph, scores, {{input, x}});
}

int smoke_test() {
    Graph g;
    auto x = g.input();
    auto w = g.constant(Tensor(Shape{1, 1, 2, 2}, 1));
    auto b = g.constant(Tensor(Shape{1}, -1));
    auto features = g.flatten(g.max_pool2d(g.relu(g.conv2d(x, w, b))));
    auto scores = g.linear(features, g.constant(Tensor(Shape{1, 1}, 2)), b);
    Tensor sample(Shape{1, 1, 3, 3}, 1);
    auto result = Executor{}.run(g, scores, {{x, sample}});
    std::cout << "Synthetic score = " << result.data()[0] << '\n';
    return result.data()[0] == 5 ? 0 : 1;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 1) {
        return smoke_test();
    }
    if (argc != 3) {
        throw std::invalid_argument("Usage: nce_infer [model.nce image.raw]");
    }
    const auto scores = infer(argv[1], argv[2]);
    const auto* begin = scores.data();
    const auto* end = begin + scores.size();
    if (!std::all_of(begin, end, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("Nonfinite prediction");
    }
    std::cout << "Digit " << std::max_element(begin, end) - begin << "\nLogits";
    for (auto p = begin; p != end; ++p) {
        std::cout << ' ' << std::setprecision(9) << *p;
    }
    std::cout << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
