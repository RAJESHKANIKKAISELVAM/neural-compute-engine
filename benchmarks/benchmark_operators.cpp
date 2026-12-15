#include "nce/executor.hpp"
#include "nce/operators.hpp"

#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/resource.h>
#endif

using namespace nce;
using Size = std::size_t;

Size peak_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS info{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &info, sizeof(info))) {
        throw std::runtime_error("Cannot read working set");
    }
    return info.PeakWorkingSetSize;
#else
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) {
        throw std::runtime_error("Cannot read RSS");
    }
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return usage.ru_maxrss * 1024ULL;
#endif
#endif
}

Tensor read_tensor(Shape shape) {
    Tensor t(shape);
    if (!std::cin.read(reinterpret_cast<char*>(t.data()), t.bytes())) {
        throw std::runtime_error("Truncated benchmark fixture");
    }
    return t;
}

template <class Fn>
std::vector<long long> measure(Fn fn, Size warmup, Size count) {
    using Clock = std::chrono::steady_clock;
    std::vector<long long> samples(count);
    volatile float sink = 0;
    for (Size i = 0; i < warmup; ++i) {
        sink = fn().data()[0];
    }
    for (auto& ns : samples) {
        auto start = Clock::now();
        {
            auto result = fn();
            sink = result.data()[0];
        }
        ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    }
    if (!std::isfinite(sink)) {
        throw std::runtime_error("Nonfinite benchmark result");
    }
    return samples;
}

void emit(const char* name, const std::vector<long long>& samples) {
    std::cout << name;
    for (auto ns : samples) {
        std::cout << ' ' << ns;
    }
    std::cout << '\n';
}

int main(int argc, char** argv) try {
    if (argc != 6) {
        throw std::invalid_argument("Expected model, width, batch, warmup and iterations");
    }
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    const bool cnn = std::string(argv[1]) == "cnn";
    const Size width = std::stoul(argv[2]), batch = std::stoul(argv[3]);
    const Size warmup = std::stoul(argv[4]), count = std::stoul(argv[5]);
    const auto input = read_tensor(Shape{batch, 1, 28, 28});
    Graph g;
    auto x = g.input();
    auto w = g.constant(read_tensor(cnn ? Shape{width, 1, 5, 5} : Shape{width, 784}));
    auto b = g.constant(read_tensor(Shape{width}));
    auto final_w = g.constant(read_tensor(Shape{10, cnn ? width * 36 : width}));
    auto final_b = g.constant(read_tensor(Shape{10}));
    auto hidden = cnn ? g.flatten(g.max_pool2d(g.relu(g.conv2d(x, w, b, 2))))
                      : g.relu(g.linear(g.flatten(x), w, b));
    auto output = g.linear(hidden, final_w, final_b);
    Executor executor;
    std::vector<Executor::Feed> feeds{{x, input}};
    auto run = [&] { return executor.run(g, output, feeds); };
    {
        auto expected = read_tensor(Shape{batch, 10});
        auto actual = run();
        if (actual.shape().dimensions() != expected.shape().dimensions()) {
            throw std::runtime_error("Unexpected output shape");
        }
        for (Size i = 0; i < actual.size(); ++i) {
            float ref = expected.data()[i];
            if (!(std::abs(actual.data()[i] - ref) <= 1e-4f + 1e-5f * std::abs(ref))) {
                throw std::runtime_error("Native output failed NumPy comparison");
            }
        }
    }
    auto samples = measure(run, warmup, count);
    std::cout << "peak_bytes " << peak_bytes() << '\n';
    emit("native", samples);
    Tensor kernel(cnn ? Shape{width, 1, 5, 5} : Shape{width, 784}, 0.01f);
    Tensor bias(Shape{width});
    if (cnn) {
        emit("conv2d", measure([&] { return conv2d(input, kernel, bias, 2); }, warmup, count));
    } else {
        auto flat = flatten(input);
        emit("linear", measure([&] { return linear(flat, kernel, bias); }, warmup, count));
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
