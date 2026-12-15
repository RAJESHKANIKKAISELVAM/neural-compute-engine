#include "nce/operators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nce {
namespace {
using Size = std::size_t;

Size extent(Size input, Size kernel, Size stride, Size padding) {
    if (!kernel || !stride) {
        throw std::invalid_argument("Kernel and stride must be positive");
    }
    if (padding > (std::numeric_limits<Size>::max() - input) / 2) {
        throw std::overflow_error("Padded dimension exceeds size_t");
    }
    const auto padded = input + 2 * padding;
    if (kernel > padded) {
        throw std::invalid_argument("Window exceeds padded input");
    }
    return (padded - kernel) / stride + 1;
}

const std::vector<Size>& image_shape(const Tensor& x) {
    const auto& d = x.shape().dimensions();
    if (d.size() != 4 || !d[1] || !d[2] || !d[3]) {
        throw std::invalid_argument("Expected NCHW with positive C, H and W");
    }
    return d;
}

// Visit only in-bounds samples without allocating a padded image.
template <typename Visit>
void window(Size top, Size left, Size kh, Size kw, Size pad, Size h, Size w, Visit visit) {
    for (Size r = 0; r < kh; ++r) {
        if (top + r < pad || top + r - pad >= h) {
            continue;
        }
        for (Size c = 0; c < kw; ++c) {
            if (left + c >= pad && left + c - pad < w) {
                visit((top + r - pad) * w + (left + c - pad), r * kw + c);
            }
        }
    }
}
} // namespace

Tensor conv2d(const Tensor& x, const Tensor& weights, const Tensor& bias, Size stride, Size pad) {
    const auto& d = image_shape(x);
    const auto& k = weights.shape().dimensions();
    if (k.size() != 4 || !k[0] || k[1] != d[1] || bias.shape().rank() != 1 ||
        bias.size() != k[0]) {
        throw std::invalid_argument("Expected OIHW filters and one bias per output channel");
    }
    const auto oh = extent(d[2], k[2], stride, pad);
    const auto ow = extent(d[3], k[3], stride, pad);
    Tensor out(Shape{d[0], k[0], oh, ow});
    Size pos = 0;
    for (Size n = 0; n < d[0]; ++n) {
        for (Size o = 0; o < k[0]; ++o) {
            for (Size i = 0; i < oh; ++i) {
                for (Size j = 0; j < ow; ++j) {
                    float sum = bias.data()[o];
                    for (Size ch = 0; ch < d[1]; ++ch) {
                        const auto* plane = x.data() + (n * d[1] + ch) * d[2] * d[3];
                        const auto* filter = weights.data() + (o * d[1] + ch) * k[2] * k[3];
                        window(i * stride, j * stride, k[2], k[3], pad, d[2], d[3],
                               [&](Size p, Size q) { sum += plane[p] * filter[q]; });
                    }
                    out.data()[pos++] = sum;
                }
            }
        }
    }
    return out;
}

Tensor max_pool2d(const Tensor& x, Size kernel, Size stride, Size pad) {
    const auto& d = image_shape(x);
    if (pad >= kernel) {
        throw std::invalid_argument("Pooling padding must be smaller than the window");
    }
    const auto oh = extent(d[2], kernel, stride, pad);
    const auto ow = extent(d[3], kernel, stride, pad);
    Tensor out(Shape{d[0], d[1], oh, ow});
    Size pos = 0;
    for (Size ch = 0; ch < d[0] * d[1]; ++ch) {
        const auto* plane = x.data() + ch * d[2] * d[3];
        for (Size i = 0; i < oh; ++i) {
            for (Size j = 0; j < ow; ++j) {
                float best = -std::numeric_limits<float>::infinity();
                window(i * stride, j * stride, kernel, kernel, pad, d[2], d[3],
                       [&](Size p, Size) {
                           if (plane[p] > best || std::isnan(plane[p])) {
                               best = plane[p];
                           }
                       });
                out.data()[pos++] = best;
            }
        }
    }
    return out;
}

Tensor flatten(const Tensor& x) {
    const auto& d = x.shape().dimensions();
    if (d.size() < 2) {
        throw std::invalid_argument("Flatten requires batch and feature axes");
    }
    if (std::find(d.begin() + 1, d.end(), 0) != d.end()) {
        return Tensor(Shape{d[0], 0});
    }
    Size features = 1;
    for (Size i = 1; i < d.size(); ++i) {
        if (features > std::numeric_limits<Size>::max() / d[i]) {
            throw std::overflow_error("Flattened feature count exceeds size_t");
        }
        features *= d[i];
    }
    Tensor out(Shape{d[0], features});
    for (Size i = 0; i < x.size(); ++i) {
        out.data()[i] = x.data()[i];
    }
    return out;
}

Tensor linear(const Tensor& x, const Tensor& weights, const Tensor& bias) {
    const auto& d = x.shape().dimensions();
    const auto& w = weights.shape().dimensions();
    if (d.size() != 2 || w.size() != 2 || d[1] != w[1] || !w[0] ||
        bias.shape().rank() != 1 || bias.size() != w[0]) {
        throw std::invalid_argument("Expected [N,I] inputs, [O,I] weights and [O] bias");
    }
    Tensor out(Shape{d[0], w[0]});
    for (Size n = 0; n < d[0]; ++n) {
        for (Size o = 0; o < w[0]; ++o) {
            float sum = bias.data()[o];
            for (Size i = 0; i < d[1]; ++i) {
                sum += x.data()[n * d[1] + i] * weights.data()[o * w[1] + i];
            }
            out.data()[n * w[0] + o] = sum;
        }
    }
    return out;
}

} // namespace nce
