#include "nce/operators.hpp"

namespace nce {

Tensor relu(const Tensor& input) {
    Tensor output(input);
    for (std::size_t i = 0; i < output.size(); ++i) {
        float& value = output.data()[i];
        if (value <= 0.0f) {
            value = 0.0f;
        }
    }
    return output;
}

} // namespace nce
