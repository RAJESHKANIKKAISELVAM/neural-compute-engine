# Neural Compute Engine

A C++17 CPU library for building neural network workloads. It provides owned float32 tensors,
checked indexing and [CPU operators](docs/operators.md) for arithmetic, matrix
multiplication and ReLU. The [graph executor](docs/graph.md) runs reusable
computations with new input tensors. The [CNN backend](docs/cnn.md) supports convolution,
max pooling, flattening and fully connected layers. The optional Python package exposes all ten operators and graph execution.

## MNIST classifiers

Train an MLP or CNN with NumPy, then evaluate the saved weights through
the native graph executor. In one three-epoch run on the 10,000-image
MNIST test set, the MLP reached 94.10% accuracy and the CNN reached 94.72%.
See the [training guide](docs/training.md) for the split, configuration,
commands and NumPy parity checks.

## CPU benchmarks

On an Intel Core i7-13645HX with batch size one, median native inference
took 19.9 µs for the MLP and 20.3 µs for the CNN. The CNN used 12.10 KiB
of float32 parameters compared with 198.79 KiB for the MLP. These figures
cover a repeated in-memory image on Windows. See the [full results](benchmarks/results.md)
and [reproduction steps](benchmarks/README.md).

## Python quick start

Use Python 3.11+ in a virtual environment with a C++17 toolchain, CMake
3.24+ and Ninja available. From the repository root run:

```sh
python -m pip install ".[test]"
python -m pytest -q tests/python
python examples/mlp_inference.py
python examples/cnn_inference.py
```

```python
import numpy as np
import neural_compute_engine as nce

x = nce.Tensor(np.ones((1, 3), dtype=np.float32))
w = nce.Tensor(np.ones((2, 3), dtype=np.float32))
b = nce.Tensor(np.zeros(2, dtype=np.float32))
print(nce.relu(nce.linear(x, w, b)).numpy())  # [[3. 3.]]
```

See the [Python guide](docs/python.md) for Windows setup, memory ownership
and graph execution. The examples use synthetic weights.

## Build and test

Use CMake 3.24+, Ninja and a C++17 compiler on your PATH. The test build
uses an installed GoogleTest 1.14+ package or downloads a checksum-verified
1.14.0 archive on first configuration.

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

On Windows with MSYS2 UCRT64, run the following in PowerShell from the
repository root before configuring if you need local build tools. Skip the
first command when the tools are already installed in `build/tools`.

```powershell
python -m pip install --target build/tools cmake==3.31.6 ninja==1.11.1.4
$env:Path = "$pwd\build\tools\cmake\data\bin;$pwd\build\tools\bin;C:\msys64\ucrt64\bin;$env:Path"
```

Use `release` in all three commands for an optimized build. For an offline
library-only build, run `cmake -S . -B build/core -DBUILD_TESTING=OFF`
followed by `cmake --build build/core`.

## Use a tensor

Link your CMake executable to `nce` with `target_link_libraries`.

```cpp
#include "nce/tensor.hpp"

int main() {
    nce::Tensor image(nce::Shape{1, 28, 28});
    image.at({0, 4, 7}) = 1.0f;
    return image.data()[119] == 1.0f ? 0 : 1;
}
```

The example stores one channel of 28 × 28 pixels in 3,136 bytes of element
storage. See [architecture](docs/architecture.md) for ownership and indexing.

## Origins

This independent implementation builds on concepts studied in university
coursework on numerical computing and neural networks. It includes no course
source, grading scripts, datasets or trained weights.
