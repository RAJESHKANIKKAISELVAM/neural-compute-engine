# Neural Compute Engine

A C++17 CPU inference engine with a NumPy training pipeline. Train a digit
classifier in Python, export its weights, and run the CNN in a native
executable without a Python interpreter.

[Native quick start](#run-the-native-example) · [Training](docs/training.md) · [Architecture](docs/architecture.md) · [Benchmarks](benchmarks/results.md)

## What fits in 12 KiB of weights?

The CNN reached **94.72% accuracy** on 10,000 MNIST test images with 3,098
float32 parameters. Compared with the MLP, it used 93.9% fewer parameters
but needed more temporary tensor storage. Their median CPU latencies were
within 0.4 µs in this run.

| Model | Test accuracy | Parameters | Parameter storage | Peak intermediate estimate | Median | P99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLP | 94.10% | 50,890 | 198.79 KiB | 3.31 KiB | 19.90 µs | 22.70 µs |
| CNN | 94.72% | 3,098 | 12.10 KiB | 9.00 KiB | 20.30 µs | 23.20 µs |

Accuracy comes from the full test split. Latency covers a single repeated
in-memory image on an Intel Core i7-13645HX running Windows 11, GCC 16.2
Release, 100 warm-ups and 2,000 timed calls. Native inference beat the
NumPy reference on the CNN. NumPy was faster on the MLP. See the
[measurement boundaries](docs/benchmarking.md) and [reproduction steps](benchmarks/README.md).
ARM hardware and power consumption have not been tested.

## Run the native example

With CMake 3.24+, Ninja and a C++17 compiler on PATH, run from the repository root.

```sh
cmake -S . -B build/deploy -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DNCE_BUILD_EXAMPLES=ON
cmake --build build/deploy
./build/deploy/nce_infer
```

The synthetic check prints `Synthetic score = 5`. On Windows run
`.\build\deploy\nce_infer.exe`. The [deployment guide](docs/deployment.md)
covers trained weights, raw image input and runtime dependencies.

## How the engine works

```mermaid
flowchart LR
    A[NumPy training] --> B[NPZ checkpoint]
    B --> C[Python graph via pybind11]
    B --> D[Binary CNN export]
    D --> E[Native C++ executable]
    C --> F[C++ graph executor]
    E --> F
    F --> G[Float32 CPU operators]
    G --> H[Class scores]
```

The [executor](docs/graph.md) walks only the dependencies needed for the
requested output. It evaluates shared operations once and releases
temporary tensors after their final use. The [arithmetic](docs/operators.md)
and [CNN kernels](docs/cnn.md) use contiguous row-major storage and the
C++ standard library. The current implementation is single-threaded and
uses dynamic allocation.

## Train and evaluate

Use Python 3.11+ in a virtual environment. See [Windows setup and Python API](docs/python.md).
Training downloads MNIST on first use and verifies the archive checksum.

```sh
python -m pip install ".[test]"
python scripts/prepare_dataset.py
python scripts/train_mlp.py
python scripts/train_cnn.py
python scripts/evaluate.py --model mlp
python scripts/evaluate.py --model cnn
python scripts/export_cnn.py --index 0
./build/deploy/nce_infer artifacts/cnn.nce artifacts/image.raw
```

The evaluators compare native logits against NumPy on every test batch.
The [training guide](docs/training.md) documents data splits, configuration
and generated files. For a dataset-free demo, run
`python examples/cnn_inference.py` after installing the package.

## Verify the build

```sh
cmake --preset debug -DNCE_BUILD_EXAMPLES=ON
cmake --build --preset debug
ctest --preset debug
python -m pytest -q tests/python
```

Use `release` in all three native commands for optimized tests. The test
build finds GoogleTest 1.14+ or downloads a checksum-verified archive.
Tests cover shape and allocation errors, graph execution, gradient checks,
checkpoint reloads and numerical parity.

## Project origins

This independent implementation grew out of university coursework in
numerical computing and neural networks. No course source, grading scripts,
datasets or trained weights are included. See [third-party notices](THIRD_PARTY_NOTICES.md).
A project license has not yet been selected.
