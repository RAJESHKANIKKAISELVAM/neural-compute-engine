# Run the CPU benchmarks

From the repository root, install the [Python package](../docs/python.md)
from this checkout, then follow the [training guide](../docs/training.md)
to create data/mnist.npz and both checkpoints. Use the same compiler for
the extension and the native executable. These commands require Ninja,
CMake 3.24+, Git and GCC or Clang on PATH. On Windows use MSYS2 UCRT64
with its bin directory on PATH for the native runtime.

```sh
cmake -S . -B build/bench -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DNCE_BUILD_BENCHMARKS=ON
cmake --build build/bench
python benchmarks/benchmark_inference.py
python benchmarks/generate_report.py
```

Adjust [benchmark.toml](../configs/benchmark.toml) to change batch size,
seed, warm-ups or iterations. The Python driver supplies native float32
fixtures to the executable over standard input. Run through the driver.
A failed numerical comparison stops the run.

The driver replaces artifacts/benchmark.json with timings, configuration,
environment metadata and hashes. The report generator replaces
artifacts/benchmark.md. Preserve both elsewhere before rerunning if
comparing trials. See the [methodology](../docs/benchmarking.md) and
[recorded results](results.md).
