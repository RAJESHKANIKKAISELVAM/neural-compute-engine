# Standalone CPU inference

The native example builds without Python, NumPy, GoogleTest or a network
connection. Use CMake 3.24+, Ninja and a C++17 compiler from the project root.

```sh
cmake -S . -B build/deploy -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DNCE_BUILD_EXAMPLES=ON
cmake --build build/deploy
./build/deploy/nce_infer
```

The built-in smoke test applies a convolution, ReLU, pooling and a linear
layer to a synthetic image. It prints `Synthetic score = 5` and exits zero.
On Windows use `.\build\deploy\nce_infer.exe` with the matching compiler
runtime on PATH. The tested MSYS2 UCRT64 build imports libgcc and libstdc++.
Keep the runtime available on the target system.

## Run a trained CNN

On the training machine, follow the [training guide](training.md) to
produce the default eight-filter checkpoint. Export it with one test image.

```sh
python scripts/export_cnn.py --index 0
./build/deploy/nce_infer artifacts/cnn.nce artifacts/image.raw
```

The exporter overwrites the two generated files. The executable reads
them directly and prints the predicted digit and ten unnormalized class
scores. Only the second command runs on the inference host. Build for
the target OS and architecture. The model file is portable across
supported float32 hosts. The executable is platform specific.

## File contract

The fixed model format starts with four ASCII bytes `NCE1`, followed
by 3,098 little-endian IEEE 754 float32 values in row-major order.
The complete file occupies 12,396 bytes.

| Parameter | Shape | Values |
| --- | --- | ---: |
| Convolution filters | 8 × 1 × 5 × 5 | 200 |
| Convolution bias | 8 | 8 |
| Output weights | 10 × 288 | 2,880 |
| Output bias | 10 | 10 |

The input is exactly 784 unsigned bytes, a 28 × 28 grayscale image in
row-major order with bright strokes on a dark background. The executable
divides each pixel by 255. The format has no authenticity or integrity
protection. Use trusted local exports. No dataset or weights are bundled.

## Deployment scope

The executable loads one image per invocation. The [benchmarks](benchmarking.md)
time a reused in-memory graph and exclude process startup and file I/O.
Windows x64 was tested locally. ARM, microcontroller targets, power draw,
real-time deadlines and constrained-memory operation remain unverified.
