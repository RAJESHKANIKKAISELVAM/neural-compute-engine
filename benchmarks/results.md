# Local CPU inference results

13th Gen Intel(R) Core(TM) i7-13645HX on Windows-11-10.0.26300-SP0. c++.exe (Rev6, Built by MSYS2 project) 16.2.0 with `-O3 -DNDEBUG`. Python 3.13.14, NumPy 2.5.5.

Engine base commit `638ff8ad4c4f`. Batch 1, seed 42, MNIST test indices [892]. 100 warm-ups and 2,000 timed calls per path.

## Inference

| Model | Path | Median µs | P95 µs | P99 µs | Images/s |
| --- | --- | ---: | ---: | ---: | ---: |
| MLP | native | 19.90 | 21.30 | 22.70 | 49,756 |
| MLP | numpy | 5.90 | 6.30 | 7.00 | 167,272 |
| MLP | python_native | 21.50 | 23.20 | 26.30 | 45,808 |
| CNN | native | 20.30 | 21.90 | 23.20 | 48,843 |
| CNN | numpy | 23.20 | 25.70 | 35.40 | 40,370 |
| CNN | python_native | 22.00 | 23.50 | 25.90 | 45,017 |

- MLP NumPy median divided by C++ median was 0.30×.
- CNN NumPy median divided by C++ median was 1.14×.

## Isolated operations

| Model | Operation | Median µs | P95 µs | P99 µs |
| --- | --- | ---: | ---: | ---: |
| MLP | linear | 19.00 | 21.20 | 31.81 |
| MLP | input_copy | 0.90 | 0.90 | 1.10 |
| MLP | output_copy | 0.30 | 0.30 | 0.30 |
| CNN | conv2d | 16.50 | 17.70 | 18.40 |
| CNN | input_copy | 0.80 | 0.90 | 1.10 |
| CNN | output_copy | 0.30 | 0.30 | 0.40 |

## Memory

| Model | Parameters | Weights and biases KiB | Estimated peak intermediates KiB | Native process peak MiB |
| --- | ---: | ---: | ---: | ---: |
| MLP | 50,890 | 198.79 | 3.31 | 6.53 |
| CNN | 3,098 | 12.10 | 9.00 | 6.24 |

These measurements cover a repeated in-memory batch on this host. Throughput uses total timed duration. Intermediate bytes are calculated from tensor lifetimes. Process peaks include the native runtime and measurement buffers.

See [benchmark methodology](../docs/benchmarking.md) for timing boundaries.
