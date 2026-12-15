# CPU benchmark methodology

[Reproduce the run](../benchmarks/README.md) · [Recorded results](../benchmarks/results.md)

The driver selects a seeded batch from the checksum-verified MNIST test
archive, normalizes it once, and reuses it. Both native paths must agree
with the NumPy inference implementation within an absolute tolerance of
0.0001 plus 0.00001 times the absolute reference score. The comparison
happens before timing. The reference uses matrix products and sliding
windows without gradient tracking.

## Timing boundaries

- **native** runs the C++ executor on a prebuilt graph and a resident input.
  Each timed call includes scheduling, intermediate allocations, a read
  of one score and output destruction. It excludes startup, file I/O,
  parameter loading, graph construction and the Python runtime.
- **python_native** calls the installed extension with an ndarray. It
  includes Python dispatch, input copying and returning a NumPy copy.
- **numpy** starts and ends with ndarrays. Linear algebra thread limits
  are requested through environment variables before importing NumPy.
  The C++ kernels are single-threaded.
- **input_copy** and **output_copy** separately time Tensor construction
  and conversion to NumPy, including call and object disposal costs.
  Individual medians do not add up to an end-to-end measurement.
- **linear** and **conv2d** isolate each model's first learned layer with
  matching shapes, constant 0.01 weights and zero bias. The graph runs
  use the actual trained checkpoints.

C++ uses steady_clock and Python uses perf_counter_ns. Each path has
independent warm-up calls. Percentiles use linear interpolation. Throughput
is total images divided by the sum of timed intervals. It excludes gaps
between calls. A NumPy/native median ratio above one favors C++.

## Memory

Parameter bytes sum the four uncompressed float32 arrays. The intermediate
estimate uses the largest adjacent pair of operator outputs in each
sequential graph, since the executor creates a result before releasing
the previous tensor. It excludes inputs, constants, final scores, metadata
and allocator overhead. For batch one the MLP peak is (784 + 64) × 4 bytes.
The CNN peak is two 8 × 12 × 12 feature maps at four bytes per value.

Each model runs in a fresh native process. Windows PeakWorkingSetSize
or Unix getrusage reports its resident high-water mark through graph
timing, before the operator microbenchmark. It includes executable pages,
runtime, data loading, validation, graph storage and timing buffers.
Process peaks and logical tensor sizes overlap and must not be added.

## Interpretation

The recorded run repeatedly uses one resident image. CPU frequency,
background load, cache state and NumPy libraries can affect these results.
No CPU affinity or power profile was forced. The numbers describe this
host and workload only. Embedded hardware, cold starts and sustained
streaming performance remain unmeasured.
