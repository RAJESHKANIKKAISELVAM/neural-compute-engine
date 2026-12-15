# Origins and third-party notices

The project grew out of university coursework in numerical computing and
neural networks. The engine, bindings, training pipeline and tests were
written independently for this repository. Course templates, reference
implementations, grading infrastructure and course data are excluded.

## Dependencies

| Component | Role | Distribution |
| --- | --- | --- |
| [pybind11](https://github.com/pybind/pybind11) | C++ bindings | Header code compiled into the optional extension. See the [upstream notice](notices/pybind11.txt). |
| [NumPy](https://numpy.org/) | Training and Python arrays | Installed separately by pip |
| [GoogleTest](https://github.com/google/googletest) | Native tests | Located by CMake or fetched into the build directory |
| [pytest](https://pytest.org/) | Python tests | Optional test dependency |
| [scikit-build-core](https://scikit-build-core.readthedocs.io/) | Python package builder | Isolated build dependency |
| [CMake](https://cmake.org/) and [Ninja](https://ninja-build.org/) | Native build tools | Installed separately |

The [MNIST](https://keras.io/api/datasets/mnist/) handwritten digits
dataset is credited to Yann LeCun, Corinna Cortes and Christopher Burges.
The preparation script uses the archive and checksum referenced by the
[Keras loader](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py).
Data, trained weights and generated binaries stay outside the source tree
distributed through Git. Review applicable notices for the toolchain and
libraries included in any separately distributed binary.

Third-party notices apply to their respective components. A license for
the project's original code has not been selected.
