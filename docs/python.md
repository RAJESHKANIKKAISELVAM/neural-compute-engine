# Python interface

The package uses scikit-build-core and pybind11. A normal native CMake
build leaves NCE_BUILD_PYTHON off. Installing the package enables the
extension and disables native test downloads for that build.

## Windows with MSYS2 UCRT64 and 64-bit CPython

Run in PowerShell from the project root. Create the virtual environment
with Windows Python before adding MSYS2 to the current process PATH.

```powershell
python -m venv .venv
$env:Path = "$pwd\.venv\Scripts;C:\msys64\ucrt64\bin;$env:Path"
$env:CXX = "C:/msys64/ucrt64/bin/g++.exe"
$env:CMAKE_GENERATOR = "Ninja"
python -m pip install cmake ninja
python -m pip install ".[test]"
python -m pytest -q tests/python
```

## Arrays and ownership

`Tensor(array)` converts real numeric input to contiguous float32 and copies
it into native storage. Conversion may round values. `tensor.numpy()` returns
an independent array. Both directions allocate memory. The read-only
properties `shape`, `size` and `nbytes` expose dimensions, element count and
payload bytes. Graph constants own a copy. Execution borrows feed tensors
only during the call and returns an owning tensor.

## Graph example

```python
import neural_compute_engine as nce

g = nce.Graph()
x = g.input()
y = g.relu(g.scale(x, 2.0))
executor = nce.Executor()
print(executor.run(g, y, {x: nce.Tensor([-1, 3])}).numpy())  # [0. 6.]
```

Use the original input handles as dictionary keys. Missing feeds, foreign
nodes and incompatible shapes raise ValueError. Invalid feed types raise
TypeError. The same [arithmetic](operators.md) and [CNN](cnn.md) operations
are available on the module for tensors and on Graph for node handles.
See the [graph example](../examples/mlp_inference.py) and
[direct CNN example](../examples/cnn_inference.py).
