import numpy as np
import pytest

import neural_compute_engine as nce


@pytest.mark.parametrize("shape", [(), (0, 3), (2, 3), (1, 2, 1, 2, 3)])
def test_metadata_and_roundtrip(shape):
    a = np.ones(shape, dtype=np.float64)
    t = nce.Tensor(a)
    assert (t.shape, t.size, t.nbytes) == (shape, a.size, 4 * a.size)
    np.testing.assert_array_equal(t.numpy(), a.astype("f"), strict=True)


def test_strided_copy_ownership():
    a = np.arange(12).reshape(3, 4).T[::-1]
    expected = a.astype("f")
    t = nce.Tensor(a)
    a.fill(-1)
    t.numpy().fill(0)
    np.testing.assert_array_equal(t.numpy(), expected, strict=True)


def test_direct_and_graph_arithmetic():
    a = np.array([[1, -2], [3, 4]], dtype="f")
    b = np.array([[2, 1], [0, -3]], dtype="f")

    def compute(api, x, y):
        z = api.multiply(api.add(x, y), api.subtract(x, y))
        return api.relu(api.scale(api.matmul(z, y), -0.5))

    expected = np.maximum(0, -0.5 * (((a + b) * (a - b)) @ b))
    ta, tb = nce.Tensor(a), nce.Tensor(b)
    np.testing.assert_allclose(compute(nce, ta, tb).numpy(), expected)
    g = nce.Graph()
    x, y = g.input(), g.input()
    out = compute(g, x, y)
    actual = nce.Executor().run(g, out, {x: ta, y: tb})
    np.testing.assert_allclose(actual.numpy(), expected)


def test_graph_validation():
    g = nce.Graph()
    x = g.input()
    run = nce.Executor().run
    with pytest.raises(ValueError):
        run(g, x)
    with pytest.raises(TypeError):
        run(g, x, {x: np.ones(1)})
    with pytest.raises(ValueError):
        g.add(x, nce.Graph().input())
    with pytest.raises(ValueError):
        nce.add(nce.Tensor([1]), nce.Tensor([[1]]))
    const = g.constant(nce.Tensor([4]))
    np.testing.assert_array_equal(run(g, const).numpy(), [4])
