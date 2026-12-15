import numpy as np
import pytest

from neural_compute_engine.model_io import load, save
from neural_compute_engine.models import forward, initialize, native_predictor
from neural_compute_engine.training.layers import conv2d, max_pool
from neural_compute_engine.training.losses import cross_entropy
from neural_compute_engine.training.trainer import evaluate, fit


def difference(fn, array, index, step=1e-6):
    old = array[index]
    try:
        array[index] = old + step
        plus = fn()
        array[index] = old - step
        minus = fn()
    finally:
        array[index] = old
    return (plus - minus) / (2 * step)


def test_overlapping_conv_all_gradients():
    rng = np.random.default_rng(7)
    args = [rng.normal(size=s) for s in [(1, 2, 4, 5), (2, 2, 3, 2), (2,)]]
    y, backward = conv2d(*args, stride=1)
    delta = rng.normal(size=y.shape)

    def objective():
        return (conv2d(*args, stride=1)[0] * delta).sum()

    for arr, grad in zip(args, backward(delta), strict=True):
        for idx in np.ndindex(arr.shape):
            np.testing.assert_allclose(grad[idx], difference(objective, arr, idx), atol=1e-7)


def test_pool_ties_and_routing():
    x = np.array([[[[1., 1., 2., 3.], [1., 1., 5., 4.]]]])
    out, backward = max_pool(x)
    np.testing.assert_array_equal(out, [[[[1, 5]]]])
    np.testing.assert_array_equal(backward(out), [[[[1, 0, 0, 0], [0, 0, 5, 0]]]])


@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_end_to_end_gradients(kind):
    rng = np.random.default_rng(9)
    x = rng.normal(size=(3, 1, 28, 28))
    y = np.array([2, 3, 4])
    params = {k: v.astype("d") for k, v in initialize(kind, 5, rng).items()}
    scores, backward = forward(kind, params, x)
    grads = backward(cross_entropy(scores, y)[1])

    def objective():
        return cross_entropy(forward(kind, params, x)[0], y)[0]

    for key, grad in grads.items():
        idx = np.unravel_index(np.abs(grad).argmax(), grad.shape)
        np.testing.assert_allclose(grad[idx], difference(objective, params[key], idx), atol=1e-6)


@pytest.mark.parametrize("kind", ["mlp", "cnn"])
def test_reproducible_training_and_native_reload(kind, tmp_path):
    rng = np.random.default_rng(123)
    x = rng.random((7, 1, 28, 28), dtype=np.float32)
    y = np.arange(7)
    settings = dict(seed=42, width=4, epochs=2, batch_size=3, rate=0.01)
    params, history = fit(kind, x, y, (x, y), **settings)
    repeat, _ = fit(kind, x, y, (x, y), **settings)
    assert len(history) == 2
    for key in params:
        np.testing.assert_array_equal(params[key], repeat[key])
    path = tmp_path / "model.npz"
    save(path, kind, params)
    predict = native_predictor(*load(path))
    np.testing.assert_allclose(predict(x), forward(kind, params, x)[0], atol=1e-5)
    report = evaluate(predict, x, y, batch_size=3)
    counts = np.array(report["confusion_matrix"])
    assert counts.sum() == len(x)
    assert counts.trace() / len(x) == report["accuracy"]


def test_bad_checkpoints(tmp_path):
    path = tmp_path / "broken.npz"
    np.savez(path, version=99)
    with pytest.raises(ValueError):
        load(path)
    params = initialize("cnn", 3, np.random.default_rng(42))
    params["w2"][0, 0] = np.nan
    with pytest.raises(ValueError):
        save(path, "cnn", params)


def test_extreme_scores_and_invalid_labels():
    scores = np.array([[10000., -10000.]])
    loss, grad = cross_entropy(scores, np.array([1]))
    assert loss == 20000
    np.testing.assert_array_equal(grad, [[1, -1]])
    with pytest.raises(ValueError):
        cross_entropy(scores, np.array([-1]))
