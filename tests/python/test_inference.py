import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

import neural_compute_engine as nce


def test_batched_cnn_against_numpy():
    rng = np.random.default_rng(42)
    w, b, fc, bias = [
        rng.standard_normal(shape, dtype=np.float32)
        for shape in [(3, 2, 3, 3), (3,), (5, 12), (5,)]
    ]
    params = [nce.Tensor(a) for a in (w, b, fc, bias)]

    def model(api, x, filters, offset, weights, intercept):
        y = api.conv2d(x, filters, offset, stride=2, padding=1)
        pooled = api.max_pool2d(api.relu(y), kernel=2, stride=2)
        return api.linear(api.flatten(pooled), weights, intercept)

    g = nce.Graph()
    node = g.input()
    scores = model(g, node, *map(g.constant, params))
    executor = nce.Executor()
    for batch in (2, 1):
        images = rng.standard_normal((batch, 2, 8, 8), dtype=np.float32)
        padded = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1)))
        windows = sliding_window_view(padded, (3, 3), axis=(2, 3))[:, :, ::2, ::2]
        conv = np.einsum("nchwkl,ockl->nohw", windows, w) + b[None, :, None, None]
        pooled = np.maximum(conv, 0).reshape(batch, 3, 2, 2, 2, 2).max(axis=(3, 5))
        expected = pooled.reshape(batch, -1) @ fc.T + bias
        x = nce.Tensor(images)
        for result in (model(nce, x, *params), executor.run(g, scores, {node: x})):
            np.testing.assert_allclose(result.numpy(), expected, rtol=1e-5, atol=1e-5)
