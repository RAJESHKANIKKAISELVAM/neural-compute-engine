"""MNIST classifiers sharing the same NumPy and native output layer."""

import numpy as np

from .. import Executor, Graph, Tensor
from ..training.layers import dense
from . import cnn, mlp

BACKENDS = {"mlp": mlp, "cnn": cnn}


def shapes(kind, width):
    if kind not in BACKENDS or width < 1:
        raise ValueError("Invalid model type or width")
    first = (width, 784) if kind == "mlp" else (width, 1, 5, 5)
    features = width if kind == "mlp" else width * 6 * 6
    return dict(w1=first, b1=(width,), w2=(10, features), b2=(10,))


def initialize(kind, width, rng):
    params = {}
    for name, shape in shapes(kind, width).items():
        if name.startswith("w"):
            scale = np.sqrt(2 / np.prod(shape[1:]))
            params[name] = (rng.standard_normal(shape) * scale).astype("f")
        else:
            params[name] = np.zeros(shape, dtype="f")
    return params


def forward(kind, params, x):
    hidden, first = BACKENDS[kind].features(x, params["w1"], params["b1"])
    scores, last = dense(hidden, params["w2"], params["b2"])

    def backward(ds):
        dh, dw2, db2 = last(ds)
        _, dw1, db1 = first(dh)
        return dict(w1=dw1, b1=db1, w2=dw2, b2=db2)

    return scores, backward


def native_predictor(kind, params):
    """Build a frozen inference graph once per checkpoint."""
    graph = Graph()
    x = graph.input()
    nodes = {k: graph.constant(Tensor(v)) for k, v in params.items()}
    hidden = BACKENDS[kind].graph_features(graph, x, nodes["w1"], nodes["b1"])
    output = graph.linear(hidden, nodes["w2"], nodes["b2"])
    executor = Executor()

    def predict(images):
        return executor.run(graph, output, {x: Tensor(images)}).numpy()

    return predict
