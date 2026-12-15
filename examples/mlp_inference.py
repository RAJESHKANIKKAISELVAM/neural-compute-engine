"""Two dense layers with synthetic weights, evaluated on the native CPU backend."""

import numpy as np

import neural_compute_engine as nce

graph = nce.Graph()
x = graph.input()


def constant(values):
    return graph.constant(nce.Tensor(np.asarray(values, dtype=np.float32)))


hidden = graph.relu(graph.linear(x, constant([[1, -1], [-1, 1]]), constant([0, 0])))
scores = graph.linear(hidden, constant([[2, -1], [-1, 2]]), constant([0.5, 0.5]))
batch = nce.Tensor(np.array([[3, 1], [1, 3]], dtype=np.float32))
print(nce.Executor().run(graph, scores, {x: batch}).numpy())
