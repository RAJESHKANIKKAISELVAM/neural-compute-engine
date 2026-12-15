"""Convolution, ReLU, pooling and two output scores using synthetic inputs."""

import numpy as np

import neural_compute_engine as nce

images = nce.Tensor(np.arange(32, dtype=np.float32).reshape(2, 1, 4, 4))
filters = nce.Tensor(np.full((1, 1, 2, 2), 0.25, dtype=np.float32))
features = nce.relu(nce.conv2d(images, filters, nce.Tensor([-10])))
pooled = nce.max_pool2d(features, kernel=3)
scores = nce.linear(nce.flatten(pooled), nce.Tensor([[1], [-1]]), nce.Tensor([0, 0]))
print(scores.numpy())
