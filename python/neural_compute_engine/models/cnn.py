from ..training.layers import conv2d, max_pool


def features(x, w, b):
    z, backward = conv2d(x, w, b, stride=2)
    pooled, unpool = max_pool(z.clip(min=0))

    def grad(dy):
        return backward(unpool(dy.reshape(pooled.shape)) * (z > 0))

    return pooled.reshape(len(x), -1), grad


def graph_features(g, x, w, b):
    return g.flatten(g.max_pool2d(g.relu(g.conv2d(x, w, b, stride=2))))
