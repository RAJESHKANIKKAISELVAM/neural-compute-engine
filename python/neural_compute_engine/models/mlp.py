from ..training.layers import dense


def features(x, w, b):
    z, backward = dense(x.reshape(len(x), -1), w, b)

    def grad(dy):
        return backward(dy * (z > 0))

    return z.clip(min=0), grad


def graph_features(g, x, w, b):
    return g.relu(g.linear(g.flatten(x), w, b))
