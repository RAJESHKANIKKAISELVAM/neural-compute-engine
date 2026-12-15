import numpy as np

from ..models import forward, initialize
from .losses import cross_entropy
from .optimizers import sgd


def fit(kind, images, labels, validation, *, seed, width, epochs, batch_size, rate):
    if min(epochs, batch_size, len(images)) < 1 or len(images) != len(labels):
        raise ValueError("Invalid training data or batch settings")
    rng = np.random.default_rng(seed)
    params = initialize(kind, width, rng)
    history = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(images))
        total = 0.0
        for start in range(0, len(images), batch_size):
            ids = order[start:start + batch_size]
            scores, backward = forward(kind, params, images[ids])
            loss, ds = cross_entropy(scores, labels[ids])
            sgd(params, backward(ds), rate)
            total += float(loss) * len(ids)

        def predict(x):
            return forward(kind, params, x)[0]

        metrics = evaluate(predict, *validation, batch_size)
        history.append(dict(epoch=epoch, train_loss=total / len(images),
                            validation_loss=metrics["loss"], validation_accuracy=metrics["accuracy"]))
        print(history[-1], flush=True)
    return params, history


def evaluate(predict, images, labels, batch_size=128):
    if not len(images) or len(labels) != len(images) or batch_size < 1:
        raise ValueError("Invalid evaluation data or batch size")
    counts = np.zeros((10, 10), dtype=np.int64)
    total = 0.0
    for start in range(0, len(images), batch_size):
        y = labels[start:start + batch_size]
        scores = predict(images[start:start + batch_size])
        loss, _ = cross_entropy(scores, y)
        total += float(loss) * len(y)
        np.add.at(counts, (y, scores.argmax(axis=1)), 1)
    return dict(samples=len(labels), accuracy=float(counts.trace() / len(labels)),
                loss=total / len(labels), confusion_matrix=counts.tolist())
