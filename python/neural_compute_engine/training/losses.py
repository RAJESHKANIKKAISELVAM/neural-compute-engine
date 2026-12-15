import numpy as np


def cross_entropy(scores, labels):
    """Return mean softmax cross-entropy and its derivative with respect to logits."""
    if scores.ndim != 2 or not len(scores) or labels.shape != (len(scores),):
        raise ValueError("Expected nonempty [batch, classes] scores and [batch] targets")
    if (labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() >= scores.shape[1]):
        raise ValueError("Class index out of range")
    rows = np.arange(len(scores))
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    sums = exp.sum(axis=1, keepdims=True)
    loss = (np.log(sums[:, 0]) - shifted[rows, labels]).mean()
    gradient = exp / sums
    gradient[rows, labels] -= 1
    return loss, gradient / len(scores)
