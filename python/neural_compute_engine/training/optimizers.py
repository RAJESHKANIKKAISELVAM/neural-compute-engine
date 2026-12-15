import numpy as np


def sgd(params, grads, rate):
    if not np.isfinite(rate) or rate <= 0 or params.keys() != grads.keys():
        raise ValueError("Expected positive learning rate and matching gradients")
    for key, value in params.items():
        if grads[key].shape != value.shape or not np.isfinite(grads[key]).all():
            raise ValueError(f"Invalid gradient for {key}")
    for key in params:
        params[key] -= rate * grads[key]
