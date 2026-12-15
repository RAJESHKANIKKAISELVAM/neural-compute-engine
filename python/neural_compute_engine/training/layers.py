"""Stateless layer operations. Each forward pass returns its own backward function."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def dense(x, w, b):
    def backward(dy):
        return dy @ w, dy.T @ x, dy.sum(axis=0)

    return x @ w.T + b, backward


def conv2d(x, w, b, stride=2):
    """Valid NCHW cross-correlation with OIHW filters."""
    kh, kw = w.shape[-2:]
    windows = sliding_window_view(x, (kh, kw), axis=(2, 3))[:, :, ::stride, ::stride]
    n, channels, h, width = windows.shape[:4]
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * h * width, -1)
    kernels = w.reshape(len(w), -1)
    out = (cols @ kernels.T + b).reshape(n, h, width, -1).transpose(0, 3, 1, 2)

    def backward(dy):
        delta = dy.transpose(0, 2, 3, 1).reshape(len(cols), -1)
        dw = (delta.T @ cols).reshape(w.shape)
        patches = (delta @ kernels).reshape(n, h, width, channels, kh, kw)
        dx = np.zeros_like(x)
        # Overlapping windows contribute independently to the same input pixels.
        for i in range(kh):
            for j in range(kw):
                region = dx[:, :, i:i + stride*h:stride, j:j + stride*width:stride]
                region += patches[..., i, j].transpose(0, 3, 1, 2)
        return dx, dw, delta.sum(axis=0)

    return out, backward


def max_pool(x):
    """Non-overlapping 2x2 pooling. Route ties to the first maximum."""
    n, c, h, w = x.shape
    if h % 2 or w % 2:
        raise ValueError("Training pooling requires even spatial dimensions")
    blocks = x.reshape(n, c, h//2, 2, w//2, 2).swapaxes(3, 4)
    flat = blocks.reshape(n, c, h//2, w//2, 4)
    winners = flat.argmax(axis=-1, keepdims=True)

    def backward(dy):
        routed = np.zeros_like(flat)
        np.put_along_axis(routed, winners, dy[..., None], axis=-1)
        return routed.reshape(blocks.shape).swapaxes(3, 4).reshape(x.shape)

    return flat.max(axis=-1), backward
