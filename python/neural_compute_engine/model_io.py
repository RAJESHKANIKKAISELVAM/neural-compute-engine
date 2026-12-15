"""Versioned, pickle-free float32 checkpoints."""

import numpy as np

from .models import shapes


def validate(kind, params):
    if "b1" not in params:
        raise ValueError("Missing first layer bias")
    expected = shapes(kind, params["b1"].size)
    if expected.keys() != params.keys():
        raise ValueError("Unexpected parameter names")
    for key, shape in expected.items():
        arr = params[key]
        if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"Invalid parameter {key}")


def save(path, kind, params):
    validate(kind, params)
    np.savez_compressed(path, version=1, kind=kind, **params)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        if "version" not in archive or archive["version"].item() != 1:
            raise ValueError("Unsupported model version")
        if "kind" not in archive:
            raise ValueError("Missing model type")
        kind = str(archive["kind"].item())
        params = {k: archive[k] for k in archive.files if k not in ("version", "kind")}
    validate(kind, params)
    return kind, params
