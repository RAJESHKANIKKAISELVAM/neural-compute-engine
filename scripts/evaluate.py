import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from neural_compute_engine.model_io import load
from neural_compute_engine.models import forward, native_predictor
from neural_compute_engine.training.trainer import evaluate
from prepare_dataset import DIGEST, prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["mlp", "cnn"])
    name = parser.parse_args().model
    path = Path(f"artifacts/{name}.npz")
    kind, params = load(path)
    if kind != name:
        raise ValueError("Checkpoint does not match requested model")
    with np.load(prepare(), allow_pickle=False) as data:
        x = data["x_test"][:, None].astype("f") / 255
        y = data["y_test"]
    native = native_predictor(kind, params)
    errors = []

    def checked(batch):
        actual = native(batch)
        expected, _ = forward(kind, params, batch)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
        errors.append(float(np.abs(actual - expected).max()))
        return actual

    report = evaluate(checked, x, y)
    report.update(model=kind, max_logit_error=max(errors), dataset_sha256=DIGEST,
                  checkpoint_sha256=sha256(path.read_bytes()).hexdigest())
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print({k: v for k, v in report.items() if k != "confusion_matrix"})


if __name__ == "__main__":
    main()
