"""Export the standard eight-filter CNN and one test image for nce_infer."""

import argparse
from pathlib import Path

import numpy as np

from neural_compute_engine.model_io import load
from prepare_dataset import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    folder = Path("artifacts")
    kind, params = load(folder / "cnn.npz")
    if kind != "cnn" or len(params["b1"]) != 8:
        parser.error("The native example expects the default eight-filter CNN")
    with np.load(prepare(), allow_pickle=False) as data:
        images = data["x_test"]
        if not 0 <= args.index < len(images):
            parser.error("Index outside the MNIST test set")
        image = images[args.index]
        label = int(data["y_test"][args.index])
    payload = b"".join(params[k].astype("<f4").tobytes() for k in ("w1", "b1", "w2", "b2"))
    (folder / "cnn.nce").write_bytes(b"NCE1" + payload)
    (folder / "image.raw").write_bytes(image.tobytes())
    print(f"Exported test image {args.index}, expected digit {label}")


if __name__ == "__main__":
    main()
