"""Fetch the public MNIST archive verified against the Keras dataset manifest."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
DIGEST = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"


def prepare(path=Path("data/mnist.npz")):
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            payload = response.read()
    if sha256(payload).hexdigest() != DIGEST:
        raise ValueError(f"MNIST checksum mismatch for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("xb") as target:
            target.write(payload)
    return path


if __name__ == "__main__":
    print("Verified", prepare())
