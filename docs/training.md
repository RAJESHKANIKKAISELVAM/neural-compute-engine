# MNIST training and evaluation

Install the package from the current checkout using the [Python guide](python.md).
Run these commands from the repository root. For the recorded Windows run,
PowerShell used `$env:OPENBLAS_NUM_THREADS = "1"` before starting Python.

```sh
python scripts/prepare_dataset.py
python scripts/train_mlp.py
python scripts/train_cnn.py
python scripts/evaluate.py --model mlp
python scripts/evaluate.py --model cnn
```

The preparation script retrieves the MNIST handwritten digits dataset by
Yann LeCun, Corinna Cortes and Christopher Burges from the public archive
listed in the [Keras MNIST loader](https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py).
It verifies SHA-256 on download and reuse. Training and evaluation also
call this check. No Keras runtime is needed. Keep the dataset local.

## Protocol

Convert grayscale pixels to float32, divide by 255 and insert the channel
axis. Use the first 55,000 training images for SGD and the remaining 5,000
for validation. Shuffle only training indices each epoch. Keep the final
epoch parameters. Evaluation reads the separate 10,000 test images.

Both models use He initialization, zero biases, seed 42, batch size 128,
three epochs, mean softmax cross-entropy and plain SGD.

| Config | Feature extraction | Output | Learning rate |
| --- | --- | --- | --- |
| [MLP](../configs/mlp.toml) | Flatten, 784 to 64 dense, ReLU | 64 to 10 | 0.10 |
| [CNN](../configs/cnn.toml) | Eight 5×5 filters, stride 2, valid padding, ReLU, 2×2 max pooling, flatten | 288 to 10 | 0.05 |

NumPy computes gradients. Training writes version 1 NPZ files with model
kind and four float32 arrays (w1, b1, w2, b2). Loading disables pickle
and validates dimensions and finite values. Only load trusted checkpoints.
The evaluator reconstructs the C++ graph and checks every batch against
NumPy with absolute tolerance 1e-4 and relative tolerance 1e-5.

## Local outputs

Each run replaces the matching files under the ignored artifacts directory.
Retrain and reevaluate together after changing a config. Archive prior
outputs separately if you need to compare runs.

- MODEL.npz holds the final weights.
- MODEL_training.json records the config, dataset digest, NumPy version and epoch history.
- MODEL.json records test loss, accuracy, maximum absolute logit difference,
  dataset and checkpoint digests, and confusion counts by true row and predicted column.

## Recorded run

Windows x64, CPython 3.13.14, NumPy 2.5.5, GCC 16.2.0. Scores below come
from one run with the supplied configs. Floating-point results can vary
across systems.

| Model | Correct / test samples | Accuracy | Mean test loss | Max absolute logit difference |
| --- | ---: | ---: | ---: | ---: |
| MLP | 9,410 / 10,000 | 94.10% | 0.20209 | 6.68e-6 |
| CNN | 9,472 / 10,000 | 94.72% | 0.18795 | 9.54e-6 |

Run `python -m pytest -q tests/python` for offline tests including
finite differences, pooling tie behavior, deterministic training on small
synthetic inputs and native checkpoint inference.
