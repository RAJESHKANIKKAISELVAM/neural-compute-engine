"""Run from the repository root after training both models."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from neural_compute_engine import Tensor
from neural_compute_engine.model_io import load
from neural_compute_engine.models import native_predictor

from benchmark_memory import memory

BUILD = Path("build/bench")
EXE = BUILD / ("nce_bench.exe" if os.name == "nt" else "nce_bench")


def numpy_predict(kind, p, x):
    if kind == "cnn":
        windows = np.lib.stride_tricks.sliding_window_view(x, (5, 5), axis=(2, 3))
        cols = windows[:, :, ::2, ::2].transpose(0, 2, 3, 1, 4, 5).reshape(-1, 25)
        features = cols @ p["w1"].reshape(-1, 25).T + p["b1"]
        features = np.maximum(features, 0).reshape(len(x), 6, 2, 6, 2, -1)
        hidden = features.max(axis=(2, 4)).transpose(0, 3, 1, 2).reshape(len(x), -1)
    else:
        hidden = np.maximum(x.reshape(len(x), -1) @ p["w1"].T + p["b1"], 0)
    return hidden @ p["w2"].T + p["b2"]


def sample(fn, cfg):
    for _ in range(cfg["warmup"]):
        fn()
    times = []
    for _ in range(cfg["iterations"]):
        start = time.perf_counter_ns()
        fn()
        times.append(time.perf_counter_ns() - start)
    return times


def run(kind, x, cfg):
    path = Path(f"artifacts/{kind}.npz")
    name, params = load(path)
    if name != kind:
        raise ValueError("Wrong checkpoint")
    predict = native_predictor(kind, params)
    expected = numpy_predict(kind, params, x)
    np.testing.assert_allclose(predict(x), expected, rtol=1e-5, atol=1e-4)
    arrays = [x, *(params[key] for key in ("w1", "b1", "w2", "b2")), expected]
    fixture = b"".join(a.tobytes() for a in arrays)
    args = [str(EXE), kind, str(params["b1"].size), str(len(x)),
            str(cfg["warmup"]), str(cfg["iterations"])]
    output = subprocess.check_output(args, input=fixture).decode()
    samples = {}
    for line in output.splitlines():
        key, *values = line.split()
        samples[key] = list(map(int, values))
    peak, = samples.pop("peak_bytes")
    scores = Tensor(expected)
    samples.update(
        numpy=sample(lambda: numpy_predict(kind, params, x), cfg),
        python_native=sample(lambda: predict(x), cfg),
        input_copy=sample(lambda: Tensor(x), cfg),
        output_copy=sample(scores.numpy, cfg),
    )
    for values in samples.values():
        if len(values) != cfg["iterations"] or min(values) < 0:
            raise ValueError("Invalid timing samples")
    return dict(samples_ns=samples, memory=memory(kind, params, len(x), peak),
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def cpu_name():
    if os.name == "nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main():
    cfg = tomllib.loads(Path("configs/benchmark.toml").read_text())
    if any(type(cfg[k]) is not int or cfg[k] < 1 for k in ("iterations", "batch_size", "warmup")):
        raise ValueError("Positive integer settings required")
    cache = {}
    for line in (BUILD / "CMakeCache.txt").read_text().splitlines():
        if line.startswith("CMAKE_") and "=" in line:
            key, value = line.split("=", 1)
            cache[key.split(":")[0]] = value
    if cache["CMAKE_BUILD_TYPE"] != "Release":
        raise ValueError("Use a Release build")
    compiler = subprocess.check_output([cache["CMAKE_CXX_COMPILER"], "--version"], text=True)
    dataset = Path("data/mnist.npz")
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    if digest != "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1":
        raise ValueError("Unexpected MNIST archive")
    with np.load(dataset, allow_pickle=False) as archive:
        images = archive["x_test"]
    ids = np.random.default_rng(cfg["seed"]).choice(len(images), cfg["batch_size"], replace=False)
    x = images[ids, None].astype("f") / 255
    report = dict(config=cfg, cpu=cpu_name(), os=platform.platform(), python=sys.version.split()[0],
                  numpy=np.__version__, compiler=compiler.splitlines()[0],
                  flags=cache["CMAKE_CXX_FLAGS_RELEASE"], image_ids=ids.tolist(),
                  dataset_sha256=digest, binary_sha256=hashlib.sha256(EXE.read_bytes()).hexdigest(),
                  base_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  models={k: run(k, x, cfg) for k in ("mlp", "cnn")})
    Path("artifacts/benchmark.json").write_text(json.dumps(report), encoding="utf8")


if __name__ == "__main__":
    main()
