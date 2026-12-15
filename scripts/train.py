import json
from pathlib import Path
import tomllib

import numpy as np

from neural_compute_engine.model_io import save
from neural_compute_engine.training.trainer import fit
from prepare_dataset import DIGEST, prepare


def train(kind):
    config = tomllib.loads(Path(f"configs/{kind}.toml").read_text(encoding="utf8"))
    with np.load(prepare(), allow_pickle=False) as data:
        x = data["x_train"][:, None].astype("f") / 255
        y = data["y_train"]
    params, history = fit(kind, x[:55000], y[:55000], (x[55000:], y[55000:]), **config)
    folder = Path("artifacts")
    folder.mkdir(exist_ok=True)
    save(folder / f"{kind}.npz", kind, params)
    report = dict(model=kind, config=config, history=history, dataset_sha256=DIGEST,
                  numpy=np.__version__, training_samples=55000, validation_samples=5000)
    (folder / f"{kind}_training.json").write_text(json.dumps(report, indent=2), encoding="utf8")
