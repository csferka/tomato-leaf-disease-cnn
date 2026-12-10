"""Train the leaf CNN end to end.

Run from inside the CNN folder:
    python -m src.download_data     # once
    python -m src.train             # ~15 min on a laptop CPU
    python -m src.train --smoke     # 1 epoch on 256 images, writes to outputs/smoke/
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from . import config  # noqa: E402
from .artifacts import save_artifacts  # noqa: E402
from .data import build_splits, load_arrays, make_dataset  # noqa: E402
from .evaluate import classification_metrics, plot_confusion, plot_history  # noqa: E402
from .model import build_cnn, callbacks  # noqa: E402


def build_metadata(splits_df, results, hist, train_seconds) -> dict:
    counts = splits_df.groupby(["split", "folder"]).size().unstack().to_dict(orient="index")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"source": f"https://github.com/{config.GITHUB_REPO}", "commit": config.GITHUB_COMMIT,
                    "licence": "CC BY-SA 3.0", "classes": config.CLASS_FOLDERS},
        "img_size": config.IMG_SIZE,
        "preprocessing": "open_image (EXIF transpose, RGB) -> bilinear resize to IMG_SIZE -> uint8; "
                         "model's first layer Rescaling(1/255)",
        "split_counts": {k: {kk: int(vv) for kk, vv in v.items()} for k, v in counts.items()},
        "n_groups": int(splits_df["group"].nunique()),
        "epochs_trained": len(hist["loss"]),
        "train_seconds": round(train_seconds, 1),
        "metrics": results,
        "uncertain_below": config.UNCERTAIN_BELOW,
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__},
    }


def run(epochs: int = config.MAX_EPOCHS, models_dir: Path = config.MODELS_DIR,
        outputs_dir: Path = config.OUTPUTS_DIR, limit: int | None = None) -> dict:
    keras.utils.set_random_seed(config.SEED)
    outputs_dir = Path(outputs_dir); outputs_dir.mkdir(parents=True, exist_ok=True)

    splits_df = build_splits()
    parts = {s: splits_df[splits_df["split"] == s] for s in ("train", "val", "test")}
    if limit:
        parts = {s: d.sample(min(limit, len(d)), random_state=config.SEED) for s, d in parts.items()}
    arrays = {s: load_arrays(d) for s, d in parts.items()}
    print({s: a[0].shape for s, a in arrays.items()})

    train_ds = make_dataset(*arrays["train"], training=True)
    val_ds = make_dataset(*arrays["val"], training=False)

    model = build_cnn()
    start = time.time()
    # shuffle=False: the tf.data pipeline already reshuffles every epoch.
    history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks(), verbose=2, shuffle=False)
    train_seconds = time.time() - start
    hist = {k: [float(v) for v in vals] for k, vals in history.history.items() if k != "learning_rate"}

    results = {}
    for s in ("val", "test"):
        X, y = arrays[s]
        results[s] = classification_metrics(y, model.predict(X.astype("float32"), verbose=0))
    print(json.dumps({s: {k: v for k, v in r.items() if k != "confusion_matrix"} for s, r in results.items()}, indent=2))

    plot_history(hist, outputs_dir / "learning_curves.png")
    plot_confusion(results["test"]["confusion_matrix"], "CNN - test set", outputs_dir / "confusion_matrix_test.png")
    plt.close("all")

    metadata = build_metadata(splits_df, results, hist, train_seconds)
    paths = save_artifacts(model, metadata, models_dir)
    (outputs_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    (outputs_dir / "history.json").write_text(json.dumps(hist))
    print("Saved:", *[str(p) for p in paths.values()], sep="\n  ")
    return {"metadata": metadata, "history": hist, "paths": paths}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the tomato leaf CNN.")
    parser.add_argument("--smoke", action="store_true", help="1 epoch on a small subset into outputs/smoke/")
    parser.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    args = parser.parse_args()
    if args.smoke:
        d = config.OUTPUTS_DIR / "smoke"
        run(epochs=1, models_dir=d / "models", outputs_dir=d, limit=256)
    else:
        run(epochs=args.epochs)


if __name__ == "__main__":
    main()
