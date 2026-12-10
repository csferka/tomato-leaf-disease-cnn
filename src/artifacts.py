"""Save / load the trained CNN, its class mapping and metadata."""
from __future__ import annotations

import json
from pathlib import Path

import keras

from . import config


class ArtifactsMissingError(FileNotFoundError):
    pass


TRAIN_HINT = (
    "Train the model first, from inside the CNN folder:\n"
    "    python -m src.download_data      # once, ~61 MB\n"
    "    python -m src.train\n"
    "or run every cell of notebooks/02_plant_leaf_cnn.ipynb."
)


def artifact_paths(models_dir: Path = config.MODELS_DIR) -> dict[str, Path]:
    models_dir = Path(models_dir)
    return {
        "model": models_dir / config.MODEL_FILENAME,
        "class_mapping": models_dir / config.CLASS_MAP_FILENAME,
        "metadata": models_dir / config.METADATA_FILENAME,
    }


def class_mapping() -> dict:
    """index -> class info. Saved next to the model so predictions can be named."""
    return {str(i): c for i, c in enumerate(config.CLASSES)}


def save_artifacts(model, metadata: dict, models_dir: Path = config.MODELS_DIR) -> dict[str, Path]:
    paths = artifact_paths(models_dir)
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    model.save(paths["model"])
    paths["class_mapping"].write_text(json.dumps(class_mapping(), indent=2))
    paths["metadata"].write_text(json.dumps(metadata, indent=2))
    return paths


def load_artifacts(models_dir: Path = config.MODELS_DIR) -> dict:
    paths = artifact_paths(models_dir)
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise ArtifactsMissingError("Missing trained artifacts:\n  " + "\n  ".join(missing) + "\n\n" + TRAIN_HINT)
    return {
        "model": keras.models.load_model(paths["model"]),
        "class_mapping": json.loads(paths["class_mapping"].read_text()),
        "metadata": json.loads(paths["metadata"].read_text()),
    }
