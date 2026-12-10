"""Inference on a single uploaded image with the saved CNN.

uploaded bytes -> open_image (validate, EXIF, RGB) -> resize_for_model (128x128 uint8)
-> saved CNN (its first layer rescales to [0,1]) -> softmax probabilities
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import config
from .artifacts import load_artifacts
from .data import open_image, resize_for_model


@dataclass
class LeafPrediction:
    class_index: int
    class_name: str
    diseased: bool
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    uncertain: bool = False


class LeafPredictor:
    def __init__(self, models_dir: Path = config.MODELS_DIR):
        loaded = load_artifacts(models_dir)
        self.model = loaded["model"]
        self.class_mapping = loaded["class_mapping"]
        self.metadata = loaded["metadata"]
        self.img_size = int(self.metadata.get("img_size", config.IMG_SIZE))
        expected = (None, self.img_size, self.img_size, 3)
        if tuple(self.model.input_shape) != expected:
            raise ValueError(f"Model expects input {self.model.input_shape}, metadata says {expected}.")

    def predict_array(self, batch_uint8: np.ndarray) -> np.ndarray:
        """(N, H, W, 3) uint8 -> (N, n_classes) probabilities."""
        return self.model.predict(np.asarray(batch_uint8, dtype="float32"), verbose=0)

    def predict(self, source) -> LeafPrediction:
        """source: path, bytes or file-like object. Raises InvalidImageError for bad files."""
        img = open_image(source, max_bytes=config.MAX_UPLOAD_MB * 1024 * 1024)
        x = resize_for_model(img, self.img_size)
        proba = self.predict_array(x[None])[0]
        idx = int(np.argmax(proba))
        info = self.class_mapping[str(idx)]
        return LeafPrediction(
            class_index=idx,
            class_name=info["display"],
            diseased=bool(info["diseased"]),
            confidence=float(proba[idx]),
            probabilities={self.class_mapping[str(i)]["display"]: float(p) for i, p in enumerate(proba)},
            uncertain=float(proba[idx]) < config.UNCERTAIN_BELOW,
        )
