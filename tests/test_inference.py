"""Inference tests with the REAL saved CNN and real held-out test images."""
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.artifacts import artifact_paths
from src.data import InvalidImageError
from src.predict import LeafPredictor

have_model = artifact_paths()["model"].exists()
have_data = config.SPLIT_PATH.exists()
pytestmark = pytest.mark.skipif(not (have_model and have_data),
                                reason="Needs models/leaf_cnn.keras and data/splits.csv (download + train first).")


@pytest.fixture(scope="module")
def predictor():
    return LeafPredictor()


@pytest.fixture(scope="module")
def test_images():
    df = pd.read_csv(config.SPLIT_PATH)
    df = df[df["split"] == "test"]
    return pd.concat([g.sample(20, random_state=0) for _, g in df.groupby("label")])


def test_probabilities_valid(predictor, test_images):
    path = config.DATA_DIR / test_images.iloc[0]["path"]
    r = predictor.predict(path)
    assert set(r.probabilities) == set(config.CLASS_NAMES)
    assert sum(r.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert 0.5 <= r.confidence <= 1.0
    assert r.class_name in config.CLASS_NAMES


def test_real_held_out_accuracy_is_sensible(predictor, test_images):
    correct = [predictor.predict(config.DATA_DIR / p).class_index == lbl
               for p, lbl in zip(test_images["path"], test_images["label"])]
    assert np.mean(correct) >= 0.85, f"accuracy on 40 held-out images = {np.mean(correct):.2f}"


def test_upload_bytes_path_matches_file_path(predictor, test_images):
    path = config.DATA_DIR / test_images.iloc[1]["path"]
    from_path = predictor.predict(path)
    with open(path, "rb") as fh:
        from_stream = predictor.predict(io.BytesIO(fh.read()))
    assert from_path.probabilities == pytest.approx(from_stream.probabilities, abs=1e-6)


def test_png_upload_of_same_image_gives_same_class(predictor, test_images):
    path = config.DATA_DIR / test_images.iloc[2]["path"]
    buf = io.BytesIO()
    Image.open(path).save(buf, format="PNG")
    assert predictor.predict(buf.getvalue()).class_index == predictor.predict(path).class_index


def test_corrupt_upload_raises_clean_error(predictor):
    with pytest.raises(InvalidImageError):
        predictor.predict(b"\xff\xd8\xff\xe0 broken jpeg")
