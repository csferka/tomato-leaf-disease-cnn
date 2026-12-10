"""Image preprocessing / splitting tests. No trained model or dataset needed."""
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import config
from src.data import (
    InvalidImageError, assign_groups, dhash, leaf_key, make_dataset, near_duplicate_pairs, open_image,
    resize_for_model, split_by_group,
)


def image_bytes(fmt="PNG", size=(200, 150), mode="RGB", color=(30, 140, 60)) -> bytes:
    img = Image.new(mode, size, color if mode != "L" else 128)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_open_valid_images(fmt):
    img = open_image(image_bytes(fmt))
    assert img.mode == "RGB" and img.size == (200, 150)


def test_rgba_and_greyscale_are_converted_to_rgb():
    assert open_image(image_bytes("PNG", mode="RGBA", color=(1, 2, 3, 100))).mode == "RGB"
    assert open_image(image_bytes("PNG", mode="L")).mode == "RGB"


def test_corrupt_file_rejected():
    data = image_bytes("JPEG")
    with pytest.raises(InvalidImageError):
        open_image(b"this is not an image at all")
    with pytest.raises(InvalidImageError):
        open_image(data[: len(data) // 3])      # truncated JPEG


def test_unsupported_format_rejected():
    with pytest.raises(InvalidImageError, match="Unsupported"):
        open_image(image_bytes("GIF"))


def test_empty_tiny_and_oversized_rejected():
    with pytest.raises(InvalidImageError):
        open_image(b"")
    with pytest.raises(InvalidImageError, match="too small"):
        open_image(image_bytes("PNG", size=(10, 10)))
    with pytest.raises(InvalidImageError, match="larger"):
        open_image(image_bytes("PNG"), max_bytes=100)


def test_resize_shape_dtype_and_range():
    arr = resize_for_model(open_image(image_bytes("PNG", size=(640, 480))))
    assert arr.shape == (config.IMG_SIZE, config.IMG_SIZE, 3)
    assert arr.dtype == np.uint8
    assert 0 <= arr.min() and arr.max() <= 255


def test_dhash_detects_near_duplicates():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    a = Image.fromarray(base)
    b = Image.fromarray(np.clip(base.astype(int) + 3, 0, 255).astype(np.uint8))  # slightly brighter copy
    c = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))       # unrelated image
    hashes = np.array([dhash(a), dhash(b), dhash(c)], dtype=np.uint64)
    pairs = near_duplicate_pairs(hashes)
    assert (0, 1) in pairs and (0, 2) not in pairs and (1, 2) not in pairs


def test_leaf_key_rules():
    leaf_map = {"rs_hl 0001": ["Tomato___healthy:::7.0"]}
    assert leaf_key("Tomato___healthy", "uuid___RS_HL 0001.JPG", leaf_map) == "Tomato___healthy|map|7.0"
    a = leaf_key("Tomato___Late_blight", "u1___GHLB_PS Leaf 17 Day 9.jpg", {})
    b = leaf_key("Tomato___Late_blight", "u2___GHLB_PS Leaf 17.2 Day 12.jpg", {})
    assert a == b                                                   # same leaf, different days
    assert leaf_key("Tomato___healthy", "u3___CG1.JPG", {}) is None


def test_groups_never_cross_splits():
    n = 120
    manifest = pd.DataFrame({
        "folder": ["Tomato___healthy"] * 60 + ["Tomato___Late_blight"] * 60,
        "label": [0] * 60 + [1] * 60,
        "filename": [f"u{i}___GH_HL Leaf {i // 3}.JPG" for i in range(n)],   # 3 photos per leaf
    })
    hashes = np.arange(n, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)  # all far apart
    grouped = assign_groups(manifest, hashes, {})
    assert grouped["group"].nunique() == 40
    split = split_by_group(grouped)
    assert (split.groupby("group")["split"].nunique() == 1).all()
    assert set(split["split"]) == {"train", "val", "test"}


def test_augmentation_only_on_training_dataset():
    X = np.random.default_rng(0).integers(0, 255, (8, config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.uint8)
    y = np.zeros(8, dtype="int32")
    val1 = next(iter(make_dataset(X, y, training=False)))[0].numpy()
    val2 = next(iter(make_dataset(X, y, training=False)))[0].numpy()
    assert np.array_equal(val1, val2) and np.array_equal(val1, X.astype("float32"))  # untouched
    train = next(iter(make_dataset(X, y, training=True)))[0].numpy()
    assert train.shape == val1.shape and not np.allclose(np.sort(train.ravel()), np.sort(val1.ravel()))
