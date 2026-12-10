"""Image loading, leakage-aware grouping, splitting and tf.data pipelines."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError

from . import config


class InvalidImageError(ValueError):
    """Raised for unreadable, unsupported or suspicious image files."""


# ----------------------------------------------------------------------------
# Image preprocessing — the ONE function used by training, evaluation and the app
# ----------------------------------------------------------------------------
def open_image(source, max_bytes: int | None = None) -> Image.Image:
    """Open and validate an image from a path, bytes, or file-like object.

    Returns an RGB PIL image with EXIF orientation applied.
    Raises InvalidImageError with a human-readable message otherwise.
    """
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        data = source.read()
    if not data:
        raise InvalidImageError("The file is empty.")
    if max_bytes is not None and len(data) > max_bytes:
        raise InvalidImageError(f"The file is larger than {max_bytes / 1e6:.0f} MB.")
    Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()                     # detects truncated / corrupt files
        img = Image.open(io.BytesIO(data))      # verify() invalidates the object -> reopen
        img.load()
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("The image has too many pixels to process safely.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InvalidImageError("The file is not a readable image (it may be corrupt).") from exc
    if fmt not in config.ALLOWED_FORMATS:
        raise InvalidImageError(f"Unsupported image format '{fmt}'. Please use JPG, JPEG or PNG.")
    if min(img.size) < config.MIN_SIDE:
        raise InvalidImageError(f"The image is too small ({img.size[0]}x{img.size[1]} px).")
    img = ImageOps.exif_transpose(img)          # respect phone camera rotation
    if img.mode != "RGB":
        img = img.convert("RGB")                # drops alpha, expands greyscale/palette
    return img


def resize_for_model(img: Image.Image, size: int = config.IMG_SIZE) -> np.ndarray:
    """RGB PIL image -> uint8 array of shape (size, size, 3), values 0..255.

    Normalisation to [0, 1] is NOT done here: it is the first layer of the CNN
    (`Rescaling(1/255)`), so it can never differ between training and the app.
    """
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def load_for_model(source) -> np.ndarray:
    return resize_for_model(open_image(source))


# ----------------------------------------------------------------------------
# Manifest + grouping (prevents related images leaking across splits)
# ----------------------------------------------------------------------------
def load_manifest() -> pd.DataFrame:
    if not config.MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{config.MANIFEST_PATH} not found. Download the images first, from the CNN folder:\n"
            "    python -m src.download_data"
        )
    df = pd.read_csv(config.MANIFEST_PATH)
    df["abs_path"] = [str(config.DATA_DIR / p) for p in df["path"]]
    return df


def image_code(filename: str) -> str:
    """'<uuid>___RS_Late.B 4946.JPG' -> 'RS_Late.B 4946'"""
    stem = filename.split("___", 1)[1] if "___" in filename else filename
    return stem.rsplit(".", 1)[0] if "." in stem else stem


_LEAF_IN_NAME = re.compile(r"^(?P<prefix>.+?)\s+Leaf\s+(?P<leaf>\d+)", re.IGNORECASE)


def leaf_key(folder: str, filename: str, leaf_map: dict) -> str | None:
    """Which physical leaf does this photo show (if we can tell)?

    1. Official PlantVillage leaf map (covers the 'RS_' lab photos).
    2. Greenhouse photos encode the leaf in the name, e.g. 'GHLB_PS Leaf 17 Day 9'
       or 'GH_HL Leaf 259.1' -> leaf 17 / leaf 259 of that series (several days /
       shots of the same leaf). This is a documented heuristic.
    """
    code = image_code(filename)
    for entry in leaf_map.get(code.lower(), []):
        cls, _, leaf = entry.partition(":::")
        if cls == folder:
            return f"{folder}|map|{leaf}"
    match = _LEAF_IN_NAME.match(code)
    if match:
        return f"{folder}|name|{match['prefix'].strip().lower()}|{match['leaf']}"
    return None


def dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Difference hash: shrink to 9x8 greyscale and record whether each pixel is
    brighter than its right neighbour -> 64 bits. Near-identical pictures have
    hashes that differ in only a few bits."""
    small = np.asarray(img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def near_duplicate_pairs(hashes: np.ndarray, max_distance: int = config.DHASH_MAX_DISTANCE) -> list[tuple[int, int]]:
    """All index pairs (i < j) whose 64-bit hashes differ in <= max_distance bits."""
    h = hashes.astype(np.uint64)
    pairs = []
    for start in range(0, len(h), 256):
        block = h[start:start + 256, None] ^ h[None, :]
        dist = np.unpackbits(block.view(np.uint8), axis=-1).reshape(block.shape[0], len(h), -1).sum(-1)
        ii, jj = np.nonzero(dist <= max_distance)
        pairs += [(start + i, j) for i, j in zip(ii, jj) if start + i < j]
    return pairs


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def assign_groups(manifest: pd.DataFrame, hashes: np.ndarray, leaf_map: dict) -> pd.DataFrame:
    """Connected components of 'same leaf' OR 'near-duplicate picture'."""
    df = manifest.copy()
    df["leaf_key"] = [leaf_key(f, n, leaf_map) for f, n in zip(df["folder"], df["filename"])]
    df["dhash"] = [f"{int(h):016x}" for h in hashes]
    uf = _UnionFind(len(df))
    first_by_key: dict[str, int] = {}
    for i, key in enumerate(df["leaf_key"]):
        if key is not None:
            uf.union(i, first_by_key.setdefault(key, i))
    pairs = near_duplicate_pairs(hashes)
    for i, j in pairs:
        uf.union(i, j)
    roots = [uf.find(i) for i in range(len(df))]
    df["group"] = pd.factorize(pd.Series(roots))[0]
    df.attrs["near_duplicate_pairs"] = len(pairs)
    return df


def split_by_group(df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Assign whole groups to test / val / train, separately per class
    (so each split keeps roughly the original class balance)."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["split"] = "train"
    for label in sorted(df["label"].unique()):
        cls = df[df["label"] == label]
        groups = cls["group"].unique()
        rng.shuffle(groups)
        sizes = cls.groupby("group").size()
        n = len(cls)
        targets = [("test", config.TEST_FRACTION * n), ("val", config.VAL_FRACTION * n)]
        it = iter(groups)
        for split, target in targets:
            filled = 0
            while filled < target:
                g = next(it)
                df.loc[df["group"] == g, "split"] = split
                filled += sizes[g]
    # Safety net: a group must never appear in two splits.
    assert (df.groupby("group")["split"].nunique() == 1).all()
    return df


def build_splits(force: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Compute (or load cached) groups + splits and save them to data/splits.csv."""
    if config.SPLIT_PATH.exists() and not force:
        return pd.read_csv(config.SPLIT_PATH).assign(abs_path=lambda d: [str(config.DATA_DIR / p) for p in d["path"]])
    manifest = load_manifest()
    leaf_map = json.loads(config.LEAF_MAP_PATH.read_text())
    hashes = np.array([dhash(open_image(p)) for p in manifest["abs_path"]], dtype=np.uint64)
    grouped = assign_groups(manifest, hashes, leaf_map)
    split = split_by_group(grouped)
    split.drop(columns=["abs_path"]).to_csv(config.SPLIT_PATH, index=False)
    if verbose:
        print(f"{len(split)} images, {split['group'].nunique()} groups, "
              f"{grouped.attrs['near_duplicate_pairs']} near-duplicate pairs")
        print(split.groupby(["split", "folder"]).size().unstack())
    return split


# ----------------------------------------------------------------------------
# Arrays and tf.data pipelines
# ----------------------------------------------------------------------------
def load_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """All images of a split as uint8 (N, H, W, 3) plus integer labels (N,)."""
    X = np.stack([load_for_model(p) for p in df["abs_path"]])
    y = df["label"].to_numpy().astype("int32")
    return X, y


def make_augmenter():
    """Random, label-preserving changes applied ONLY to training batches."""
    import keras
    from keras import layers

    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.08),          # up to ±0.08 * 360° ≈ ±29°
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )


def make_dataset(X: np.ndarray, y: np.ndarray, training: bool, batch_size: int = config.BATCH_SIZE,
                 seed: int = config.SEED):
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(lambda xb, yb: (tf.cast(xb, tf.float32), yb), num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        augmenter = make_augmenter()
        ds = ds.map(lambda xb, yb: (augmenter(xb, training=True), yb), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)
