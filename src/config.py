"""Central configuration for the Plant Leaf Disease Detection (CNN) project.

All paths derive from this file's location, so code works from any working directory.
"""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = RAW_DIR / "plantvillage"
LEAF_MAP_PATH = RAW_DIR / "leaf-map.json"
MANIFEST_PATH = DATA_DIR / "manifest.csv"        # one row per downloaded image
SPLIT_PATH = DATA_DIR / "splits.csv"             # image -> group -> train/val/test
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MODEL_FILENAME = "leaf_cnn.keras"
CLASS_MAP_FILENAME = "class_mapping.json"
METADATA_FILENAME = "metadata.json"

# ----------------------------------------------------------------------------
# Dataset: PlantVillage (Hughes & Salathé, 2015; Mohanty et al., 2016)
# Licence: CC BY-SA 3.0. Pinned to a specific commit for reproducibility.
# ----------------------------------------------------------------------------
GITHUB_REPO = "spMohanty/PlantVillage-Dataset"
GITHUB_COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
GITHUB_IMAGE_DIR = "raw/color"
GITHUB_LEAF_MAP = "leaf_grouping/leaf-map.json"

# (folder name in PlantVillage, name shown to people, is it a disease?)
CLASSES = [
    {"folder": "Tomato___healthy", "display": "Healthy", "diseased": False},
    {"folder": "Tomato___Late_blight", "display": "Late blight", "diseased": True},
]
CLASS_FOLDERS = [c["folder"] for c in CLASSES]
CLASS_NAMES = [c["display"] for c in CLASSES]
EXPECTED_COUNTS = {"Tomato___healthy": 1591, "Tomato___Late_blight": 1909}

# ----------------------------------------------------------------------------
# Image preprocessing (shared by training AND the app)
# ----------------------------------------------------------------------------
IMG_SIZE = 128            # images are resized to IMG_SIZE x IMG_SIZE x 3
ALLOWED_FORMATS = {"JPEG", "PNG", "MPO"}   # MPO = multi-picture JPEG some phones produce
MAX_UPLOAD_MB = 10
MAX_PIXELS = 40_000_000   # refuse absurdly large images (decompression-bomb guard)
MIN_SIDE = 32

# Near-duplicate detection (difference hash, 64 bits)
DHASH_MAX_DISTANCE = 4    # <= 4 differing bits out of 64 = "the same picture"

# ----------------------------------------------------------------------------
# Experiment settings (CPU friendly)
# ----------------------------------------------------------------------------
SEED = 42
TEST_FRACTION = 0.15
VAL_FRACTION = 0.15
BATCH_SIZE = 32
MAX_EPOCHS = 12
EARLY_STOPPING_PATIENCE = 4
LEARNING_RATE = 1e-3
CONV_FILTERS = (32, 64, 128, 128)
DENSE_UNITS = 64
DROPOUT_RATE = 0.3

# A prediction below this top-class probability is shown as "uncertain".
UNCERTAIN_BELOW = 0.70
