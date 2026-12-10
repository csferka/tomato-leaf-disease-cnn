"""Create a folder of demo images you can upload in the Streamlit app.

Run from inside the CNN folder (after `python -m src.download_data`):
    python -m src.export_demo                 # 10 held-out test images per class
    python -m src.export_demo --per-class 20 --out-of-scope 4

Output: data/demo/
    in_scope/      copies of TEST-split images (never used for training or model selection);
                   the true label is in the file name, e.g. "late_blight_03.jpg"
    out_of_scope/  images of classes the model never learned (other tomato diseases, another
                   plant), downloaded from the same pinned PlantVillage commit. The model will
                   still answer "Healthy" or "Late blight" for these - that is the limitation.
    labels.csv     file -> true label -> original PlantVillage file name
"""
from __future__ import annotations

import argparse
import shutil

import pandas as pd

from . import config
from .data import build_splits
from .download_data import _download_one, list_class_files

DEMO_DIR = config.DATA_DIR / "demo"
OUT_OF_SCOPE = ["Tomato___Early_blight", "Tomato___Septoria_leaf_spot", "Potato___Late_blight"]


def export(per_class: int = 10, out_of_scope: int = 3, seed: int = 7) -> pd.DataFrame:
    splits = build_splits(verbose=False)
    test = splits[splits["split"] == "test"]
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    (DEMO_DIR / "in_scope").mkdir(parents=True)
    rows = []
    for label, cls in enumerate(config.CLASSES):
        picks = test[test["label"] == label]
        # one image per leaf group, so the demo images are all different leaves
        picks = picks.drop_duplicates("group").sample(min(per_class, picks["group"].nunique()), random_state=seed)
        slug = cls["display"].lower().replace(" ", "_")
        for i, (_, r) in enumerate(picks.iterrows(), start=1):
            dest = DEMO_DIR / "in_scope" / f"{slug}_{i:02d}.jpg"
            shutil.copyfile(config.DATA_DIR / r["path"], dest)
            rows.append({"file": dest.relative_to(DEMO_DIR).as_posix(), "true_label": cls["display"],
                         "in_scope": True, "source_file": r["filename"]})
    if out_of_scope:
        oos_dir = DEMO_DIR / "out_of_scope"
        oos_dir.mkdir()
        for folder in OUT_OF_SCOPE:
            entries = sorted(list_class_files(folder), key=lambda e: e["path"])[:out_of_scope]
            for i, entry in enumerate(entries, start=1):
                path = _download_one(folder, entry, oos_dir)          # checksum-verified download
                dest = oos_dir / f"{folder.lower().replace('___', '_')}_{i:02d}.jpg"
                path.rename(dest)
                rows.append({"file": dest.relative_to(DEMO_DIR).as_posix(), "true_label": folder,
                             "in_scope": False, "source_file": entry["path"]})
    labels = pd.DataFrame(rows)
    labels.to_csv(DEMO_DIR / "labels.csv", index=False)
    print(f"Wrote {len(labels)} images to {DEMO_DIR}")
    return labels


def main() -> None:
    ap = argparse.ArgumentParser(description="Export demo images for the Streamlit app.")
    ap.add_argument("--per-class", type=int, default=10, help="held-out test images per trained class")
    ap.add_argument("--out-of-scope", type=int, default=3, help="images per untrained class (0 = none)")
    a = ap.parse_args()
    export(a.per_class, a.out_of_scope)


if __name__ == "__main__":
    main()
