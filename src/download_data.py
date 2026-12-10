"""Download the two tomato classes of PlantVillage (~3 500 images, ~61 MB).

Run from inside the CNN folder:
    python -m src.download_data

How it works (no git and no API key needed):
1. Ask the GitHub API for the file list of each class folder at a PINNED commit.
2. Download every image from raw.githubusercontent.com.
3. Verify each file against the git blob SHA-1 listed by GitHub, so a corrupted
   or tampered file is rejected.
4. Download the official leaf-grouping map (which photos show the same leaf).
5. Write data/manifest.csv.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from . import config

API = "https://api.github.com/repos/" + config.GITHUB_REPO
RAW = f"https://raw.githubusercontent.com/{config.GITHUB_REPO}/{config.GITHUB_COMMIT}/"
HEADERS = {"User-Agent": "plant-leaf-cnn-course-project", "Accept": "application/vnd.github+json"}


def _get(url: str, timeout: int = 60, retries: int = 3) -> bytes:
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout) as r:
                return r.read()
        except Exception as exc:  # network hiccup -> retry with back-off
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last}")


def git_blob_sha1(content: bytes) -> str:
    """Git identifies a file by sha1(b"blob <size>\\0" + content)."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def list_class_files(folder: str) -> list[dict]:
    listing = json.loads(_get(f"{API}/contents/{config.GITHUB_IMAGE_DIR}?ref={config.GITHUB_COMMIT}"))
    sha = next(e["sha"] for e in listing if e["name"] == folder)
    tree = json.loads(_get(f"{API}/git/trees/{sha}"))
    if tree.get("truncated"):
        raise RuntimeError("GitHub returned a truncated file list; try again later.")
    return [e for e in tree["tree"] if e["type"] == "blob"]


def _safe_name(name: str) -> str:
    # Refuse anything that could escape the target folder.
    if Path(name).name != name or name.startswith(".") or "/" in name or "\\" in name:
        raise ValueError(f"Unsafe file name from remote listing: {name!r}")
    return name


def _download_one(folder: str, entry: dict, dest_dir: Path) -> Path:
    name = _safe_name(entry["path"])
    dest = dest_dir / name
    if dest.exists() and git_blob_sha1(dest.read_bytes()) == entry["sha"]:
        return dest
    url = RAW + urllib.parse.quote(f"{config.GITHUB_IMAGE_DIR}/{folder}/{name}")
    content = _get(url)
    if git_blob_sha1(content) != entry["sha"]:
        raise RuntimeError(f"Checksum mismatch for {name}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(content)
    tmp.replace(dest)
    return dest


def download(workers: int = 16) -> pd.DataFrame:
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, cls in enumerate(config.CLASSES):
        folder = cls["folder"]
        entries = list_class_files(folder)
        expected = config.EXPECTED_COUNTS[folder]
        if len(entries) != expected:
            raise RuntimeError(f"{folder}: expected {expected} files, listing has {len(entries)}")
        dest_dir = config.IMAGES_DIR / folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"{folder}: downloading {len(entries)} images ...", flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_download_one, folder, e, dest_dir): e for e in entries}
            for fut in as_completed(futures):
                path = fut.result()
                rows.append({"path": str(path.relative_to(config.DATA_DIR).as_posix()), "folder": folder,
                             "label": label, "filename": path.name, "git_sha1": futures[fut]["sha"]})
                done += 1
                if done % 500 == 0:
                    print(f"  {done}/{len(entries)}", flush=True)
    leaf_map = _get(RAW + config.GITHUB_LEAF_MAP)
    json.loads(leaf_map)  # validate JSON
    config.LEAF_MAP_PATH.write_bytes(leaf_map)
    manifest = pd.DataFrame(rows).sort_values(["label", "filename"]).reset_index(drop=True)
    manifest.to_csv(config.MANIFEST_PATH, index=False)
    print(f"Wrote {config.MANIFEST_PATH} ({len(manifest)} images) and {config.LEAF_MAP_PATH}")
    return manifest


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    download()


if __name__ == "__main__":
    main()
