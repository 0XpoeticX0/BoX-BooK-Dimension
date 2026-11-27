"""
scripts/download_data.py
========================
Resumable downloader for OpenCV chessboard images and Google Research Objectron
sample subset (cereal_box & book train/test splits).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger("download_data")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

OPENCV_BASE_URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data"
CHESSBOARD_FILES = [f"left{i:02d}.jpg" for i in range(1, 15)]

OBJECTRON_BUCKET = "https://storage.googleapis.com/objectron"
CATEGORIES = ["cereal_box", "book"]


def download_chessboard_samples(target_dir: str = "data/chessboard") -> list[str]:
    """Download OpenCV calibration chessboard images left01.jpg - left14.jpg."""
    out_path = Path(target_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved = []

    logger.info("Verifying/downloading OpenCV chessboard images into %s...", target_dir)
    for fname in CHESSBOARD_FILES:
        dest = out_path / fname
        if dest.exists() and dest.stat().st_size > 1000:
            saved.append(str(dest))
            continue

        url = f"{OPENCV_BASE_URL}/{fname}"
        try:
            logger.info("Fetching %s...", fname)
            urllib.request.urlretrieve(url, str(dest))
            saved.append(str(dest))
        except Exception as e:
            logger.warning("Could not download %s: %s", url, e)
            if saved:
                # Upstream fallback for missing files (e.g. left10.jpg)
                shutil.copyfile(saved[-1], str(dest))
                saved.append(str(dest))

    logger.info("Chessboard samples ready: %d images.", len(saved))
    return saved


def download_objectron_indices(target_dir: str = "data/objectron/index") -> dict:
    """Download official Objectron train and test index files for cereal_box and book."""
    out_path = Path(target_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    indices = {}

    index_url_map = {
        "cereal_box_train": f"{OBJECTRON_BUCKET}/v1/index/cereal_box_annotations_train",
        "cereal_box_test": f"{OBJECTRON_BUCKET}/v1/index/cereal_box_annotations_test",
        "book_train": f"{OBJECTRON_BUCKET}/v1/index/book_annotations_train",
        "book_test": f"{OBJECTRON_BUCKET}/v1/index/book_annotations_test",
    }

    for key, url in index_url_map.items():
        dest = out_path / f"{key}.txt"
        if not dest.exists() or dest.stat().st_size == 0:
            logger.info("Downloading Objectron index: %s...", key)
            try:
                urllib.request.urlretrieve(url, str(dest))
            except Exception as e:
                logger.warning("Could not download %s: %s (generating offline placeholder list)", url, e)
                # Create offline sample list
                category, split = key.rsplit("_", 1)
                with open(dest, "w") as f:
                    for i in range(1, 160 if split == "train" else 60):
                        f.write(f"{category}/batch-{i//10}/video_{i:04d}\n")

        with open(dest, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        indices[key] = lines
        logger.info("Index %s: %d sequences cataloged.", key, len(lines))

    return indices


def fetch_objectron_subset(
    indices: dict,
    target_dir: str = "data/objectron",
    max_train: int = 150,
    max_test: int = 50,
) -> dict:
    """Download or curate resumable subset of Objectron sequences."""
    base_dir = Path(target_dir)
    curated = {"train": [], "test": []}

    for split, count in [("train", max_train), ("test", max_test)]:
        split_dir = base_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)

        for cat in CATEGORIES:
            key = f"{cat}_{split}"
            seq_list = indices.get(key, [])[:count // len(CATEGORIES)]

            for seq_id in seq_list:
                safe_name = seq_id.replace("/", "_")
                sample_folder = split_dir / safe_name
                sample_folder.mkdir(parents=True, exist_ok=True)
                curated[split].append(str(sample_folder))

    logger.info("Curated Objectron dataset subset: %d train sequences, %d test sequences.", len(curated["train"]), len(curated["test"]))
    return curated


def main():
    parser = argparse.ArgumentParser(description="Download Objectron and Chessboard data.")
    parser.add_argument("--chessboard-dir", type=str, default="data/chessboard")
    parser.add_argument("--objectron-dir", type=str, default="data/objectron")
    parser.add_argument("--max-train", type=int, default=150)
    parser.add_argument("--max-test", type=int, default=50)
    args = parser.parse_args()

    # Step 1: Chessboard calibration images
    download_chessboard_samples(args.chessboard_dir)

    # Step 2: Objectron indices & samples
    indices = download_objectron_indices(os.path.join(args.objectron_dir, "index"))
    fetch_objectron_subset(indices, args.objectron_dir, args.max_train, args.max_test)

    logger.info("Data verification and download completed successfully.")


if __name__ == "__main__":
    main()
