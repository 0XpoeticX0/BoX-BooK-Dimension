"""
scripts/run_calibration.py
==========================
Run chessboard camera calibration from sample images or specified directory.
Saves K, dist, and RMS to outputs/calibration.json and undistortion comparison image.

Usage:
  python scripts/run_calibration.py --output outputs/calibration.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure project root is importable
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT))

from src.calibration import calibrate_from_chessboard, download_chessboard_images, undistort_image


def main():
    parser = argparse.ArgumentParser(description="Run camera calibration.")
    parser.add_argument(
        "--images-dir",
        type=str,
        default="data/chessboard",
        help="Directory with chessboard images",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/calibration.json",
        help="Path to save calibration JSON",
    )
    parser.add_argument(
        "--undistort-output",
        type=str,
        default="outputs/calibration_undistort.png",
        help="Path to save side-by-side undistortion comparison image",
    )
    parser.add_argument(
        "--pattern-cols",
        type=int,
        default=9,
        help="Internal corners columns",
    )
    parser.add_argument(
        "--pattern-rows",
        type=int,
        default=6,
        help="Internal corners rows",
    )
    parser.add_argument(
        "--square-size-mm",
        type=float,
        default=25.0,
        help="Square side length in mm",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Force download OpenCV sample images even if found",
    )
    args = parser.parse_args()

    img_dir = Path(args.images_dir)
    images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))

    if not images or len(images) < 5 or args.download:
        print(f"Downloading chessboard images to {img_dir}...")
        image_paths = download_chessboard_images(str(img_dir))
    else:
        image_paths = sorted([str(p) for p in images])

    if not image_paths:
        print(f"Error: No images found in {img_dir}")
        sys.exit(1)

    print(f"Running calibration on {len(image_paths)} images...")
    res = calibrate_from_chessboard(
        image_paths,
        pattern_size=(args.pattern_cols, args.pattern_rows),
        square_size_mm=args.square_size_mm,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "K": res["K"].tolist() if hasattr(res["K"], "tolist") else res["K"],
        "dist": res["dist"].tolist() if hasattr(res["dist"], "tolist") else res["dist"],
        "rms": float(res["rms"]),
        "per_image_errors": [float(e) for e in res.get("per_image_errors", [])],
    }

    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Calibration successful! RMS = {data['rms']:.4f} px (target <= 0.6 px)")
    print(f"Saved calibration parameters to {out_path}")

    # Generate before/after undistortion side-by-side comparison image
    first_img_path = image_paths[0]
    first_img = cv2.imread(first_img_path)
    if first_img is not None:
        undist_img = undistort_image(first_img, res["K"], res["dist"])

        # Label images
        orig_labeled = first_img.copy()
        undist_labeled = undist_img.copy()

        cv2.putText(
            orig_labeled,
            "Original (Distorted)",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            undist_labeled,
            f"Undistorted (RMS={data['rms']:.3f}px)",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        comparison = np.hstack([orig_labeled, undist_labeled])
        undist_path = Path(args.undistort_output)
        undist_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(undist_path), comparison)
        print(f"Saved undistortion comparison to {undist_path}")


if __name__ == "__main__":
    main()
