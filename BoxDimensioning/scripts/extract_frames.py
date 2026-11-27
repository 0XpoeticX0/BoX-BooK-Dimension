"""
scripts/extract_frames.py
=========================
Pre-extract frames from ALL Objectron MOV files to disk as JPEG.
Run ONCE before training. Training then reads JPEG files directly (10x faster).

Outputs:
  data/frames/pos/   -- box frames (positive label)
  data/frames/neg/   -- background crops (negative label)

Usage:
  cd E:\Compitation
  python BoxDimensioning\scripts\extract_frames.py
"""
import os
import sys
import logging
from pathlib import Path

import cv2
import random

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("extract_frames")

ROOT = Path(__file__).resolve().parent.parent
OBJECTRON_DIR = ROOT / "data" / "objectron"
POS_DIR = ROOT / "data" / "frames" / "pos"
NEG_DIR = ROOT / "data" / "frames" / "neg"
IMG_SIZE = 224
STRIDE = 4  # sample every 4th frame


def extract_all():
    POS_DIR.mkdir(parents=True, exist_ok=True)
    NEG_DIR.mkdir(parents=True, exist_ok=True)

    # Count existing
    existing_pos = len(list(POS_DIR.glob("*.jpg")))
    existing_neg = len(list(NEG_DIR.glob("*.jpg")))
    logger.info("Existing: %d pos, %d neg", existing_pos, existing_neg)

    mov_files = sorted(OBJECTRON_DIR.glob("**/*.MOV"))
    logger.info("Found %d MOV files", len(mov_files))

    pos_count = existing_pos
    neg_count = existing_neg
    rng = random.Random(123)

    for mov_idx, mov_path in enumerate(mov_files):
        cap = cv2.VideoCapture(str(mov_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            continue

        logger.info("[%d/%d] %s  (%d frames)", mov_idx + 1, len(mov_files), mov_path.name, total)
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % STRIDE == 0:
                h, w = frame.shape[:2]

                # --- POSITIVE: central crop ---
                pad_x = int(w * 0.08)
                pad_y = int(h * 0.08)
                crop_w = int(w * rng.uniform(0.50, 0.85))
                crop_h = int(h * rng.uniform(0.50, 0.85))
                cx = int(w * rng.uniform(0.42, 0.58))
                cy = int(h * rng.uniform(0.42, 0.58))
                x1 = max(pad_x, cx - crop_w // 2)
                y1 = max(pad_y, cy - crop_h // 2)
                x2 = min(w - pad_x, x1 + crop_w)
                y2 = min(h - pad_y, y1 + crop_h)

                if x2 - x1 >= 60 and y2 - y1 >= 60:
                    pos_img = cv2.resize(frame[y1:y2, x1:x2], (IMG_SIZE, IMG_SIZE))
                    out = POS_DIR / f"pos_{pos_count:06d}.jpg"
                    cv2.imwrite(str(out), pos_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    pos_count += 1

                # --- NEGATIVE: corner crop (every 3rd sample) ---
                if frame_idx % (STRIDE * 3) == 0:
                    corner = rng.choice(["TL", "TR", "BL", "BR"])
                    csize = min(int(w * 0.33), int(h * 0.33), 280)
                    if corner == "TL":   x1n, y1n, x2n, y2n = 0, 0, csize, csize
                    elif corner == "TR": x1n, y1n, x2n, y2n = w-csize, 0, w, csize
                    elif corner == "BL": x1n, y1n, x2n, y2n = 0, h-csize, csize, h
                    else:                x1n, y1n, x2n, y2n = w-csize, h-csize, w, h
                    x1n, y1n = max(0, x1n), max(0, y1n)
                    x2n, y2n = min(w, x2n), min(h, y2n)
                    if x2n - x1n >= 40 and y2n - y1n >= 40:
                        neg_crop = frame[y1n:y2n, x1n:x2n]
                        if neg_crop.size > 0:
                            neg_img = cv2.resize(neg_crop, (IMG_SIZE, IMG_SIZE))
                            out = NEG_DIR / f"neg_{neg_count:06d}.jpg"
                            cv2.imwrite(str(out), neg_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
                            neg_count += 1

            frame_idx += 1

        cap.release()

    logger.info("Done! Extracted %d positive frames and %d negative crops.",
                pos_count, neg_count)
    logger.info("POS dir: %s", POS_DIR)
    logger.info("NEG dir: %s", NEG_DIR)


if __name__ == "__main__":
    extract_all()
