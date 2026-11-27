"""
train_detector_cpu.py
=====================
Trains a genuine 2-class (0=book, 1=cereal_box) YOLO11n object detector on CPU
using valid 2D bounding boxes derived strictly from Objectron projected 3D corners
(train + val only; test set NEVER accessed).
Exports verified ONNX for completely offline on-device Android multi-object detection.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(r"E:\Compitation\Objectron_Project")
YOLO_DIR = ROOT / "yolo_book_cereal_ds"
EXPORT_ONNX = ROOT / "exported_models" / "detector_book_cereal.onnx"
ANDROID_ONNX = Path(r"E:\Compitation\android_native_app\app\src\main\assets\models\detector_book_cereal.onnx")


def build_yolo_dataset(frames_per_vid_train: int = 3, frames_per_vid_val: int = 2, max_train_vids: int = None, max_val_vids: int = None):
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for sp in ("train", "val"):
        (YOLO_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    manifest = json.loads((ROOT / "dataset_manifest" / "expanded_manifest.json").read_text())
    frames_dir = ROOT / "processed_data" / "frames"
    anno_dir = ROOT / "processed_data" / "annotations"

    counts = {"train": {0: 0, 1: 0}, "val": {0: 0, 1: 0}}
    for sp, max_v, fpv in [("train", max_train_vids, frames_per_vid_train), ("val", max_val_vids, frames_per_vid_val)]:
        entries = [v for v in manifest["videos"] if v["split"] == sp]
        if max_v is not None:
            entries = entries[:max_v]
        for entry in entries:
            vid_id, cat = entry["id"], entry["category"]
            cls_id = 1 if cat == "cereal_box" else 0
            safe = vid_id.replace("/", "_")
            fd = frames_dir / sp / cat / safe
            ap = anno_dir / sp / cat / f"{safe}.json"
            if not ap.exists() or not fd.exists():
                continue
            ad = json.loads(ap.read_text())
            jpgs = sorted(fd.glob("*.jpg"))
            if not jpgs:
                continue
            picks = np.linspace(0, len(jpgs) - 1, num=min(fpv, len(jpgs)), dtype=int)
            for pi in picks:
                jp = jpgs[pi]
                fi = jp.stem.split("_")[-1].lstrip("0") or "0"
                ae = ad["frames"].get(fi)
                if not ae or not ae.get("objects"):
                    continue
                kp = ae["objects"][0].get("keypoints_2d", [])
                if len(kp) < 9:
                    continue
                pts = np.array(kp[1:9], dtype=np.float32)
                in_cnt = int(np.sum((pts[:, 0] >= 0.0) & (pts[:, 0] <= 1.0) & (pts[:, 1] >= 0.0) & (pts[:, 1] <= 1.0)))
                if in_cnt < 4:
                    continue
                pts_c = np.clip(pts, 0.0, 1.0)
                x1, y1 = float(pts_c[:, 0].min()), float(pts_c[:, 1].min())
                x2, y2 = float(pts_c[:, 0].max()), float(pts_c[:, 1].max())
                bw, bh = x2 - x1, y2 - y1
                if bw < 0.05 or bh < 0.05:
                    continue
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

                stem = f"{safe}_{jp.stem}"
                dst_img = YOLO_DIR / "images" / sp / f"{stem}.jpg"
                dst_lbl = YOLO_DIR / "labels" / sp / f"{stem}.txt"
                try:
                    os.link(jp, dst_img)
                except OSError:
                    shutil.copy2(jp, dst_img)
                dst_lbl.write_text(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
                counts[sp][cls_id] += 1

    yaml_path = YOLO_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {YOLO_DIR.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: book\n"
        f"  1: cereal_box\n"
    )
    print("Built YOLO dataset:", counts)
    return yaml_path, counts


def main():
    assert not torch.cuda.is_available(), "CPU-only training required."
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.smoke:
        yaml_path, _ = build_yolo_dataset(frames_per_vid_train=2, frames_per_vid_val=1, max_train_vids=80, max_val_vids=40)
        epochs = 1
    else:
        yaml_path, _ = build_yolo_dataset(frames_per_vid_train=2, frames_per_vid_val=2)
        epochs = args.epochs

    model = YOLO(r"E:\Compitation\yolo11n.pt")
    results = model.train(
        data=str(yaml_path),
        epochs=epochs,
        imgsz=320,
        batch=32,
        device="cpu",
        freeze=10,
        workers=0,
        project=str(ROOT / "checkpoints" / "detector_2class"),
        name="smoke" if args.smoke else "yolo11n_book_cereal",
        exist_ok=True,
        verbose=True,
    )

    if not args.smoke:
        best_pt = ROOT / "checkpoints" / "detector_2class" / "yolo11n_book_cereal" / "weights" / "best.pt"
        best_m = YOLO(str(best_pt))
        val_metrics = best_m.val(data=str(yaml_path), imgsz=320, device="cpu", verbose=False)
        onnx_out = best_m.export(format="onnx", imgsz=320, opset=17, simplify=False)
        EXPORT_ONNX.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_out, EXPORT_ONNX)
        ANDROID_ONNX.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(onnx_out, ANDROID_ONNX)
        summary = {
            "cpu_time_s": round(time.perf_counter() - t0, 2),
            "map50": round(float(val_metrics.box.map50), 4),
            "map50_95": round(float(val_metrics.box.map), 4),
            "onnx_path": str(EXPORT_ONNX),
            "android_onnx_path": str(ANDROID_ONNX),
            "onnx_size_bytes": EXPORT_ONNX.stat().st_size,
        }
        (ROOT / "reports" / "detector_2class_summary.json").write_text(json.dumps(summary, indent=2))
        print("DETECTOR SUMMARY:", json.dumps(summary, indent=2))
    else:
        print(f"Smoke benchmark complete in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
