import cv2
import numpy as np
import json
from pathlib import Path

p = Path('BoxDimensioning/data/benchmark_20/manifest.json')
with open(p) as f:
    manifest = json.load(f)

for item in manifest:
    path = Path('BoxDimensioning/data/benchmark_20') / item['relative_path']
    if item['type'] == 'video':
        cap = cv2.VideoCapture(str(path))
        ret, frame = cap.read()
        cap.release()
    else:
        frame = cv2.imread(str(path))

    h, w = frame.shape[:2]
    # Reticle ROI: central 72% of width and height
    rw, rh = int(w * 0.72), int(h * 0.72)
    x1, y1 = (w - rw) // 2, (h - rh) // 2
    roi = frame[y1:y1+rh, x1:x1+rw]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 30, 120)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = (rw * rh) * 0.01  # at least 1% of ROI
    valid_cnts = [c for c in cnts if cv2.contourArea(c) > min_area]

    gt = item['ground_truth']
    gt_dims = sorted([gt['length_cm'], gt['width_cm'], gt['height_cm']], reverse=True)

    if valid_cnts:
        all_pts = np.vstack(valid_cnts)
        rect = cv2.minAreaRect(all_pts)
        (rcx, rcy), (bw, bh), angle = rect
        dim1, dim2 = max(bw, bh), min(bw, bh)
        aspect = dim1 / max(1.0, dim2)
        gt_aspect = gt_dims[0] / gt_dims[1]
        print(f"[{item['sample_id']:02d}] {item['file_name']:28s} | ROI Box: {dim1:6.1f}x{dim2:6.1f} (asp: {aspect:.2f}) | GT: {gt_dims[0]}x{gt_dims[1]}x{gt_dims[2]} (asp: {gt_aspect:.2f})")
    else:
        print(f"[{item['sample_id']:02d}] {item['file_name']:28s} | NO VALID CONTOURS")
