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
        ret, img = cap.read()
        cap.release()
    else:
        img = cv2.imread(str(path))
    
    h, w = img.shape[:2]
    # Center crop / ROI: packages are placed in the central area of the frame
    # Let's inspect edges and contours inside the center 80% of the image
    margin_y = int(h * 0.10)
    margin_x = int(w * 0.10)
    roi = img[margin_y:h-margin_y, margin_x:w-margin_x]
    
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # Otsu or adaptive threshold or Canny
    edges = cv2.Canny(blurred, 40, 120)
    
    # Find contours
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter contours
    valid_cnts = [c for c in cnts if cv2.contourArea(c) > 500]
    total_area = sum(cv2.contourArea(c) for c in valid_cnts) if valid_cnts else 0
    
    # Also find bounding box of all significant edges in the center region
    pts = np.vstack(valid_cnts) if valid_cnts else None
    if pts is not None:
        rect = cv2.minAreaRect(pts)
        (cx, cy), (rw, rh), angle = rect
        bw, bh = max(rw, rh), min(rw, rh)
    else:
        bw, bh = 0, 0
        
    print(f"[{item['sample_id']:02d}] {item['file_name']:28s} ({w}x{h}) | valid_cnts: {len(valid_cnts):2d} | bbox: {bw:6.1f}x{bh:6.1f} | GT: {item['ground_truth']['length_cm']}x{item['ground_truth']['width_cm']}x{item['ground_truth']['height_cm']}")
