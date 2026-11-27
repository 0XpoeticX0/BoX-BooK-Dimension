import cv2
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
        shape = frame.shape if ret else 'None'
    else:
        img = cv2.imread(str(path))
        shape = img.shape if img is not None else 'None'
    print(f"[{item['sample_id']:02d}] {item['type']:5s} | {item['category']:32s} | GT: {item['ground_truth']} | shape: {shape}")
