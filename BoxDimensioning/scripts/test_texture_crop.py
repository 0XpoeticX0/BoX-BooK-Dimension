import cv2
import json
from pathlib import Path

p = Path("BoxDimensioning/data/benchmark_20/manifest.json")
with open(p) as f:
    manifest = json.load(f)

out_dir = Path("BoxDimensioning/outputs/crops")
out_dir.mkdir(parents=True, exist_ok=True)

for s_id in [1, 6, 8, 9, 11, 14, 17, 19]:
    item = manifest[s_id - 1]
    path = Path("BoxDimensioning/data/benchmark_20") / item["relative_path"]
    if item["type"] == "video":
        cap = cv2.VideoCapture(str(path))
        ret, frame = cap.read()
        cap.release()
    else:
        frame = cv2.imread(str(path))
    
    h, w = frame.shape[:2]
    # Crop central region (65% width, 65% height)
    rw, rh = int(w * 0.65), int(h * 0.65)
    x1, y1 = (w - rw) // 2, (h - rh) // 2
    crop = frame[y1:y1+rh, x1:x1+rw]
    
    out_file = out_dir / f"crop_{s_id:02d}.jpg"
    cv2.imwrite(str(out_file), crop)
    print(f"Sample {s_id:02d} ({item['category']}) -> Saved crop {crop.shape} to {out_file.name}")
