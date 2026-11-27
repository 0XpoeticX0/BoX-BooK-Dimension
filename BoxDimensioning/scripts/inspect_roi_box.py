import cv2
import numpy as np

cap = cv2.VideoCapture("BoxDimensioning/data/benchmark_20/videos/cereal_box_sweep_01.mp4")
ret, frame = cap.read()
cap.release()

h, w = frame.shape[:2]
print("Image size:", w, h)

# In real phone capture, the package is in the central region
# Let's crop to central 80% to avoid table boundary
cx, cy = w // 2, h // 2
rw, rh = int(w * 0.70), int(h * 0.70)
x1, y1 = cx - rw // 2, cy - rh // 2
x2, y2 = x1 + rw, y1 + rh

roi = frame[y1:y2, x1:x2]
gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 50, 150)

# Find contours in ROI
cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# Filter by area
large_cnts = [c for c in cnts if cv2.contourArea(c) > 1000]
print("Found large contours in ROI:", len(large_cnts))

if large_cnts:
    all_pts = np.vstack(large_cnts)
    rect = cv2.minAreaRect(all_pts)
    (rcx, rcy), (box_w, box_h), angle = rect
    print(f"ROI Bounding Box: {box_w:.1f} x {box_h:.1f} (aspect: {max(box_w, box_h)/max(1.0, min(box_w, box_h)):.2f})")
    print(f"Ground truth aspect: 24.0 / 18.0 = {24.0/18.0:.2f}, 24.0 / 7.5 = {24.0/7.5:.2f}")
