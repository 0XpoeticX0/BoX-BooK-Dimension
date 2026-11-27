import cv2
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path("BoxDimensioning").resolve()))

from src import method_a, utils

cap = cv2.VideoCapture("BoxDimensioning/data/benchmark_20/videos/cereal_box_sweep_01.mp4")
frames = []
idx = 0
while cap.isOpened() and len(frames) < 30:
    ret, frame = cap.read()
    if not ret: break
    if idx % 3 == 0:
        frames.append(frame)
    idx += 1
cap.release()

print(f"Loaded {len(frames)} frames")
f1 = frames[0]
f2 = frames[len(frames)//2]

h, w = f1.shape[:2]
# Downscale frames to standard 640x480 for fast feature matching
s_f1 = cv2.resize(f1, (640, 480))
s_f2 = cv2.resize(f2, (640, 480))

pts1, pts2 = method_a.match_features({"image": s_f1}, {"image": s_f2}, detector="SIFT")
print(f"Matched {len(pts1)} points")

# Calibrated K for 640x480
K = np.array([
    [536.0, 0.0, 320.0],
    [0.0, 536.0, 240.0],
    [0.0, 0.0, 1.0]
])

# Assume sweep baseline of 12cm (0.12m)
baseline_m = 0.12
R1 = np.eye(3)
t1 = np.zeros(3)
R2 = np.eye(3)
t2 = np.array([baseline_m, 0.0, 0.0])

E, mask = method_a.estimate_essential_matrix(pts1, pts2, K)
inliers1 = pts1[mask.ravel() == 1] if mask is not None else pts1
inliers2 = pts2[mask.ravel() == 1] if mask is not None else pts2
print(f"Inliers: {len(inliers1)}")

pts3d = method_a.triangulate_box_points(inliers1, inliers2, K, R1, t1, R2, t2)
print(f"Triangulated points: {len(pts3d)}")

if len(pts3d) >= 8:
    lwh_m, R_fit, t_fit, res = utils.fit_cuboid_to_points(pts3d)
    L_cm = round(float(lwh_m[0]) * 100, 1)
    W_cm = round(float(lwh_m[1]) * 100, 1)
    H_cm = round(float(lwh_m[2]) * 100, 1)
    dims = sorted([L_cm, W_cm, H_cm], reverse=True)
    print(f"Reconstructed Cuboid: {dims[0]} x {dims[1]} x {dims[2]} cm")
    print("Ground Truth: 24.0 x 18.0 x 7.5 cm")
