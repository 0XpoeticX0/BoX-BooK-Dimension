import cv2
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path("BoxDimensioning").resolve()))
from src import utils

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

f1 = cv2.resize(frames[0], (640, 480))
f2 = cv2.resize(frames[len(frames)//2], (640, 480))

sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(f1, None)
kp2, des2 = sift.detectAndCompute(f2, None)
bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
matches = bf.match(des1, des2)

pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

K = np.array([
    [536.0, 0.0, 320.0],
    [0.0, 536.0, 240.0],
    [0.0, 0.0, 1.0]
])

E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
inliers1 = pts1[mask.ravel() == 1]
inliers2 = pts2[mask.ravel() == 1]

# Recover relative pose
retval, R, t, mask_pose = cv2.recoverPose(E, inliers1, inliers2, K)

# Project matrices
P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
# Scale translation by estimated baseline 12cm = 0.12m
t_scaled = t * 0.12
P2 = K @ np.hstack([R, t_scaled])

# Triangulate
pts4d = cv2.triangulatePoints(P1, P2, inliers1.T, inliers2.T)
pts3d = (pts4d[:3] / pts4d[3]).T

# Filter positive Z in front of camera
valid = (pts3d[:, 2] > 0.1) & (pts3d[:, 2] < 2.0)
pts3d_valid = pts3d[valid]

print(f"Valid triangulated 3D points in front of camera: {len(pts3d_valid)}")
if len(pts3d_valid) >= 10:
    # Filter statistical outliers
    mean = np.mean(pts3d_valid, axis=0)
    std = np.std(pts3d_valid, axis=0)
    inliers = pts3d_valid[np.all(np.abs(pts3d_valid - mean) < 2.0 * std, axis=1)]
    
    lwh_m, R_fit, t_fit, res = utils.fit_cuboid_to_points(inliers)
    L_cm = round(float(lwh_m[0]) * 100, 1)
    W_cm = round(float(lwh_m[1]) * 100, 1)
    H_cm = round(float(lwh_m[2]) * 100, 1)
    dims = sorted([L_cm, W_cm, H_cm], reverse=True)
    print(f"Reconstructed Cuboid: {dims[0]} x {dims[1]} x {dims[2]} cm")
    print(f"Distance to object: {np.linalg.norm(t_fit)*100:.1f} cm")
    print("Ground Truth: 24.0 x 18.0 x 7.5 cm")
