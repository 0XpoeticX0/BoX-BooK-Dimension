import cv2
import numpy as np

cap = cv2.VideoCapture("BoxDimensioning/data/benchmark_20/videos/cereal_box_sweep_01.mp4")
frames = []
idx = 0
while cap.isOpened() and len(frames) < 30:
    ret, frame = cap.read()
    if not ret: break
    if idx % 4 == 0:
        frames.append(frame)
    idx += 1
cap.release()

print(f"Read {len(frames)} frames")
f1 = frames[0]
f2 = frames[len(frames)//2]

sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(f1, None)
kp2, des2 = sift.detectAndCompute(f2, None)

bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
matches = bf.match(des1, des2)
print(f"Keypoints: {len(kp1)}, {len(kp2)}, Matches: {len(matches)}")

pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])
displacements = np.linalg.norm(pts1 - pts2, axis=1)
print(f"Displacement: median={np.median(displacements):.1f}px, mean={np.mean(displacements):.1f}px")
