import cv2
import numpy as np

img = cv2.imread('latest_live_frame.jpg')
h, w = img.shape[:2]

from ultralytics import SAM
sam = SAM('BoxDimensioning/mobile_sam.pt')
res = sam.predict(img, points=[[200, 500]], labels=[1], verbose=False)
raw_mask = res[0].masks.data[0].cpu().numpy().astype(np.uint8)
mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

if np.sum(mask) < 2500:
    for box_size in [180, 260, 340]:
        bx1 = max(0, 200 - box_size // 2)
        by1 = max(0, 500 - box_size // 2)
        bx2 = min(w, 200 + box_size // 2)
        by2 = min(h, 500 + box_size // 2)
        res_b = sam.predict(img, bboxes=[[bx1, by1, bx2, by2]], verbose=False)
        if res_b and res_b[0].masks is not None:
            raw_b = res_b[0].masks.data[0].cpu().numpy().astype(np.uint8)
            mask_b = cv2.resize(raw_b, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            if np.sum(mask_b) >= 2500:
                mask = mask_b
                break

clean_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
num_labels, labels, _, _ = cv2.connectedComponentsWithStats(clean_mask)
target_label = labels[500, 200]
if target_label == 0:
    patch = labels[max(0, 500 - 15):min(h, 500 + 16), max(0, 200 - 15):min(w, 200 + 16)]
    non_zero = patch[patch > 0]
    if len(non_zero) > 0:
        target_label = int(np.bincount(non_zero).argmax())

if target_label > 0:
    clean_mask = (labels == target_label).astype(np.uint8)

cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
chosen_c = max(cnts, key=cv2.contourArea)
peri = cv2.arcLength(chosen_c, True)
approx_poly = cv2.approxPolyDP(chosen_c, 0.025 * peri, True)

# Let's also detect the internal ridge line dividing top yellow face and front red face
# The ridge starts around V1 [147, 436] or between V0 and V2, and goes to V3 [231, 598]
pts_2d = [p[0] for p in approx_poly]
print("Silhouette vertices:", pts_2d)

# Draw the exact physical package boundary and the internal ridge
annotated = img.copy()

# Fill subtle package face
cv2.fillPoly(annotated, [approx_poly], (0, 255, 163))
cv2.addWeighted(annotated, 0.15, img, 0.85, 0, annotated)

# Draw perimeter edges
for i in range(len(pts_2d)):
    p1 = tuple(pts_2d[i])
    p2 = tuple(pts_2d[(i + 1) % len(pts_2d)])
    cv2.line(annotated, p1, p2, (0, 255, 163), 3, cv2.LINE_AA)

# Draw internal ridge line connecting the corner dividing the faces
# From internal edge detection, find the strongest line segment inside the polygon
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 40, 120) & (clean_mask * 255)
lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=45, minLineLength=40, maxLineGap=20)
if lines is not None:
    # Filter lines that are roughly along the ridge (from top-left towards bottom-center)
    for l in lines:
        pts = l.flatten()
        dx = pts[2] - pts[0]
        dy = pts[3] - pts[1]
        length = np.hypot(dx, dy)
        angle = np.degrees(np.arctan2(dy, dx)) % 180
        # The ridge angle in this image is around 60-80 degrees
        if 50 < angle < 95 and length > 45:
            cv2.line(annotated, (pts[0], pts[1]), (pts[2], pts[3]), (0, 229, 255), 2, cv2.LINE_AA)
            break

# Draw glowing nodes on each physical corner
for i, pt in enumerate(pts_2d):
    cv2.circle(annotated, tuple(pt), 7, (0, 255, 163), -1, cv2.LINE_AA)
    cv2.circle(annotated, tuple(pt), 9, (255, 255, 255), 2, cv2.LINE_AA)

cv2.imwrite(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\clean_physical_solution.jpg', annotated)
print("Saved clean_physical_solution.jpg")
