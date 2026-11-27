import cv2
import numpy as np

img = cv2.imread('latest_live_frame.jpg')
h, w = img.shape[:2]
tap_x, tap_y = 200, 500

from ultralytics import SAM
sam = SAM('BoxDimensioning/mobile_sam.pt')
res = sam.predict(img, points=[[tap_x, tap_y]], labels=[1], verbose=False)
raw_mask = res[0].masks.data[0].cpu().numpy().astype(np.uint8)
mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

if np.sum(mask) < 2500:
    for box_size in [180, 260, 340]:
        bx1 = max(0, tap_x - box_size // 2)
        by1 = max(0, tap_y - box_size // 2)
        bx2 = min(w, tap_x + box_size // 2)
        by2 = min(h, tap_y + box_size // 2)
        res_b = sam.predict(img, bboxes=[[bx1, by1, bx2, by2]], verbose=False)
        if res_b and res_b[0].masks is not None:
            raw_b = res_b[0].masks.data[0].cpu().numpy().astype(np.uint8)
            mask_b = cv2.resize(raw_b, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
            if np.sum(mask_b) >= 2500:
                mask = mask_b
                break

clean_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
num_labels, labels, _, _ = cv2.connectedComponentsWithStats(clean_mask)
target_label = labels[tap_y, tap_x]
if target_label == 0:
    patch = labels[max(0, tap_y - 15):min(h, tap_y + 16), max(0, tap_x - 15):min(w, tap_x + 16)]
    non_zero = patch[patch > 0]
    if len(non_zero) > 0:
        target_label = int(np.bincount(non_zero).argmax())

if target_label > 0:
    clean_mask = (labels == target_label).astype(np.uint8)

cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
chosen_c = max(cnts, key=cv2.contourArea)
peri = cv2.arcLength(chosen_c, True)
approx_poly = cv2.approxPolyDP(chosen_c, 0.025 * peri, True)
poly_pts = approx_poly[:, 0, :]

# Sub-pixel refinement
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
poly_refined = cv2.cornerSubPix(
    gray, poly_pts.astype(np.float32), (5, 5), (-1, -1),
    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
)

N = len(poly_refined)
print(f"Detected {N} physical corners on the package:")
for i, p in enumerate(poly_refined):
    print(f"  P{i}: [{p[0]:.1f}, {p[1]:.1f}]")

# Build perimeter edges: [0, 1], [1, 2], ..., [N-1, 0]
perimeter_edges = [[i, (i + 1) % N] for i in range(N)]

# Check internal fold ridge
edges_img = cv2.Canny(gray, 40, 120) & (clean_mask * 255)
lines = cv2.HoughLinesP(edges_img, 1, np.pi/180, threshold=45, minLineLength=40, maxLineGap=20)
internal_edge = None
if lines is not None:
    for l in lines:
        pts = l.flatten()
        dx, dy = pts[2] - pts[0], pts[3] - pts[1]
        length = np.hypot(dx, dy)
        angle = np.degrees(np.arctan2(dy, dx)) % 180
        if 50 < angle < 95 and length > 45:
            internal_edge = pts
            break

annotated = img.copy()

# Transparent face fill
overlay = annotated.copy()
cv2.fillPoly(overlay, [poly_refined.astype(int)], (0, 255, 163))
cv2.addWeighted(overlay, 0.12, annotated, 0.88, 0, annotated)

# Draw perimeter edges in emerald green
for p1_idx, p2_idx in perimeter_edges:
    p1 = tuple(poly_refined[p1_idx].astype(int))
    p2 = tuple(poly_refined[p2_idx].astype(int))
    cv2.line(annotated, p1, p2, (0, 255, 163), 3, cv2.LINE_AA)

# Draw internal ridge line in cyan
if internal_edge is not None:
    cv2.line(annotated, (internal_edge[0], internal_edge[1]), (internal_edge[2], internal_edge[3]), (255, 229, 0), 2, cv2.LINE_AA)

# Draw glowing corner nodes on EVERY physical corner
for i, pt in enumerate(poly_refined):
    cv2.circle(annotated, tuple(pt.astype(int)), 7, (0, 255, 163), -1, cv2.LINE_AA)
    cv2.circle(annotated, tuple(pt.astype(int)), 9, (255, 255, 255), 2, cv2.LINE_AA)

cv2.imwrite(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\test_physical_overlay.jpg', annotated)
print("Saved test_physical_overlay.jpg successfully!")
