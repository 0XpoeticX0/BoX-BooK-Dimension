import cv2
import numpy as np
from ultralytics import SAM

img = cv2.imread('latest_live_frame.jpg')
h, w = img.shape[:2]
tap_x, tap_y = 200, 500 # Tap point on the box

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

# Find contours
cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
chosen_c = max(cnts, key=cv2.contourArea)

peri = cv2.arcLength(chosen_c, True)
approx_poly = cv2.approxPolyDP(chosen_c, 0.025 * peri, True)
print("Contour area:", cv2.contourArea(chosen_c))
print("Convex hull vertices:", len(cv2.convexHull(chosen_c)))
print("ApproxPoly vertices (0.025):", len(approx_poly))
for i, pt in enumerate(approx_poly):
    print(f"  V{i}: {pt[0].tolist()}")

# Let's draw approxPoly on the image
annotated = img.copy()
cv2.drawContours(annotated, [approx_poly], -1, (0, 255, 163), 3)
for i, pt in enumerate(approx_poly):
    cv2.circle(annotated, tuple(pt[0]), 7, (0, 255, 0), -1)
    cv2.putText(annotated, f"V{i}", (pt[0][0]+10, pt[0][1]+5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

out_debug = r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\debug_approx_poly.jpg'
cv2.imwrite(out_debug, annotated)
print("Saved debug_approx_poly.jpg")
