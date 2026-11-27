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
poly_pts = approx_poly[:, 0, :]

# Refine with sub-pixel
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
poly_refined = cv2.cornerSubPix(
    gray, poly_pts.astype(np.float32), (5, 5), (-1, -1),
    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
)

print("Refined physical corners:")
for i, pt in enumerate(poly_refined):
    print(f"  Corner {i}: [{pt[0]:.1f}, {pt[1]:.1f}]")

# Let's verify each corner on the image
annotated = img.copy()
# Draw clean boundary polygon
for i in range(len(poly_refined)):
    p1 = tuple(poly_refined[i].astype(int))
    p2 = tuple(poly_refined[(i + 1) % len(poly_refined)].astype(int))
    cv2.line(annotated, p1, p2, (0, 255, 163), 3, cv2.LINE_AA)

for i, pt in enumerate(poly_refined):
    cv2.circle(annotated, tuple(pt.astype(int)), 7, (0, 255, 163), -1, cv2.LINE_AA)
    cv2.circle(annotated, tuple(pt.astype(int)), 9, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(annotated, f"C{i}", (int(pt[0])+8, int(pt[1])-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 163), 2)

out_path = r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\exact_corners_verified.jpg'
cv2.imwrite(out_path, annotated)
print("Saved exact_corners_verified.jpg")
