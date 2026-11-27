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

# Find internal edges inside clean_mask
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
edges = cv2.Canny(blurred, 50, 150)
edges_inside = edges & (clean_mask * 255)

# Find line segments via probabilistic Hough
lines = cv2.HoughLinesP(edges_inside, 1, np.pi/180, threshold=40, minLineLength=30, maxLineGap=15)

annotated = img.copy()
if lines is not None:
    print(f"Found {len(lines)} internal edge lines")
    for line in lines:
        pts = line.flatten()
        if len(pts) == 4:
            x1, y1, x2, y2 = pts
            cv2.line(annotated, (x1, y1), (x2, y2), (0, 255, 255), 2)

cv2.imwrite(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\debug_internal_lines.jpg', annotated)
print("Saved debug_internal_lines.jpg")
