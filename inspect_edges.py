import cv2
import numpy as np

img = cv2.imread(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\live_signal_box.jpg')
h, w = img.shape[:2]

from ultralytics import SAM
sam = SAM('BoxDimensioning/mobile_sam.pt')
res = sam.predict(img, points=[[int(0.33*w), int(0.48*h)]], labels=[1], verbose=False)
raw_mask = res[0].masks.data[0].cpu().numpy().astype(np.uint8)
mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

clean_mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
chosen_c = max(cnts, key=cv2.contourArea)
peri = cv2.arcLength(chosen_c, True)
approx_poly = cv2.approxPolyDP(chosen_c, 0.025 * peri, True)
poly_pts = approx_poly[:, 0, :]

# Sub-pixel
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
poly_refined = cv2.cornerSubPix(
    gray, poly_pts.astype(np.float32), (5, 5), (-1, -1),
    (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
)

print(f"Number of polygon corners: {len(poly_refined)}")
for i in range(len(poly_refined)):
    p1 = poly_refined[i]
    p2 = poly_refined[(i + 1) % len(poly_refined)]
    d_px = np.linalg.norm(p1 - p2)
    print(f"Edge {i} -> {(i+1)%len(poly_refined)}: {d_px:.1f} pixels")
