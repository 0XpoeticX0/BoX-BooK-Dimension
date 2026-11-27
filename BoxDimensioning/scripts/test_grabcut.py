import cv2
import numpy as np

img = cv2.imread("BoxDimensioning/data/benchmark_20/images/cereal_box_photo_01.jpg")
h, w = img.shape[:2]
# Downscale for fast segmentation
scale = 480.0 / max(h, w)
small = cv2.resize(img, (int(w * scale), int(h * scale)))
sh, sw = small.shape[:2]

# Center rect as probable foreground
rect = (int(sw * 0.15), int(sh * 0.15), int(sw * 0.70), int(sh * 0.70))
mask = np.zeros((sh, sw), np.uint8)
bgd_model = np.zeros((1, 65), np.float64)
fgd_model = np.zeros((1, 65), np.float64)

cv2.grabCut(small, mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype('uint8')

# Find largest contour in foreground
cnts, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if cnts:
    c = max(cnts, key=cv2.contourArea)
    r = cv2.minAreaRect(c)
    (cx, cy), (rw, rh), angle = r
    # Upscale
    bw, bh = max(rw, rh) / scale, min(rw, rh) / scale
    print(f"Segmented Package: {bw:.1f} x {bh:.1f} px | Aspect: {bw/max(1.0, bh):.2f}")
    print("Ground truth: 24.0 x 18.0 x 7.5 cm (Aspect: 24/18 = 1.33)")
