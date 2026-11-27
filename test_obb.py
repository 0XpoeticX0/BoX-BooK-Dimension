import cv2
import numpy as np
import open3d as o3d
from transformers import pipeline
from PIL import Image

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

# Depth
depth_pipe = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device=-1)
small_rgb = cv2.cvtColor(cv2.resize(img, (518, 518)), cv2.COLOR_BGR2RGB)
depth_out = depth_pipe(Image.fromarray(small_rgb))['depth']
disp_raw = cv2.resize(np.array(depth_out, dtype=np.float32), (w, h))

# Scale to target distance ~0.75m
d_min, d_max = float(np.percentile(disp_raw, 5)), float(np.percentile(disp_raw, 95))
disp_norm = np.clip((disp_raw - d_min) / (d_max - d_min + 1e-6), 0.05, 1.0)
z_meters = 0.74 / (disp_norm + 0.1)

# Back-project 3D point cloud
fx, fy, cx, cy = 520.0, 520.0, w / 2.0, h / 2.0
ys, xs = np.where(clean_mask)
zs = z_meters[ys, xs]
X = (xs - cx) * zs / fx
Y = (ys - cy) * zs / fy
pts_3d = np.stack([X, Y, zs], axis=-1)

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts_3d)
obb = pcd.get_oriented_bounding_box()
corners_3d = np.asarray(obb.get_box_points())

K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
pts_2d, _ = cv2.projectPoints(corners_3d, np.zeros(3), np.zeros(3), K, None)
pts_2d = pts_2d.reshape(-1, 2).astype(int)

print("Open3D OBB extents (cm):", np.sort(obb.extent)[::-1] * 100.0)
print("OBB 2D projected corners:")
for i, pt in enumerate(pts_2d):
    print(f"  P{i}: {pt.tolist()}")

annotated_obb = img.copy()
for i, pt in enumerate(pts_2d):
    cv2.circle(annotated_obb, tuple(pt), 6, (0, 255, 255), -1)
    cv2.putText(annotated_obb, f"{i}", (pt[0]+5, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

cv2.imwrite(r'C:\Users\MaHir0\.gemini\antigravity\brain\6d5fb9e8-d606-4d3b-b4af-cbc0fcd805d6\debug_obb.jpg', annotated_obb)
print("Saved debug_obb.jpg")
