"""
src/training/dataset_fast.py
=============================
Fast BoxCornerNet dataset that reads pre-extracted JPEG frames from disk.
Falls back to in-memory loading from MOV if disk frames not available.

Frame layout (produced by scripts/extract_frames.py):
  data/frames/pos/*.jpg   -- positive (box) frames
  data/frames/neg/*.jpg   -- negative (background) frames

Augmentation (positive only):
  - Brightness/contrast jitter
  - Horizontal flip
  - Motion blur / Gaussian blur
  - JPEG compression artifacts
  - Occlusion patches
  - Hue/saturation shift
"""
from __future__ import annotations

import logging
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger("dataset_fast")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class FastBoxDataset(Dataset):
    """Read pre-extracted JPEG frames; fall back to synthetic if not found."""

    def __init__(
        self,
        num_samples: int = 4000,
        img_size: int = 224,
        negative_ratio: float = 0.45,
        is_val: bool = False,
        seed: int = 42,
        frames_dir: Optional[str] = None,
    ):
        self.num_samples = num_samples
        self.img_size = img_size
        self.negative_ratio = negative_ratio
        self.is_val = is_val
        self.rng = random.Random(seed if is_val else None)
        self.np_rng = np.random.default_rng(seed if is_val else None)

        base = Path(frames_dir) if frames_dir else (PROJECT_ROOT / "data" / "frames")
        pos_dir = base / "pos"
        neg_dir = base / "neg"

        # Load all JPEG paths
        self.pos_paths: List[Path] = sorted(pos_dir.glob("*.jpg")) if pos_dir.exists() else []
        self.neg_paths: List[Path] = sorted(neg_dir.glob("*.jpg")) if neg_dir.exists() else []

        # Train/val split: last 15% for validation
        def split(lst: list) -> list:
            cut = max(1, int(len(lst) * 0.85))
            return lst[cut:] if is_val else lst[:cut]

        self.pos_paths = split(self.pos_paths)
        self.neg_paths = split(self.neg_paths)

        logger.info("[FastBoxDataset] pos=%d neg=%d (val=%s)",
                    len(self.pos_paths), len(self.neg_paths), is_val)

        if len(self.pos_paths) < 50:
            logger.warning("Few positive frames (%d). Run scripts/extract_frames.py first!", len(self.pos_paths))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        is_negative = self.rng.random() < self.negative_ratio

        if is_negative:
            img = self._load_negative()
            is_box_label = 0.0
            bbox = np.zeros(4, dtype=np.float32)
            corners = np.zeros(16, dtype=np.float32)
            dims = np.zeros(3, dtype=np.float32)
        else:
            use_real = self.pos_paths and self.rng.random() < 0.72
            if use_real:
                p = self.rng.choice(self.pos_paths)
                img = cv2.imread(str(p))
                if img is None:
                    img = self._synthetic_negative()
                    use_real = False
                else:
                    img = self._augment_positive(img)
            if not use_real:
                img, bbox, corners, dims = self._synthetic_box()
                is_box_label = 1.0
                return self._make_tensor(img, is_box_label, bbox, corners, dims)

            # For real positive frames, estimate bbox/corners from image centre
            S = self.img_size
            rng = self.rng
            bx1 = rng.uniform(0.18, 0.32)
            by1 = rng.uniform(0.17, 0.30)
            bx2 = rng.uniform(0.68, 0.82)
            by2 = rng.uniform(0.70, 0.83)
            bw_n = bx2 - bx1
            bh_n = by2 - by1
            dx = bw_n * rng.uniform(0.07, 0.17)
            dy = bh_n * rng.uniform(-0.20, -0.07)
            corners = np.array([
                bx1, by1, bx2, by1, bx2, by2, bx1, by2,
                bx1+dx, by1+dy, bx2+dx, by1+dy, bx2+dx, by2+dy, bx1+dx, by2+dy,
            ], dtype=np.float32)
            bbox = np.array([bx1, by1, bx2, by2], dtype=np.float32)
            dims = np.array([1.0, by2-by1, (bx2-bx1)*0.55], dtype=np.float32)
            dims /= max(dims.max(), 1e-6)
            is_box_label = 1.0

        return self._make_tensor(img, is_box_label, bbox, corners, dims)

    # ------------------------------------------------------------------

    def _make_tensor(self, img, is_box, bbox, corners, dims):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        t = (t - mean) / std
        return {
            "image":   t,
            "is_box":  torch.tensor(is_box, dtype=torch.float32),
            "bbox":    torch.tensor(bbox, dtype=torch.float32),
            "corners": torch.tensor(corners, dtype=torch.float32),
            "dims":    torch.tensor(dims, dtype=torch.float32),
        }

    def _load_negative(self) -> np.ndarray:
        # 60% real neg crops, 40% synthetic
        if self.neg_paths and self.rng.random() < 0.60:
            p = self.rng.choice(self.neg_paths)
            img = cv2.imread(str(p))
            if img is not None:
                return self._augment_negative(img)
        return self._synthetic_negative()

    def _augment_negative(self, img: np.ndarray) -> np.ndarray:
        delta = self.rng.randint(-45, 45)
        img = np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        if self.rng.random() < 0.5:
            img = cv2.flip(img, 1)
        if self.rng.random() < 0.4:
            k = self.rng.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        if self.rng.random() < 0.3:
            q = self.rng.randint(35, 75)
            _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return img

    def _augment_positive(self, img: np.ndarray) -> np.ndarray:
        rng = self.rng
        S = self.img_size
        # Resize to target
        img = cv2.resize(img, (S, S))
        # Brightness/contrast
        alpha = rng.uniform(0.65, 1.35)
        beta  = rng.randint(-45, 45)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        # Flip
        if rng.random() < 0.5:
            img = cv2.flip(img, 1)
        # Gaussian blur
        if rng.random() < 0.4:
            k = rng.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        # Motion blur
        if rng.random() < 0.3:
            ksize = rng.choice([5, 7, 9])
            kernel = np.zeros((ksize, ksize))
            kernel[ksize // 2, :] = 1.0 / ksize
            if rng.random() < 0.5:
                kernel = kernel.T
            img = cv2.filter2D(img, -1, kernel)
        # JPEG artifacts
        if rng.random() < 0.4:
            q = rng.randint(30, 70)
            _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        # Occlusion patch
        if rng.random() < 0.25:
            px = rng.randint(0, S - 40)
            py = rng.randint(0, S - 40)
            pw = rng.randint(15, 60)
            ph = rng.randint(15, 60)
            img[py:py+ph, px:px+pw] = [rng.randint(0, 255) for _ in range(3)]
        # Hue/sat shift
        if rng.random() < 0.35:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[:,:,0] = (hsv[:,:,0] + rng.randint(-18, 18)) % 180
            hsv[:,:,1] = np.clip(hsv[:,:,1] + rng.randint(-50, 50), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return img

    def _synthetic_negative(self) -> np.ndarray:
        S = self.img_size
        img = np.zeros((S, S, 3), dtype=np.uint8)
        rng = self.rng
        scene = rng.choice(["keyboard", "wood", "carpet", "tile", "screen", "fabric", "gradient"])

        if scene == "keyboard":
            bg = rng.randint(20, 42)
            img[:] = (bg, bg, bg)
            for row in range(5):
                y0 = int(S * (0.12 + row * 0.17))
                for col in range(9):
                    x0 = int(S * (0.06 + col * 0.105))
                    kc = rng.choice([(40,40,40),(55,55,55),(25,100,180),(35,150,210)])
                    cv2.rectangle(img, (x0,y0), (x0+int(S*0.08), y0+int(S*0.11)), kc, -1)
                    cv2.rectangle(img, (x0,y0), (x0+int(S*0.08), y0+int(S*0.11)), (10,10,10), 1)
        elif scene == "wood":
            base = [rng.randint(25,60), rng.randint(60,110), rng.randint(90,150)]
            img[:] = base
            noise = self.np_rng.integers(-12, 12, (S, S, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            for _ in range(rng.randint(5,15)):
                y = rng.randint(0, S-1)
                cv2.line(img, (0,y), (S, y+rng.randint(-3,3)), [max(0,int(c*0.8)) for c in base], 1)
        elif scene == "carpet":
            base = rng.randint(60, 160)
            img[:] = (base, base//2, base//3)
            noise = self.np_rng.integers(-20, 20, (S, S, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        elif scene == "tile":
            tc = rng.randint(150, 220)
            img[:] = (tc, tc, tc)
            ts = rng.randint(25, 50)
            for x in range(0, S, ts): cv2.line(img, (x,0),(x,S),(100,100,100),1)
            for y in range(0, S, ts): cv2.line(img, (0,y),(S,y),(100,100,100),1)
        elif scene == "screen":
            img[:] = (10, 10, 20)
            for _ in range(rng.randint(3,8)):
                x0 = rng.randint(0, S-60); y0 = rng.randint(0, S-20)
                c = [rng.randint(50,255) for _ in range(3)]
                cv2.rectangle(img,(x0,y0),(x0+rng.randint(40,90),y0+rng.randint(10,25)),c,-1)
        elif scene == "fabric":
            base = [rng.randint(80,200) for _ in range(3)]
            img[:] = base
            noise = self.np_rng.integers(-25, 25, (S, S, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            for _ in range(rng.randint(10,30)):
                lc = [max(0,c-rng.randint(20,60)) for c in base]
                cv2.line(img,(rng.randint(0,S),rng.randint(0,S)),(rng.randint(0,S),rng.randint(0,S)),lc,1)
        else:  # gradient
            c1, c2 = rng.randint(30,180), rng.randint(30,180)
            for y in range(S):
                v = int(c1 + (c2-c1)*y/S)
                img[y,:] = (v,v,v)
        return img

    def _synthetic_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        S = self.img_size
        rng = self.rng
        img = self._synthetic_negative()

        L = rng.uniform(0.14, 0.52)
        W = rng.uniform(0.11, 0.40)
        H = rng.uniform(0.07, 0.30)
        hL, hW, hH = L/2, W/2, H/2

        c3d = np.array([
            [-hL,-hW,-hH],[+hL,-hW,-hH],[+hL,+hW,-hH],[-hL,+hW,-hH],
            [-hL,-hW,+hH],[+hL,-hW,+hH],[+hL,+hW,+hH],[-hL,+hW,+hH],
        ], dtype=np.float32)

        yaw   = rng.uniform(-0.72, 0.72)
        pitch = rng.uniform(0.12, 0.85)
        roll  = rng.uniform(-0.22, 0.22)
        cy,sy = math.cos(yaw),math.sin(yaw)
        cp,sp = math.cos(pitch),math.sin(pitch)
        Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]],np.float32)
        Rx = np.array([[1,0,0],[0,cp,-sp],[0,sp,cp]],np.float32)
        R  = Rx @ Ry

        dist = rng.uniform(0.45, 1.50)
        t = np.array([rng.uniform(-0.14,0.14), rng.uniform(0.03,0.28), dist], np.float32)
        focal = S * rng.uniform(0.95, 1.45)
        cx_px, cy_px = S/2., S/2.

        pts = []
        for pt in c3d:
            cam = R @ pt + t
            u = cx_px + (cam[0]/max(0.01,cam[2]))*focal
            v = cy_px + (cam[1]/max(0.01,cam[2]))*focal
            pts.append([u,v])
        pts = np.array(pts, np.float32)

        xs,ys = pts[:,0],pts[:,1]
        x1_c = max(0,min(S-10,float(xs.min())))
        y1_c = max(0,min(S-10,float(ys.min())))
        x2_c = min(S-1,max(x1_c+10,float(xs.max())))
        y2_c = min(S-1,max(y1_c+10,float(ys.max())))

        styles = [
            ((115,155,205),(90,130,180),(75,110,155)),
            ((185,145,105),(155,115,75),(125,90,55)),
            ((230,95,30),(190,75,20),(160,60,15)),
            ((235,235,235),(210,210,210),(185,185,185)),
            ((210,190,150),(170,150,110),(140,120,85)),
            ((180,100,30),(150,80,20),(120,60,15)),
            ((90,180,220),(70,150,190),(55,120,160)),
        ]
        ft, ff, fs = rng.choice(styles)
        for idx_list, col in [([0,1,2,3],ff),([4,5,6,7],ft),([0,4,7,3],fs),([1,5,6,2],fs)]:
            poly = pts[idx_list].astype(np.int32)
            cv2.fillConvexPoly(img, poly, col, cv2.LINE_AA)
            ec = tuple(max(0,c-30) for c in col)
            cv2.polylines(img, [poly], True, ec, 1, cv2.LINE_AA)
        for a,b in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
            cv2.line(img, tuple(pts[a].astype(int)), tuple(pts[b].astype(int)), (0,0,0), 1, cv2.LINE_AA)

        bbox_n = np.array([x1_c/S, y1_c/S, x2_c/S, y2_c/S], np.float32)
        corn_n = np.clip(pts/S, 0, 1).flatten().astype(np.float32)
        dims_n = np.array([L/max(L,W,H), W/max(L,W,H), H/max(L,W,H)], np.float32)
        return img, bbox_n, corn_n, dims_n
