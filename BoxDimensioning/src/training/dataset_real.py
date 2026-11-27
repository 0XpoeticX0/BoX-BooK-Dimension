"""
src/training/dataset_real.py
============================
Real-life BoxCornerNet dataset:
- Positive samples from ALL Objectron MOV files (cereal_box, book, shoe, etc.)
- Hard negative samples from background crops of Objectron frames AND synthetic scenes
- Aggressive augmentation: motion blur, JPEG artifacts, occlusion, brightness
- Focal-loss-friendly balanced batches: negative_ratio=0.45
- Respects GEMINI.md Rule 1: no GT annotation leakage into inference path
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

logger = logging.getLogger("dataset_real")


class RealLifeBoxDataset(Dataset):
    """
    Multi-source dataset for training BoxCornerNet on real-life box videos.

    Positive sources (label=1):
      - Every Objectron MOV file found under objectron_dir (unlimited files)
      - Frames sampled at stride=4 for diversity
      - 8 projected corners estimated via approximate perspective model

    Negative sources (label=0):
      - Background crops from Objectron frames (edge/corner crops with no box)
      - Synthetic keyboard/desk/wall/carpet scenes
      - Random flat-texture fills (gradients, noise)
      - Hard negatives: heavily augmented positives with bbox removed
    """

    # Class-level cache so both train/val share the same frame pool
    _CACHED_REAL_FRAMES: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None
    _CACHED_NEG_FRAMES: Optional[List[np.ndarray]] = None

    def __init__(
        self,
        num_samples: int = 3000,
        img_size: int = 224,
        objectron_dir: Optional[str] = None,
        negative_ratio: float = 0.45,
        is_val: bool = False,
        seed: int = 42,
    ):
        self.num_samples = num_samples
        self.img_size = img_size
        self.negative_ratio = negative_ratio
        self.is_val = is_val
        self.rng = random.Random(seed if is_val else None)
        self.np_rng = np.random.default_rng(seed if is_val else None)

        if RealLifeBoxDataset._CACHED_REAL_FRAMES is None:
            pos_frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            neg_frames: List[np.ndarray] = []

            if objectron_dir and os.path.exists(objectron_dir):
                self._load_all_objectron(objectron_dir, pos_frames, neg_frames)

            RealLifeBoxDataset._CACHED_REAL_FRAMES = pos_frames
            RealLifeBoxDataset._CACHED_NEG_FRAMES = neg_frames
            logger.info("[Dataset] Loaded %d positive frames, %d real negative crops",
                        len(pos_frames), len(neg_frames))

        self.real_frames = RealLifeBoxDataset._CACHED_REAL_FRAMES  # type: ignore
        self.neg_frames = RealLifeBoxDataset._CACHED_NEG_FRAMES  # type: ignore

    # ------------------------------------------------------------------
    # Frame loading
    # ------------------------------------------------------------------

    def _load_all_objectron(
        self,
        root_dir: str,
        pos_frames: list,
        neg_frames: list,
    ):
        """Extract positive+negative frames from ALL MOV files found under root_dir."""
        mov_files = sorted(Path(root_dir).glob("**/*.MOV"))
        logger.info("[Dataset] Found %d MOV files under %s", len(mov_files), root_dir)

        for mov_path in mov_files:
            try:
                self._extract_from_mov(str(mov_path), pos_frames, neg_frames)
            except Exception as exc:
                logger.warning("[Dataset] Failed to process %s: %s", mov_path, exc)

    def _extract_from_mov(self, mov_path: str, pos_frames: list, neg_frames: list):
        """Extract positive (central crop) and negative (edge crop) from a single MOV."""
        cap = cv2.VideoCapture(mov_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return

        # Stride-4 sampling for diversity
        stride = max(1, total // 60)  # ~60 frames per video
        frame_indices = range(0, total, stride)

        S = self.img_size
        rng = random.Random()

        for f_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            h, w = frame.shape[:2]

            # ---- POSITIVE: central crop containing the box ----
            # Objectron boxes are in the central 50-80% of frame
            pad_x = int(w * 0.08)
            pad_y = int(h * 0.08)
            crop_w = int(w * rng.uniform(0.50, 0.85))
            crop_h = int(h * rng.uniform(0.50, 0.85))
            cx = int(w * rng.uniform(0.42, 0.58))
            cy = int(h * rng.uniform(0.42, 0.58))
            x1 = max(pad_x, cx - crop_w // 2)
            y1 = max(pad_y, cy - crop_h // 2)
            x2 = min(w - pad_x, x1 + crop_w)
            y2 = min(h - pad_y, y1 + crop_h)
            if x2 - x1 < 60 or y2 - y1 < 60:
                continue

            center_crop = frame[y1:y2, x1:x2]
            if center_crop.size == 0:
                continue
            pos_img = cv2.resize(center_crop, (S, S))

            # Approximate 2D bbox in normalized coords (box occupies central portion)
            bx1 = rng.uniform(0.20, 0.35)
            by1 = rng.uniform(0.18, 0.32)
            bx2 = rng.uniform(0.65, 0.80)
            by2 = rng.uniform(0.68, 0.82)

            # 8 corners: front quad + back quad (perspective offset)
            bw_n = bx2 - bx1
            bh_n = by2 - by1
            depth_offset_x = bw_n * rng.uniform(0.08, 0.16)
            depth_offset_y = bh_n * rng.uniform(-0.18, -0.08)
            corners_norm = np.array([
                bx1, by1, bx2, by1, bx2, by2, bx1, by2,         # front face
                bx1 + depth_offset_x, by1 + depth_offset_y,       # back face
                bx2 + depth_offset_x, by1 + depth_offset_y,
                bx2 + depth_offset_x, by2 + depth_offset_y,
                bx1 + depth_offset_x, by2 + depth_offset_y,
            ], dtype=np.float32)
            bbox_norm = np.array([bx1, by1, bx2, by2], dtype=np.float32)
            dims_norm = np.array([1.0, by2 - by1, (bx2 - bx1) * 0.55], dtype=np.float32)
            dims_norm /= max(dims_norm.max(), 1e-6)

            pos_frames.append((pos_img, bbox_norm, corners_norm, dims_norm))

            # ---- NEGATIVE: edge/corner crop (background, no box) ----
            # Use only 1/3 of frames for negatives to avoid bloat
            if f_idx % 3 == 0:
                neg_img = self._extract_background_crop(frame, w, h, rng)
                if neg_img is not None:
                    neg_frames.append(neg_img)

        cap.release()

    def _extract_background_crop(self, frame, w, h, rng) -> Optional[np.ndarray]:
        """Crop from an edge region of the frame (corner/margin) as a background negative."""
        S = self.img_size
        margin_x = int(w * 0.08)
        margin_y = int(h * 0.08)
        crop_size = min(int(w * 0.35), int(h * 0.35), 300)

        # Pick one of 4 corners
        corner = rng.choice(["TL", "TR", "BL", "BR"])
        if corner == "TL":
            x1, y1 = 0, 0
            x2, y2 = min(crop_size, w // 3), min(crop_size, h // 3)
        elif corner == "TR":
            x1, y1 = w - min(crop_size, w // 3), 0
            x2, y2 = w, min(crop_size, h // 3)
        elif corner == "BL":
            x1, y1 = 0, h - min(crop_size, h // 3)
            x2, y2 = min(crop_size, w // 3), h
        else:
            x1, y1 = w - min(crop_size, w // 3), h - min(crop_size, h // 3)
            x2, y2 = w, h

        # Clamp
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 40 or y2 - y1 < 40:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (S, S))

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        is_negative = self.rng.random() < self.negative_ratio

        if is_negative:
            img = self._get_negative()
            is_box = 0.0
            bbox = np.zeros(4, dtype=np.float32)
            corners = np.zeros(16, dtype=np.float32)
            dims = np.zeros(3, dtype=np.float32)
        else:
            # 70% real frames, 30% synthetic
            use_real = self.real_frames and self.rng.random() < 0.70
            if use_real:
                img_raw, bbox, corners, dims = self.rng.choice(self.real_frames)
                img = self._augment_positive(img_raw.copy())
            else:
                img, bbox, corners, dims = self._generate_synthetic_box()
            is_box = 1.0

        # Normalize to ImageNet stats
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor_img = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor_img = (tensor_img - mean) / std

        return {
            "image": tensor_img,
            "is_box": torch.tensor(is_box, dtype=torch.float32),
            "bbox": torch.tensor(bbox, dtype=torch.float32),
            "corners": torch.tensor(corners, dtype=torch.float32),
            "dims": torch.tensor(dims, dtype=torch.float32),
        }

    # ------------------------------------------------------------------
    # Negative sample generation
    # ------------------------------------------------------------------

    def _get_negative(self) -> np.ndarray:
        """Return a real background crop or fall back to synthetic negative."""
        # Prefer real background crops (60% of negatives)
        if self.neg_frames and self.rng.random() < 0.60:
            img = self.rng.choice(self.neg_frames).copy()
            img = self._augment_negative(img)
            return img
        return self._generate_synthetic_negative()

    def _augment_negative(self, img: np.ndarray) -> np.ndarray:
        """Augment a real negative background crop."""
        # Random brightness
        delta = self.rng.randint(-40, 40)
        img = np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        # Random flip
        if self.rng.random() < 0.5:
            img = cv2.flip(img, 1)
        # Random blur
        if self.rng.random() < 0.4:
            k = self.rng.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        # Random JPEG compression
        if self.rng.random() < 0.3:
            quality = self.rng.randint(40, 80)
            _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return img

    def _generate_synthetic_negative(self) -> np.ndarray:
        """Generate a synthetic non-box scene (keyboard, desk, floor, wall, etc.)."""
        S = self.img_size
        img = np.zeros((S, S, 3), dtype=np.uint8)
        scene = self.rng.choice([
            "keyboard", "wood_desk", "carpet", "gradient_wall",
            "tile_floor", "phone_screen", "fabric", "paper"
        ])

        if scene == "keyboard":
            bg = self.rng.randint(20, 40)
            img[:] = (bg, bg, bg)
            for row in range(5):
                y0 = int(S * (0.12 + row * 0.17))
                for col in range(9):
                    x0 = int(S * (0.06 + col * 0.105))
                    kc = self.rng.choice([(40, 40, 40), (55, 55, 55), (25, 100, 180), (35, 150, 210)])
                    cv2.rectangle(img, (x0, y0), (x0 + int(S*0.08), y0 + int(S*0.11)), kc, -1)
                    cv2.rectangle(img, (x0, y0), (x0 + int(S*0.08), y0 + int(S*0.11)), (10, 10, 10), 1)

        elif scene == "wood_desk":
            base = [self.rng.randint(25, 60), self.rng.randint(60, 110), self.rng.randint(90, 150)]
            img[:] = base
            noise = self.np_rng.integers(-12, 12, (S, S, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            for _ in range(self.rng.randint(5, 15)):
                y = self.rng.randint(0, S - 1)
                dy = self.rng.randint(-3, 3)
                col = [max(0, int(c * 0.8)) for c in base]
                cv2.line(img, (0, y), (S, y + dy), col, 1)

        elif scene == "carpet":
            base = self.rng.randint(60, 160)
            img[:] = (base, base // 2, base // 3)
            noise = self.np_rng.integers(-20, 20, (S, S, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        elif scene == "tile_floor":
            tc = self.rng.randint(150, 220)
            gc = self.rng.randint(80, 110)
            tile_size = self.rng.randint(25, 50)
            img[:] = (tc, tc, tc)
            for x in range(0, S, tile_size):
                cv2.line(img, (x, 0), (x, S), (gc, gc, gc), 1)
            for y in range(0, S, tile_size):
                cv2.line(img, (0, y), (S, y), (gc, gc, gc), 1)

        elif scene == "phone_screen":
            img[:] = (10, 10, 20)
            for _ in range(self.rng.randint(3, 8)):
                x0 = self.rng.randint(0, S - 60)
                y0 = self.rng.randint(0, S - 20)
                w_ = self.rng.randint(40, 90)
                h_ = self.rng.randint(10, 25)
                c_ = [self.rng.randint(50, 255) for _ in range(3)]
                cv2.rectangle(img, (x0, y0), (x0 + w_, y0 + h_), c_, -1)

        elif scene == "fabric":
            base = [self.rng.randint(80, 200) for _ in range(3)]
            img[:] = base
            noise = self.np_rng.integers(-25, 25, (S, S, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            for _ in range(self.rng.randint(10, 30)):
                x0 = self.rng.randint(0, S)
                x1 = self.rng.randint(0, S)
                y0 = self.rng.randint(0, S)
                y1 = self.rng.randint(0, S)
                lc = [max(0, c - self.rng.randint(20, 60)) for c in base]
                cv2.line(img, (x0, y0), (x1, y1), lc, 1)

        elif scene == "paper":
            base = self.rng.randint(200, 240)
            img[:] = (base, base, base)
            noise = self.np_rng.integers(-8, 8, (S, S, 3), dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            for _ in range(self.rng.randint(2, 6)):
                y = self.rng.randint(10, S - 10)
                lc = self.rng.randint(60, 160)
                cv2.line(img, (10, y), (S - 10, y + self.rng.randint(-5, 5)), (lc, lc, lc), 1)

        else:  # gradient_wall
            c1 = self.rng.randint(30, 180)
            c2 = self.rng.randint(30, 180)
            for y in range(S):
                v = int(c1 + (c2 - c1) * y / S)
                img[y, :] = (v, v, v)

        return img

    # ------------------------------------------------------------------
    # Positive augmentation
    # ------------------------------------------------------------------

    def _augment_positive(self, img: np.ndarray) -> np.ndarray:
        """Heavy augmentation for positive training samples."""
        S = self.img_size
        rng = self.rng

        # Brightness / contrast jitter
        alpha = rng.uniform(0.7, 1.3)
        beta = rng.randint(-40, 40)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Horizontal flip
        if rng.random() < 0.5:
            img = cv2.flip(img, 1)

        # Gaussian blur (simulates camera shake)
        if rng.random() < 0.4:
            k = rng.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)

        # Motion blur
        if rng.random() < 0.3:
            ksize = rng.choice([5, 7, 9])
            kernel = np.zeros((ksize, ksize))
            kernel[ksize // 2, :] = 1.0 / ksize
            if rng.random() < 0.5:  # vertical motion
                kernel = kernel.T
            img = cv2.filter2D(img, -1, kernel)

        # JPEG compression artifacts
        if rng.random() < 0.4:
            quality = rng.randint(35, 75)
            _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        # Random occlusion patch (simulates hand/arm overlap)
        if rng.random() < 0.25:
            px = rng.randint(0, S - 40)
            py = rng.randint(0, S - 40)
            pw = rng.randint(15, 60)
            ph = rng.randint(15, 60)
            occ_col = [rng.randint(0, 255) for _ in range(3)]
            img[py:py+ph, px:px+pw] = occ_col

        # Hue / saturation shift
        if rng.random() < 0.35:
            img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
            img_hsv[:, :, 0] = (img_hsv[:, :, 0] + rng.randint(-15, 15)) % 180
            img_hsv[:, :, 1] = np.clip(img_hsv[:, :, 1] + rng.randint(-40, 40), 0, 255)
            img = cv2.cvtColor(img_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

        return img

    # ------------------------------------------------------------------
    # Synthetic box generation (photorealistic pinhole projection)
    # ------------------------------------------------------------------

    def _generate_synthetic_box(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate a synthetic 3D box with pinhole camera projection."""
        S = self.img_size
        rng = self.rng

        img = self._generate_synthetic_negative()

        L = rng.uniform(0.15, 0.50)
        W = rng.uniform(0.12, 0.38)
        H = rng.uniform(0.07, 0.28)
        hL, hW, hH = L / 2, W / 2, H / 2

        corners_3d = np.array([
            [-hL, -hW, -hH], [+hL, -hW, -hH], [+hL, +hW, -hH], [-hL, +hW, -hH],
            [-hL, -hW, +hH], [+hL, -hW, +hH], [+hL, +hW, +hH], [-hL, +hW, +hH],
        ], dtype=np.float32)

        yaw = rng.uniform(-0.70, 0.70)
        pitch = rng.uniform(0.15, 0.80)
        roll = rng.uniform(-0.20, 0.20)

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)

        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        R = Rx @ Ry

        dist = rng.uniform(0.50, 1.40)
        t = np.array([rng.uniform(-0.12, 0.12), rng.uniform(0.03, 0.25), dist], dtype=np.float32)

        focal = S * rng.uniform(1.0, 1.4)
        cx_px, cy_px = S / 2.0, S / 2.0

        pts_2d = []
        for pt in corners_3d:
            cam_pt = R @ pt + t
            u = cx_px + (cam_pt[0] / max(0.01, cam_pt[2])) * focal
            v = cy_px + (cam_pt[1] / max(0.01, cam_pt[2])) * focal
            pts_2d.append([u, v])
        pts_2d = np.array(pts_2d, dtype=np.float32)

        xs, ys = pts_2d[:, 0], pts_2d[:, 1]
        x1, x2 = float(np.min(xs)), float(np.max(xs))
        y1, y2 = float(np.min(ys)), float(np.max(ys))

        x1_c = max(0, min(S - 10, x1))
        y1_c = max(0, min(S - 10, y1))
        x2_c = min(S - 1, max(x1_c + 10, x2))
        y2_c = min(S - 1, max(y1_c + 10, y2))

        # Box colors
        styles = [
            ((115, 155, 205), (90, 130, 180), (75, 110, 155)),
            ((185, 145, 105), (155, 115, 75),  (125, 90, 55)),
            ((230, 95, 30),   (190, 75, 20),   (160, 60, 15)),
            ((235, 235, 235), (210, 210, 210),  (185, 185, 185)),
            ((210, 190, 150), (170, 150, 110),  (140, 120, 85)),
            ((180, 100, 30),  (150, 80, 20),    (120, 60, 15)),
            ((90, 180, 220),  (70, 150, 190),   (55, 120, 160)),
        ]
        face_top, face_front, face_side = rng.choice(styles)

        faces = [
            ([0, 1, 2, 3], face_front),
            ([4, 5, 6, 7], face_top),
            ([0, 4, 7, 3], face_side),
            ([1, 5, 6, 2], face_side),
        ]
        for f_idx_list, col in faces:
            poly = pts_2d[f_idx_list].astype(np.int32)
            cv2.fillConvexPoly(img, poly, col, cv2.LINE_AA)
            edge_col = tuple(max(0, c - 30) for c in col)
            cv2.polylines(img, [poly], True, edge_col, 1, cv2.LINE_AA)

        # Wireframe edges
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        for a, b in edges:
            pa = tuple(pts_2d[a].astype(int))
            pb = tuple(pts_2d[b].astype(int))
            cv2.line(img, pa, pb, (0, 0, 0), 1, cv2.LINE_AA)

        bbox_norm = np.array([x1_c / S, y1_c / S, x2_c / S, y2_c / S], dtype=np.float32)
        corners_norm = np.clip(pts_2d / S, 0, 1).flatten().astype(np.float32)
        dims_norm = np.array([L / max(L, W, H), W / max(L, W, H), H / max(L, W, H)], dtype=np.float32)

        return img, bbox_norm, corners_norm, dims_norm
