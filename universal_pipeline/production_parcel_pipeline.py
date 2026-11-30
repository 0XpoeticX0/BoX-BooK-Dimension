"""
Phase 3 Separate Production Candidate Pipeline:
  YOLO11n parcel detector -> dedicated geometry model ('v1' or 'v2_highres')
  -> cuboid topology validation -> temporal SO(3) corner identity tracking
  -> scale-honest dimension reconstruction (never fabricates metric scale).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from universal_pipeline.class_agnostic_model import (
    CUBOID_FACES,
    CUBOID_SYMMETRY_PERMS,
    ClassAgnosticBoxCornerNet,
)
from universal_pipeline.v2_cuboid_model import V2GeometryNet
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def _seg_int(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, p3, p4) != ccw(p2, p3, p4)) and (ccw(p1, p2, p3) != ccw(p1, p2, p4))


def validate_cuboid_2d(corners_px: np.ndarray) -> Tuple[bool, str]:
    """Validate 8 corners + 12 canonical edges have no crossed faces or inverted/collapsed axes."""
    if corners_px.shape != (8, 2) or not np.all(np.isfinite(corners_px)):
        return False, "nonfinite_corners"
    for a, b, c, d in CUBOID_FACES:
        if _seg_int(corners_px[a], corners_px[b], corners_px[c], corners_px[d]) or _seg_int(
            corners_px[b], corners_px[c], corners_px[d], corners_px[a]
        ):
            return False, "crossed_face_edges"
    for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
        vecs = np.array([corners_px[b] - corners_px[a] for a, b in pairs], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        if np.any(norms < 2.0):
            return False, "collapsed_edge"
        dirs = vecs / norms
        md = dirs.mean(axis=0)
        mn = float(np.linalg.norm(md))
        if mn < 1e-4 or np.any((dirs @ (md / mn)) < 0.0):
            return False, "inverted_axis_edge"
    return True, "valid"


class ProductionParcelPipeline:
    """
    Dedicated Detection + Geometry Production Candidate:
      - YOLO11n parcel detector
      - V1 ('v1') or V2 High-Res ('v2_highres') corner model
      - Temporal SO(3) corner identity tracker
      - Scale-honest metric dimensioning (requires valid K + metric depth/scale)
    """

    def __init__(
        self,
        yolo_weights: Path,
        geom_weights: Path,
        geom_variant: str = "v2_highres",
        conf_thresh: float = 0.25,
        min_vis_mean: float = 0.35,
        max_uncertainty: float = 0.25,
    ):
        assert geom_variant in ("v1", "v2_highres")
        from ultralytics import YOLO

        self.yolo = YOLO(str(yolo_weights))
        self.geom_variant = geom_variant
        self.conf_thresh = conf_thresh
        self.min_vis_mean = min_vis_mean
        self.max_uncertainty = max_uncertainty

        ckpt = torch.load(geom_weights, map_location="cpu", weights_only=False)
        if geom_variant == "v1":
            self.geom = ClassAgnosticBoxCornerNet(num_kpts=8)
        else:
            self.geom = V2GeometryNet(variant="highres_corner", pretrained=False)
        self.geom.load_state_dict(ckpt["model_state"])
        self.geom.eval()

        self._prev_corners_px: Optional[np.ndarray] = None
        self._perms = CUBOID_SYMMETRY_PERMS.numpy()

    def reset_tracking(self) -> None:
        self._prev_corners_px = None

    def _stabilize_temporal_identity(self, corners_px: np.ndarray) -> np.ndarray:
        """Align predicted 8 corners to previous frame using valid SO(3) cuboid permutations."""
        if self._prev_corners_px is None:
            self._prev_corners_px = corners_px.copy()
            return corners_px
        best_perm = self._perms[0]
        best_cost = 1e12
        for p in self._perms:
            cost = float(np.linalg.norm(corners_px[p] - self._prev_corners_px, axis=-1).mean())
            if cost < best_cost:
                best_cost = cost
                best_perm = p
        aligned = corners_px[best_perm]
        self._prev_corners_px = aligned.copy()
        return aligned

    def process_frame(
        self,
        img_bgr: np.ndarray,
        K: Optional[np.ndarray] = None,
        metric_depth_m: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        ih, iw = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        det_res = self.yolo.predict(img_bgr, imgsz=320, conf=self.conf_thresh, device="cpu", verbose=False)[0]
        if det_res.boxes is None or len(det_res.boxes) == 0:
            return []

        outputs: List[Dict[str, Any]] = []
        boxes = det_res.boxes.xyxy.cpu().numpy()
        confs = det_res.boxes.conf.cpu().numpy()

        for box, yconf in zip(boxes, confs):
            bx1, by1, bx2, by2 = [float(v) for v in box]
            bw, bh = max(8.0, bx2 - bx1), max(8.0, by2 - by1)
            cx1, cy1 = max(0, int(bx1 - 0.18 * bw)), max(0, int(by1 - 0.18 * bh))
            cx2, cy2 = min(iw, int(bx2 + 0.18 * bw)), min(ih, int(by2 + 0.18 * bh))
            cw, ch = max(8, cx2 - cx1), max(8, cy2 - cy1)

            crop = Image.fromarray(img_rgb[cy1:cy2, cx1:cx2]).resize((224, 224), Image.BILINEAR)
            t_img = TF.normalize(TF.to_tensor(crop), MEAN, STD).unsqueeze(0)

            with torch.no_grad():
                if self.geom_variant == "v1":
                    c_p, v_p, _ = self.geom(t_img)
                    unc_sigma = float(1.0 - v_p.mean().item())
                else:
                    out = self.geom(t_img)
                    c_p, v_p = out["coords"], out["vis_prob"]
                    unc_sigma = float(torch.exp(0.5 * out["log_var"]).mean().item())

            c_np = c_p[0].numpy()
            vis_np = v_p[0].numpy()
            corners_px = np.stack([c_np[:, 0] * cw + cx1, c_np[:, 1] * ch + cy1], axis=-1)
            corners_px = self._stabilize_temporal_identity(corners_px)

            topo_ok, topo_reason = validate_cuboid_2d(corners_px)
            vis_mean = float(vis_np.mean())
            accepted = topo_ok and (vis_mean >= self.min_vis_mean) and (unc_sigma <= self.max_uncertainty)

            # Scale-honest metric dimensioning: NEVER fabricate metric scale when unavailable
            dimensions_cm = None
            scale_available = False
            if accepted and K is not None and metric_depth_m is not None and metric_depth_m > 0.1:
                fx = float(K[0, 0])
                fy = float(K[1, 1])
                raw_lens_m = []
                for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
                    l_vals = []
                    for a, b in pairs:
                        dx_m = ((corners_px[b, 0] - corners_px[a, 0]) / fx) * metric_depth_m
                        dy_m = ((corners_px[b, 1] - corners_px[a, 1]) / fy) * metric_depth_m
                        l_vals.append(float(np.hypot(dx_m, dy_m)))
                    raw_lens_m.append(float(np.mean(l_vals)))
                dimensions_cm = [round(x * 100.0, 2) for x in sorted(raw_lens_m, reverse=True)]
                scale_available = True

            outputs.append({
                "bbox_xyxy": [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
                "yolo_conf": round(float(yconf), 4),
                "corners_px": corners_px.round(2).tolist(),
                "edges_12": ALL_12_EDGES,
                "vis_prob": vis_np.round(3).tolist(),
                "vis_mean": round(vis_mean, 4),
                "uncertainty_sigma": round(unc_sigma, 4),
                "topology_valid": topo_ok,
                "topology_reason": topo_reason,
                "accepted": accepted,
                "scale_available": scale_available,
                "dimensions_cm_L_W_H": dimensions_cm,
            })
        return outputs
