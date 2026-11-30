"""
V3 Shared-Backbone Multi-Task Architecture & Missing-Label Masked Losses:
  Shared MobileNetV3-Large Multi-Scale FPN (56x56 C=128 + 7x7 C=960) with
  task-decoupled adapters to prevent negative transfer across 2D-only and 3D tasks:
    1. det_head: 5-class 2D role classification + 2D bbox refinement (has_2d_box)
    2. corner_head: 56x56 8-corner heatmaps + subpixel offset + vis + log_var (has_2d_corners)
    3. edge_head: Direct 12-edge boundary map + 12-edge vectors/orientation (has_2d_edges)
    4. seg_head: Real-mask object segmentation + visible-face boundary (has_seg_mask)
    5. cuboid_head: Geometry-constrained 3D cuboid reconstruction (has_3d_cuboid)
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from universal_pipeline.class_agnostic_model import CUBOID_SYMMETRY_PERMS
from universal_pipeline.v2_cuboid_model import (
    ConstrainedCuboidHead,
    HighResCornerHead,
    MultiScaleFPNBackbone,
)
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS

DETECTOR_ROLES = {
    "parcel_positive": 0,
    "retail_product": 1,
    "book_object": 2,
    "laptop_object": 3,
    "hard_negative": 4,
}


class V3MultiTaskNet(nn.Module):
    """Shared-backbone, task-decoupled multi-task 2D+3D cuboid architecture."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = MultiScaleFPNBackbone(pretrained=pretrained)

        # Task-decoupled adapter convs to prevent negative transfer between 2D & 3D tasks
        self.det_adapter = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(960, 128),
            nn.Hardswish(),
        )
        self.det_cls = nn.Linear(128, len(DETECTOR_ROLES))
        self.det_box = nn.Linear(128, 4)  # normalized crop-space [cx, cy, w, h]

        self.geom_adapter = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.Hardswish(),
        )
        self.corner_head = HighResCornerHead(in_ch=128, num_kpts=8, feat_hw=56)

        # Direct 12-edge detection & orientation head
        self.edge_map_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        # Real-mask segmentation head (trained strictly on samples with genuine masks)
        self.seg_head = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

        # Geometry-constrained 3D cuboid reconstruction head (has_3d_cuboid only)
        self.cuboid_head = ConstrainedCuboidHead(global_ch=960, f56_ch=128)

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        f56, c32 = self.backbone(image)

        det_f = self.det_adapter(c32)
        det_logits = self.det_cls(det_f)
        det_box = torch.sigmoid(self.det_box(det_f))

        gf56 = self.geom_adapter(f56)
        coords_2d, vis_logits, log_var, corner_hm = self.corner_head(gf56)
        edge_map_logits = self.edge_map_head(gf56)
        seg_logits = self.seg_head(gf56)
        cub = self.cuboid_head(gf56, c32)

        return {
            "det_logits": det_logits,
            "det_box": det_box,
            "coords_2d": coords_2d,
            "vis_logits": vis_logits,
            "vis_prob": torch.sigmoid(vis_logits),
            "log_var": log_var,
            "corner_hm": corner_hm,
            "edge_map_logits": edge_map_logits,
            "seg_logits": seg_logits,
            "coords_3d_proj": cub["coords"],
            "R": cub["R"],
            "half_dims_norm": cub["half_dims_norm"],
            "pts3_norm": cub["pts3_norm"],
        }


class V3MultiTaskLoss(nn.Module):
    """
    Strict missing-label masked multi-task loss:
      Each sample contributes ONLY to heads where its genuine GT mask flag is True.
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        super().__init__()
        self.w = weights or {
            "det_cls": 1.0,
            "det_box": 2.0,
            "kp_2d": 8.0,
            "nll_2d": 0.4,
            "hm_2d": 1.0,
            "vis": 0.5,
            "edge_2d": 2.0,
            "edge_map": 0.5,
            "seg_mask": 1.0,
            "cuboid_3d": 8.0,
            "ortho": 0.5,
        }
        self.wing_w = 0.1
        self.wing_e = 0.02
        self.wing_c = float(0.1 - 0.1 * torch.log(torch.tensor(1.0 + 0.1 / 0.02)).item())
        self.register_buffer("perms", CUBOID_SYMMETRY_PERMS)

    def match_gt_symmetry(self, pred: torch.Tensor, gt: torch.Tensor, vis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            B = pred.shape[0]
            gt_all = gt[:, self.perms, :]
            vis_all = vis[:, self.perms]
            cost = ((pred.unsqueeze(1) - gt_all).norm(dim=-1) * (0.25 + 0.75 * vis_all)).mean(dim=-1)
            idx = cost.argmin(dim=1)
            b = torch.arange(B, device=pred.device)
            return gt_all[b, idx], vis_all[b, idx]

    def _wing(self, pred: torch.Tensor, target: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        x = (pred - target).abs()
        loss = torch.where(x < self.wing_w, self.wing_w * torch.log(1.0 + x / self.wing_e), x - self.wing_c)
        return (loss * (0.25 + 0.75 * vis).unsqueeze(-1)).mean()

    def _edge_vec_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_tensor(0.0)
        for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
            pv = torch.stack([pred[:, b] - pred[:, a] for a, b in pairs], dim=1)
            tv = torch.stack([target[:, b] - target[:, a] for a, b in pairs], dim=1)
            loss = loss + F.smooth_l1_loss(pv, tv, beta=0.02)
        return loss / 3.0

    def _hm_kl(self, logits: torch.Tensor, coords: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        B, K, H, W = logits.shape
        gx = torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, device=logits.device).view(1, 1, 1, W)
        gy = torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=logits.device).view(1, 1, H, 1)
        sigma = 2.0 / float(H)
        t = torch.exp(-((gx - coords[:, :, 0].view(B, K, 1, 1)) ** 2 + (gy - coords[:, :, 1].view(B, K, 1, 1)) ** 2) / (2 * sigma * sigma))
        t = t / t.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        kl = -(t.reshape(B, K, H * W) * F.log_softmax(logits.reshape(B, K, H * W), dim=-1)).sum(dim=-1)
        return (kl * vis).sum() / vis.sum().clamp(min=1.0)

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        total = out["det_logits"].new_tensor(0.0)
        parts: Dict[str, float] = {}

        # 1. 2D Detection & Localization (masked to has_2d_box)
        m2d = batch["has_2d_box"].bool()
        if m2d.any():
            l_cls = F.cross_entropy(out["det_logits"][m2d], batch["det_role"][m2d].long())
            pos = m2d & (batch["det_role"] != DETECTOR_ROLES["hard_negative"])
            l_box = F.smooth_l1_loss(out["det_box"][pos], batch["det_box_gt"][pos], beta=0.05) if pos.any() else total.new_tensor(0.0)
            total = total + self.w["det_cls"] * l_cls + self.w["det_box"] * l_box
            parts["det_cls"] = round(float(l_cls.item()), 4)
            parts["det_box"] = round(float(l_box.item()), 4)

        # 2. 2D Corners & Uncertainty (masked to has_2d_corners)
        mc = batch["has_2d_corners"].bool()
        if mc.any():
            c2 = out["coords_2d"][mc]
            m_coords, m_vis = self.match_gt_symmetry(c2, batch["coords"][mc], batch["vis"][mc])
            l_kp = self._wing(c2, m_coords, m_vis)
            lv = out["log_var"][mc]
            l_nll = (0.5 * torch.exp(-lv) * ((c2 - m_coords) ** 2).sum(dim=-1) + 0.5 * lv).mean()
            l_hm = self._hm_kl(out["corner_hm"][mc], m_coords, m_vis)
            l_vis = F.binary_cross_entropy_with_logits(out["vis_logits"][mc], m_vis)
            total = total + self.w["kp_2d"] * l_kp + self.w["nll_2d"] * l_nll + self.w["hm_2d"] * l_hm + self.w["vis"] * l_vis
            parts["kp_2d"] = round(float(l_kp.item()), 4)
            parts["nll_2d"] = round(float(l_nll.item()), 4)
            parts["hm_2d"] = round(float(l_hm.item()), 4)

        # 3. 2D Edges (masked to has_2d_edges)
        me = batch["has_2d_edges"].bool()
        if me.any():
            c2e = out["coords_2d"][me]
            m_ce, _ = self.match_gt_symmetry(c2e, batch["coords"][me], batch["vis"][me])
            l_e2 = self._edge_vec_loss(c2e, m_ce)
            l_em = F.binary_cross_entropy_with_logits(out["edge_map_logits"][me].squeeze(1), batch["edge_map_gt"][me])
            total = total + self.w["edge_2d"] * l_e2 + self.w["edge_map"] * l_em
            parts["edge_2d"] = round(float(l_e2.item()), 4)

        # 4. Real-Mask Segmentation (masked strictly to has_seg_mask)
        ms = batch["has_seg_mask"].bool()
        if ms.any():
            l_seg = F.binary_cross_entropy_with_logits(out["seg_logits"][ms].squeeze(1), batch["seg_mask_gt"][ms])
            total = total + self.w["seg_mask"] * l_seg
            parts["seg_mask"] = round(float(l_seg.item()), 4)

        # 5. Geometry-Constrained 3D Cuboid (masked strictly to has_3d_cuboid)
        m3 = batch["has_3d_cuboid"].bool()
        if m3.any():
            c3p = out["coords_3d_proj"][m3]
            m_c3, m_v3 = self.match_gt_symmetry(c3p, batch["coords"][m3], batch["vis"][m3])
            l_c3 = self._wing(c3p, m_c3, m_v3) + 0.3 * self._edge_vec_loss(c3p, m_c3)
            R = out["R"][m3]
            eye = torch.eye(3, device=R.device).unsqueeze(0)
            l_ortho = ((torch.bmm(R.transpose(1, 2), R) - eye) ** 2).mean()
            total = total + self.w["cuboid_3d"] * l_c3 + self.w["ortho"] * l_ortho
            parts["cuboid_3d"] = round(float(l_c3.item()), 4)

        return total, parts
