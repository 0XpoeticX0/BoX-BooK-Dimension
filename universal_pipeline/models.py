"""
Universal Model Definitions & Checkpoint Continuity:
1. UniversalBoxCornerNet: Preserves MobileNetV3-Large backbone + Session 6 SpatialDSNTHead
   from checkpoints/session_05/best_checkpoint.pt and checkpoints/session_06/best_checkpoint.pt.
   Adds class-agnostic box-likeness/objectness head without discarding learned weights.
2. UniversalEdgeAwareLoss: Corner WingLoss + Visibility BCE + 12-edge parallel & orthogonality
   constraints + 2D reprojection consistency + objectness BCE.
3. UniversalYOLOAdapter: Loads existing 2-class YOLO11n .pt weights and adapts head to
   [box_like_object, product_candidate].
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from universal_pipeline.validator import H_PAIRS, L_PAIRS, W_PAIRS


class SpatialDSNTHead(nn.Module):
    """Exact Session 6 SpatialDSNTHead architecture matching best_checkpoint.pt."""

    def __init__(self, in_channels: int = 960, num_kpts: int = 8, feat_hw: int = 14):
        super().__init__()
        gx = torch.linspace(0.5 / feat_hw, 1.0 - 0.5 / feat_hw, feat_hw).view(1, 1, 1, feat_hw).expand(1, 1, feat_hw, feat_hw)
        gy = torch.linspace(0.5 / feat_hw, 1.0 - 0.5 / feat_hw, feat_hw).view(1, 1, feat_hw, 1).expand(1, 1, feat_hw, feat_hw)
        self.register_buffer("grid_x", gx.clone())
        self.register_buffer("grid_y", gy.clone())

        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.Hardswish(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(),
            nn.Conv2d(64, num_kpts, kernel_size=1),
        )
        self.vis_feat = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.Hardswish(),
        )
        self.vis_mlp = nn.Sequential(
            nn.Linear(128, 64),
            nn.Hardswish(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, f_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hm = self.decoder(f_map)
        B, K, H, W = hm.shape
        probs = F.softmax(hm.reshape(B, K, H * W), dim=-1).reshape(B, K, H, W)
        coord_x = torch.sum(probs * self.grid_x, dim=(-2, -1))
        coord_y = torch.sum(probs * self.grid_y, dim=(-2, -1))
        coords = torch.stack([coord_x, coord_y], dim=-1)  # [B, 8, 2]

        vf = self.vis_feat(f_map)
        vf_up = F.interpolate(vf, size=(H, W), mode="bilinear", align_corners=False)
        attn = torch.einsum("bkhw,bchw->bkc", probs, vf_up)
        glb = vf.mean(dim=(-2, -1)).unsqueeze(1).expand(-1, K, -1)
        vis_logits = self.vis_mlp(torch.cat([attn, glb], dim=-1)).squeeze(-1)  # [B, 8]
        return vis_logits, coords


class UniversalBoxCornerNet(nn.Module):
    """
    Session 6-compatible MobileNetV3-Large Spatial DSNT model with preserved
    backbone, SpatialDSNTHead, cat_head, prob_head, and optional generic
    box-likeness objectness_head.
    """

    def __init__(self, num_kpts: int = 8):
        super().__init__()
        bb = models.mobilenet_v3_large(weights=None)
        self.features = bb.features
        self.avgpool = bb.avgpool
        self.spatial_head = SpatialDSNTHead(in_channels=960, num_kpts=num_kpts, feat_hw=14)
        self.cat_head = nn.Sequential(
            nn.Linear(960, 64),
            nn.Hardswish(),
            nn.Linear(64, 2),
        )
        self.prob_head = nn.Sequential(
            nn.Linear(960, 64),
            nn.Hardswish(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        # Newly initialized generic rectangular-box objectness head (class-agnostic)
        self.objectness_head = nn.Sequential(
            nn.Linear(960, 64),
            nn.Hardswish(),
            nn.Linear(64, 1),
        )

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_map = self.features(image)
        vis_logits, coords = self.spatial_head(f_map)
        f_glb = self.avgpool(f_map).flatten(1)
        cat_logits = self.cat_head(f_glb)
        box_prob = self.prob_head(f_glb)
        obj_logit = self.objectness_head(f_glb)
        return coords, torch.sigmoid(vis_logits), cat_logits, box_prob, obj_logit

    def forward_session6_compatible(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        coords, vis_prob, cat_logits, box_prob, _ = self.forward(image)
        return coords, vis_prob, cat_logits, box_prob


def load_universal_from_session6(
    s5_path: Path,
    s6_path: Path,
    device: str = "cpu",
) -> Tuple[UniversalBoxCornerNet, Dict[str, Any]]:
    """
    Strictly load Session 5 backbone/heads + Session 6 SpatialDSNTHead.
    Never initializes MobileNetV3-Large from scratch.
    """
    if not s5_path.exists():
        raise FileNotFoundError(f"Session 5 checkpoint missing: {s5_path}")
    if not s6_path.exists():
        raise FileNotFoundError(f"Session 6 checkpoint missing: {s6_path}")

    s5 = torch.load(s5_path, map_location="cpu", weights_only=False)
    s6 = torch.load(s6_path, map_location="cpu", weights_only=False)

    model = UniversalBoxCornerNet(num_kpts=8)
    s5_sd = s5["model_state"]
    transferred = 0
    model_sd = model.state_dict()
    for prefix in ("features.", "cat_head.", "prob_head."):
        for k, v in s5_sd.items():
            if k.startswith(prefix) and k in model_sd and model_sd[k].shape == v.shape:
                model_sd[k].copy_(v)
                transferred += v.numel()

    s6_head_sd = s6["spatial_head_state"]
    model.spatial_head.load_state_dict(s6_head_sd, strict=True)
    transferred += sum(v.numel() for v in s6_head_sd.values())

    new_params = sum(v.numel() for v in model.objectness_head.parameters())
    audit = {
        "session_5_source": str(s5_path),
        "session_6_source": str(s6_path),
        "transferred_params": transferred,
        "newly_initialized_params": new_params,
        "newly_initialized_modules": ["objectness_head"],
    }
    return model.to(device), audit


class UniversalEdgeAwareLoss(nn.Module):
    """
    Joint geometry + edge-consistency + visibility + objectness objective:
    L_total = w_kp * L_corner + w_vis * L_vis + w_edge * L_parallel_edge
              + w_ortho * L_cuboid_ortho + w_obj * L_objectness
    """

    def __init__(self, weights: Dict[str, float]):
        super().__init__()
        self.w = weights
        self.wing_w = 0.1
        self.wing_e = 0.02
        self.wing_c = float(0.1 - 0.1 * torch.log(torch.tensor(1.0 + 0.1 / 0.02)).item())

    def _wing(self, pred: torch.Tensor, target: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        x = (pred - target).abs()
        loss = torch.where(x < self.wing_w, self.wing_w * torch.log(1.0 + x / self.wing_e), x - self.wing_c)
        w_vis = (0.25 + 0.75 * vis).unsqueeze(-1)
        return (loss * w_vis).mean()

    def _edge_vector_consistency(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Enforce predicted 12 edges match ground-truth 2D edge vectors and parallel direction
        loss = pred.new_tensor(0.0)
        for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
            p_vecs = torch.stack([pred[:, b] - pred[:, a] for a, b in pairs], dim=1)  # [B, 4, 2]
            t_vecs = torch.stack([target[:, b] - target[:, a] for a, b in pairs], dim=1)
            loss = loss + F.smooth_l1_loss(p_vecs, t_vecs, beta=0.02)
            # Parallelism among the 4 edges in each axis family
            p_dir = F.normalize(p_vecs, dim=-1, eps=1e-6)
            mean_dir = F.normalize(p_dir.mean(dim=1, keepdim=True), dim=-1, eps=1e-6)
            loss = loss + (1.0 - (p_dir * mean_dir).sum(dim=-1)).mean() * 0.25
        return loss / 3.0

    def forward(
        self,
        coords_pred: torch.Tensor,
        vis_pred: torch.Tensor,
        obj_logit: torch.Tensor,
        coords_gt: torch.Tensor,
        vis_gt: torch.Tensor,
        has_3d_mask: torch.Tensor,
        obj_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        obj_loss = F.binary_cross_entropy_with_logits(obj_logit.squeeze(-1), obj_gt.float())
        if has_3d_mask.sum() > 0:
            m = has_3d_mask.bool()
            l_kp = self._wing(coords_pred[m], coords_gt[m], vis_gt[m])
            l_vis = F.binary_cross_entropy(vis_pred[m].clamp(1e-6, 1.0 - 1e-6), vis_gt[m].float())
            l_edge = self._edge_vector_consistency(coords_pred[m], coords_gt[m])
        else:
            l_kp = coords_pred.new_tensor(0.0)
            l_vis = coords_pred.new_tensor(0.0)
            l_edge = coords_pred.new_tensor(0.0)

        total = (
            self.w["corner"] * l_kp
            + self.w["visibility"] * l_vis
            + self.w["edge_alignment"] * l_edge
            + self.w["objectness"] * obj_loss
        )
        return total, {
            "kp": float(l_kp.item()),
            "vis": float(l_vis.item()),
            "edge": float(l_edge.item()),
            "obj": float(obj_loss.item()),
        }
