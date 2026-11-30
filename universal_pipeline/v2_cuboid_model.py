"""
Class-Agnostic 3D Parcel Geometry V2 Architecture & Multi-Task Losses:
  Supports three clean ablation variants on top of MobileNetV3-Large Multi-Scale FPN:
    1. 'highres_corner': 56x56 corner heatmaps + subpixel offset + uncertainty + vis.
    2. 'constrained_cuboid': Geometry-constrained 3D cuboid parameterization
       (6D SO(3) rotation + positive extents + perspective projection -> 100% valid topology).
    3. 'full_multitask': High-res 56x56 corners + auxiliary segmentation/edge boundary head
       + geometry-constrained 3D cuboid reconstruction + calibrated uncertainty.

  Does NOT modify V1 models or baseline checkpoints.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from universal_pipeline.class_agnostic_model import CUBOID_SYMMETRY_PERMS
from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS


def _sixd_to_rotmat(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation [B, 6] to orthonormal R in SO(3) [B, 3, 3]."""
    a1 = d6[:, :3]
    a2 = d6[:, 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1, eps=1e-6)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # [B, 3, 3]


def _canonical_unit_signs(device: torch.device) -> torch.Tensor:
    """[8, 3] signs matching canonical vertex ordering (bit2=L, bit1=W, bit0=H)."""
    return torch.tensor(
        [[1.0 if (v & 4) else -1.0, 1.0 if (v & 2) else -1.0, 1.0 if (v & 1) else -1.0] for v in range(8)],
        dtype=torch.float32,
        device=device,
    )


class MultiScaleFPNBackbone(nn.Module):
    """
    MobileNetV3-Large multi-scale FPN fusing stride-4 (56x56), stride-8 (28x28),
    stride-16 (14x14), and stride-32 (7x7) into a 56x56 feature map (C=128)
    plus the 7x7 global feature map (C=960).
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        bb = models.mobilenet_v3_large(weights=weights)
        self.features = bb.features
        # MobileNetV3-Large feature indices:
        # idx 3 -> 56x56 (24 ch), idx 6 -> 28x28 (40 ch), idx 12 -> 14x14 (112 ch), idx 16 -> 7x7 (960 ch)
        self.lat4 = nn.Conv2d(24, 128, kernel_size=1, bias=False)
        self.lat8 = nn.Conv2d(40, 128, kernel_size=1, bias=False)
        self.lat16 = nn.Conv2d(112, 128, kernel_size=1, bias=False)
        self.lat32 = nn.Conv2d(960, 128, kernel_size=1, bias=False)
        self.fuse = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.Hardswish(),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        c4 = c8 = c16 = None
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 3:
                c4 = x
            elif i == 6:
                c8 = x
            elif i == 12:
                c16 = x
        c32 = x  # [B, 960, 7, 7]

        p32 = self.lat32(c32)
        p16 = self.lat16(c16) + F.interpolate(p32, size=c16.shape[-2:], mode="bilinear", align_corners=False)
        p8 = self.lat8(c8) + F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False)
        p4 = self.lat4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        f56 = self.fuse(p4)  # [B, 128, 56, 56]
        return f56, c32


class HighResCornerHead(nn.Module):
    """56x56 corner heatmap + subpixel offset + visibility + log-uncertainty."""

    def __init__(self, in_ch: int = 128, num_kpts: int = 8, feat_hw: int = 56):
        super().__init__()
        gx = torch.linspace(0.5 / feat_hw, 1.0 - 0.5 / feat_hw, feat_hw).view(1, 1, 1, feat_hw).expand(1, 1, feat_hw, feat_hw)
        gy = torch.linspace(0.5 / feat_hw, 1.0 - 0.5 / feat_hw, feat_hw).view(1, 1, feat_hw, 1).expand(1, 1, feat_hw, feat_hw)
        self.register_buffer("grid_x", gx.clone())
        self.register_buffer("grid_y", gy.clone())

        self.hm_conv = nn.Sequential(
            nn.Conv2d(in_ch, 96, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.Hardswish(),
            nn.Conv2d(96, num_kpts, kernel_size=1),
        )
        self.kpt_mlp = nn.Sequential(
            nn.Linear(in_ch * 2, 96),
            nn.Hardswish(),
        )
        self.offset_out = nn.Linear(96, 2)
        self.vis_out = nn.Linear(96, 1)
        self.logvar_out = nn.Linear(96, 1)
        nn.init.zeros_(self.offset_out.weight)
        nn.init.zeros_(self.offset_out.bias)

    def forward(self, f56: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hm = self.hm_conv(f56)  # [B, 8, 56, 56]
        B, K, H, W = hm.shape
        probs = F.softmax(hm.reshape(B, K, H * W), dim=-1).reshape(B, K, H, W)
        cx = (probs * self.grid_x).sum(dim=(-2, -1))
        cy = (probs * self.grid_y).sum(dim=(-2, -1))
        base = torch.stack([cx, cy], dim=-1)

        attn = torch.einsum("bkhw,bchw->bkc", probs, f56)
        glb = f56.mean(dim=(-2, -1)).unsqueeze(1).expand(-1, K, -1)
        feat = self.kpt_mlp(torch.cat([attn, glb], dim=-1))
        coords = base + self.offset_out(feat)
        vis_logits = self.vis_out(feat).squeeze(-1)
        log_var = self.logvar_out(feat).squeeze(-1).clamp(-6.0, 4.0)
        return coords, vis_logits, log_var, hm


class ConstrainedCuboidHead(nn.Module):
    """
    Predicts a valid 3D cuboid parameterization in scale-normalized camera space:
      - 2D crop center (cx, cy), depth z > 0.5
      - 6D rotation -> R in SO(3) (3 orthogonal axes)
      - Positive half-extents (l, w, h) > 0
    Projects 8 canonical vertices through a pinhole crop camera -> 100% valid topology.
    """

    def __init__(self, global_ch: int = 960, f56_ch: int = 128, focal_norm: float = 1.6):
        super().__init__()
        self.focal_norm = focal_norm
        self.pool56 = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(global_ch + f56_ch, 256),
            nn.Hardswish(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.Hardswish(),
        )
        # 2 (center) + 1 (z) + 6 (rot6d) + 3 (half-extents) = 12 params
        self.param_out = nn.Linear(128, 12)
        self.vis_out = nn.Linear(128, 8)
        self.logvar_out = nn.Linear(128, 8)
        self.obj_out = nn.Linear(128, 1)

    def forward(
        self,
        f56: torch.Tensor,
        c32: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        g32 = c32.mean(dim=(-2, -1))
        g56 = self.pool56(f56).flatten(1)
        feat = self.mlp(torch.cat([g32, g56], dim=-1))
        raw = self.param_out(feat)

        center_uv = torch.sigmoid(raw[:, 0:2]) * 1.4 - 0.2  # [-0.2, 1.2]
        z_c = F.softplus(raw[:, 2:3]) + 0.8  # > 0.8
        R = _sixd_to_rotmat(raw[:, 3:9])  # [B, 3, 3]
        half_dims = F.softplus(raw[:, 9:12]) * 0.25 + 0.02  # [B, 3] > 0.02

        signs = _canonical_unit_signs(f56.device).unsqueeze(0)  # [1, 8, 3]
        local_verts = signs * half_dims.unsqueeze(1)  # [B, 8, 3]
        rot_verts = torch.bmm(local_verts, R.transpose(1, 2))  # [B, 8, 3]

        tx = (center_uv[:, 0:1] - 0.5) * z_c / self.focal_norm
        ty = (center_uv[:, 1:2] - 0.5) * z_c / self.focal_norm
        t_cam = torch.cat([tx, ty, z_c], dim=-1).unsqueeze(1)  # [B, 1, 3]
        pts3 = rot_verts + t_cam  # [B, 8, 3]

        z_safe = pts3[:, :, 2:3].clamp(min=0.1)
        u = self.focal_norm * (pts3[:, :, 0:1] / z_safe) + 0.5
        v = self.focal_norm * (pts3[:, :, 1:2] / z_safe) + 0.5
        coords = torch.cat([u, v], dim=-1)  # [B, 8, 2]

        return {
            "coords": coords,
            "pts3_norm": pts3,
            "R": R,
            "half_dims_norm": half_dims,
            "vis_logits": self.vis_out(feat),
            "log_var": self.logvar_out(feat).clamp(-6.0, 4.0),
            "obj_logit": self.obj_out(feat),
        }


class V2GeometryNet(nn.Module):
    """Unified V2 container supporting 'highres_corner', 'constrained_cuboid', and 'full_multitask'."""

    def __init__(self, variant: str = "full_multitask", pretrained: bool = True):
        super().__init__()
        assert variant in ("highres_corner", "constrained_cuboid", "full_multitask")
        self.variant = variant
        self.backbone = MultiScaleFPNBackbone(pretrained=pretrained)

        if variant in ("highres_corner", "full_multitask"):
            self.corner_head = HighResCornerHead(in_ch=128, num_kpts=8, feat_hw=56)
        if variant in ("constrained_cuboid", "full_multitask"):
            self.cuboid_head = ConstrainedCuboidHead(global_ch=960, f56_ch=128)
        if variant == "highres_corner":
            self.obj_head = nn.Linear(960, 1)
        if variant == "full_multitask":
            # Auxiliary 56x56 segmentation mask (ch 0) + visible-edge boundary map (ch 1)
            self.aux_seg_edge = nn.Sequential(
                nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.Hardswish(),
                nn.Conv2d(64, 2, kernel_size=1),
            )

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        f56, c32 = self.backbone(image)
        out: Dict[str, torch.Tensor] = {}

        if self.variant == "highres_corner":
            coords, vis_logits, log_var, hm = self.corner_head(f56)
            obj_logit = self.obj_head(c32.mean(dim=(-2, -1)))
            out.update({
                "coords": coords,
                "vis_logits": vis_logits,
                "vis_prob": torch.sigmoid(vis_logits),
                "log_var": log_var,
                "corner_hm": hm,
                "obj_logit": obj_logit,
            })
        elif self.variant == "constrained_cuboid":
            cub = self.cuboid_head(f56, c32)
            cub["vis_prob"] = torch.sigmoid(cub["vis_logits"])
            out.update(cub)
        else:
            coords_hr, vis_hr, logvar_hr, hm = self.corner_head(f56)
            cub = self.cuboid_head(f56, c32)
            seg_edge = self.aux_seg_edge(f56)
            out.update({
                "coords": cub["coords"],  # Guaranteed 100% valid topology output
                "coords_highres": coords_hr,
                "vis_logits": 0.5 * (cub["vis_logits"] + vis_hr),
                "vis_prob": torch.sigmoid(0.5 * (cub["vis_logits"] + vis_hr)),
                "log_var": 0.5 * (cub["log_var"] + logvar_hr),
                "corner_hm": hm,
                "seg_edge_logits": seg_edge,
                "R": cub["R"],
                "half_dims_norm": cub["half_dims_norm"],
                "pts3_norm": cub["pts3_norm"],
                "obj_logit": cub["obj_logit"],
            })
        return out


class V2MultiTaskLoss(nn.Module):
    """
    Non-redundant V2 geometry loss:
      - Symmetry-aware 24-SO(3) assignment
      - Wing subpixel coordinate loss + Gaussian NLL uncertainty calibration
      - Visibility BCE + Objectness BCE
      - 12-edge vector consistency + opposite-edge parallelism
      - SO(3) orthogonality check (for constrained cuboid R)
      - 56x56 corner heatmap KL + auxiliary seg/edge BCE when enabled
    """

    def __init__(self, weights: Optional[Dict[str, float]] = None):
        super().__init__()
        self.w = weights or {
            "kp": 10.0,
            "nll": 0.5,
            "edge": 2.5,
            "hm": 1.0,
            "vis": 0.5,
            "obj": 0.5,
            "ortho": 0.5,
            "aux_seg": 0.5,
        }
        self.wing_w = 0.1
        self.wing_e = 0.02
        self.wing_c = float(0.1 - 0.1 * torch.log(torch.tensor(1.0 + 0.1 / 0.02)).item())
        self.register_buffer("perms", CUBOID_SYMMETRY_PERMS)

    def match_gt_symmetry(
        self,
        coords_pred: torch.Tensor,
        coords_gt: torch.Tensor,
        vis_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            B = coords_pred.shape[0]
            gt_all = coords_gt[:, self.perms, :]
            vis_all = vis_gt[:, self.perms]
            diff = (coords_pred.unsqueeze(1) - gt_all).norm(dim=-1)
            kp_cost = (diff * (0.25 + 0.75 * vis_all)).mean(dim=-1)
            best_idx = kp_cost.argmin(dim=1)
            b_idx = torch.arange(B, device=coords_pred.device)
            return gt_all[b_idx, best_idx], vis_all[b_idx, best_idx]

    def _wing(self, pred: torch.Tensor, target: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        x = (pred - target).abs()
        loss = torch.where(x < self.wing_w, self.wing_w * torch.log(1.0 + x / self.wing_e), x - self.wing_c)
        return (loss * (0.25 + 0.75 * vis).unsqueeze(-1)).mean()

    def _edge_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_tensor(0.0)
        for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
            p_vecs = torch.stack([pred[:, b] - pred[:, a] for a, b in pairs], dim=1)
            t_vecs = torch.stack([target[:, b] - target[:, a] for a, b in pairs], dim=1)
            loss = loss + F.smooth_l1_loss(p_vecs, t_vecs, beta=0.02)
            # Opposite-edge parallelism within each axis family
            p_dir = F.normalize(p_vecs, dim=-1, eps=1e-6)
            mean_dir = F.normalize(p_dir.mean(dim=1, keepdim=True), dim=-1, eps=1e-6)
            loss = loss + (1.0 - (p_dir * mean_dir).sum(dim=-1)).mean() * 0.25
        return loss / 3.0

    def _heatmap_loss(self, hm_logits: torch.Tensor, m_coords: torch.Tensor, m_vis: torch.Tensor) -> torch.Tensor:
        B, K, H, W = hm_logits.shape
        gx = torch.linspace(0.5 / W, 1.0 - 0.5 / W, W, device=hm_logits.device).view(1, 1, 1, W)
        gy = torch.linspace(0.5 / H, 1.0 - 0.5 / H, H, device=hm_logits.device).view(1, 1, H, 1)
        sigma = 2.0 / float(H)
        dx = gx - m_coords[:, :, 0].view(B, K, 1, 1)
        dy = gy - m_coords[:, :, 1].view(B, K, 1, 1)
        target = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))
        target = target / target.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        log_p = F.log_softmax(hm_logits.reshape(B, K, H * W), dim=-1)
        kl = -(target.reshape(B, K, H * W) * log_p).sum(dim=-1)
        return (kl * m_vis).sum() / m_vis.sum().clamp(min=1.0)

    def forward(
        self,
        out: Dict[str, torch.Tensor],
        coords_gt: torch.Tensor,
        vis_gt: torch.Tensor,
        has_3d_mask: torch.Tensor,
        obj_gt: torch.Tensor,
        aux_targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        obj_loss = F.binary_cross_entropy_with_logits(out["obj_logit"].squeeze(-1), obj_gt.float())
        m = has_3d_mask.bool()
        if m.sum() == 0:
            total = float(self.w["obj"]) * obj_loss
            return total, {"obj": float(obj_loss.item())}

        coords = out["coords"][m]
        m_coords, m_vis = self.match_gt_symmetry(coords, coords_gt[m], vis_gt[m])

        l_kp = self._wing(coords, m_coords, m_vis)
        if "coords_highres" in out:
            l_kp = l_kp + 0.5 * self._wing(out["coords_highres"][m], m_coords, m_vis)

        sq_err = ((coords - m_coords) ** 2).sum(dim=-1)
        lv = out["log_var"][m]
        l_nll = (0.5 * torch.exp(-lv) * sq_err + 0.5 * lv).mean()

        l_edge = self._edge_loss(coords, m_coords)
        l_vis = F.binary_cross_entropy_with_logits(out["vis_logits"][m], m_vis)

        l_hm = coords.new_tensor(0.0)
        if "corner_hm" in out:
            l_hm = self._heatmap_loss(out["corner_hm"][m], m_coords, m_vis)

        l_ortho = coords.new_tensor(0.0)
        if "R" in out:
            R = out["R"][m]
            eye = torch.eye(3, device=R.device).unsqueeze(0)
            l_ortho = ((torch.bmm(R.transpose(1, 2), R) - eye) ** 2).mean()

        l_aux = coords.new_tensor(0.0)
        if "seg_edge_logits" in out and aux_targets is not None:
            l_aux = F.binary_cross_entropy_with_logits(out["seg_edge_logits"][m], aux_targets[m])

        total = (
            float(self.w["kp"]) * l_kp
            + float(self.w["nll"]) * l_nll
            + float(self.w["edge"]) * l_edge
            + float(self.w["hm"]) * l_hm
            + float(self.w["vis"]) * l_vis
            + float(self.w["obj"]) * obj_loss
            + float(self.w["ortho"]) * l_ortho
            + float(self.w["aux_seg"]) * l_aux
        )
        return total, {
            "kp": round(float(l_kp.item()), 4),
            "nll": round(float(l_nll.item()), 4),
            "edge": round(float(l_edge.item()), 4),
            "hm": round(float(l_hm.item()), 4),
            "vis": round(float(l_vis.item()), 4),
            "obj": round(float(obj_loss.item()), 4),
            "ortho": round(float(l_ortho.item()), 6),
        }
