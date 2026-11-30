"""
Class-Agnostic Unbounded Cuboid Geometry Model & Symmetry-Aware Topology Loss:
  1. Removes semantic category prediction (cat_head) as a dependency of geometry.
  2. UnboundedSpatialCornerHead: initializes from Session 6 SpatialDSNTHead and adds
     a zero-initialized residual offset MLP so predictions are NOT clamped to [0.0357, 0.9643]
     and can accurately localize corners beyond the crop boundary.
  3. SymmetryAwareCuboidLoss: matches predictions against GT using ONLY the 24 valid
     proper rotational symmetries SO(3) of a cuboid (preserving all 12 edges & 6 faces),
     combined with 12-edge vector/parallelism topology loss and visibility supervision.
"""
from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from universal_pipeline.validator import ALL_12_EDGES, H_PAIRS, L_PAIRS, W_PAIRS

CUBOID_FACES = [
    (0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4),
    (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5),
]


def build_cuboid_symmetry_perms() -> torch.Tensor:
    """
    Generate the 24 proper rotational symmetries SO(3) (det=+1) of the canonical 8-corner cuboid.
    Vertex v in 0..7 has binary coords: b_L = +1 if (v & 4) else -1,
    b_W = +1 if (v & 2) else -1, b_H = +1 if (v & 1) else -1.
    Returns LongTensor of shape [24, 8].
    """
    verts = np.array([
        [1 if (v & 4) else -1, 1 if (v & 2) else -1, 1 if (v & 1) else -1]
        for v in range(8)
    ], dtype=np.int32)
    coord_to_idx = {tuple(verts[v]): v for v in range(8)}
    edge_set = {tuple(sorted(e)) for e in ALL_12_EDGES}

    perms: List[List[int]] = []
    for axis_perm in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([-1, 1], repeat=3):
            R = np.zeros((3, 3), dtype=np.int32)
            for row, col in enumerate(axis_perm):
                R[row, col] = signs[row]
            if round(float(np.linalg.det(R))) != 1:
                continue
            p = [coord_to_idx[tuple((R @ verts[v]).tolist())] for v in range(8)]
            # Verify every edge maps to a valid cuboid edge
            mapped_edges = {tuple(sorted((p[a], p[b]))) for a, b in ALL_12_EDGES}
            assert mapped_edges == edge_set, f"Invalid cuboid permutation: {p}"
            perms.append(p)
    assert len(perms) == 24, f"Expected 24 proper cuboid rotations, got {len(perms)}"
    return torch.tensor(perms, dtype=torch.long)


CUBOID_SYMMETRY_PERMS = build_cuboid_symmetry_perms()


class UnboundedSpatialCornerHead(nn.Module):
    """
    Session 6 SpatialDSNTHead + unbounded residual offset MLP so predicted corners
    can extend outside [0.0357, 0.9643] and outside [0, 1] crop boundaries.
    """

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
        # Unbounded residual offset head (zero-initialized final layer for smooth Session 6 transfer)
        self.offset_mlp = nn.Sequential(
            nn.Linear(128, 64),
            nn.Hardswish(),
            nn.Linear(64, 2),
        )
        nn.init.zeros_(self.offset_mlp[-1].weight)
        nn.init.zeros_(self.offset_mlp[-1].bias)

    def forward(self, f_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hm = self.decoder(f_map)
        B, K, H, W = hm.shape
        probs = F.softmax(hm.reshape(B, K, H * W), dim=-1).reshape(B, K, H, W)
        coord_x = torch.sum(probs * self.grid_x, dim=(-2, -1))
        coord_y = torch.sum(probs * self.grid_y, dim=(-2, -1))
        base_coords = torch.stack([coord_x, coord_y], dim=-1)  # [B, 8, 2]

        vf = self.vis_feat(f_map)
        vf_up = F.interpolate(vf, size=(H, W), mode="bilinear", align_corners=False)
        attn = torch.einsum("bkhw,bchw->bkc", probs, vf_up)
        glb = vf.mean(dim=(-2, -1)).unsqueeze(1).expand(-1, K, -1)
        joint_feat = torch.cat([attn, glb], dim=-1)

        vis_logits = self.vis_mlp(joint_feat).squeeze(-1)  # [B, 8]
        offsets = self.offset_mlp(joint_feat)  # [B, 8, 2], unbounded
        coords = base_coords + offsets
        return vis_logits, coords


class ClassAgnosticBoxCornerNet(nn.Module):
    """Class-agnostic 8-corner cuboid geometry network (no semantic cat_head in forward)."""

    def __init__(self, num_kpts: int = 8):
        super().__init__()
        bb = models.mobilenet_v3_large(weights=None)
        self.features = bb.features
        self.avgpool = bb.avgpool
        self.spatial_head = UnboundedSpatialCornerHead(in_channels=960, num_kpts=num_kpts, feat_hw=14)
        self.objectness_head = nn.Sequential(
            nn.Linear(960, 64),
            nn.Hardswish(),
            nn.Linear(64, 1),
        )

    def forward(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f_map = self.features(image)
        vis_logits, coords = self.spatial_head(f_map)
        f_glb = self.avgpool(f_map).flatten(1)
        obj_logit = self.objectness_head(f_glb)
        return coords, torch.sigmoid(vis_logits), obj_logit


def load_class_agnostic_from_session6(
    s5_path: Path,
    s6_path: Path,
    device: str = "cpu",
) -> Tuple[ClassAgnosticBoxCornerNet, Dict[str, Any]]:
    s5 = torch.load(s5_path, map_location="cpu", weights_only=False)
    s6 = torch.load(s6_path, map_location="cpu", weights_only=False)

    model = ClassAgnosticBoxCornerNet(num_kpts=8)
    model_sd = model.state_dict()
    transferred = 0
    for k, v in s5["model_state"].items():
        if k.startswith("features.") and k in model_sd and model_sd[k].shape == v.shape:
            model_sd[k].copy_(v)
            transferred += v.numel()

    s6_sd = s6["spatial_head_state"]
    for k, v in s6_sd.items():
        tk = f"spatial_head.{k}"
        if tk in model_sd and model_sd[tk].shape == v.shape:
            model_sd[tk].copy_(v)
            transferred += v.numel()

    return model.to(device), {
        "session_5_source": str(s5_path),
        "session_6_source": str(s6_path),
        "transferred_params": transferred,
        "cat_head_present": False,
        "unbounded_offset_head": True,
    }


class SymmetryAwareCuboidLoss(nn.Module):
    """
    Symmetry-aware corner WingLoss + 12-edge vector & parallelism topology loss
    + visibility BCE + objectness BCE.
    Matches predicted 8 corners against GT using ONLY the 24 valid SO(3) cuboid permutations.
    """

    def __init__(self, weights: Dict[str, float]):
        super().__init__()
        self.w = weights
        self.wing_w = 0.1
        self.wing_e = 0.02
        self.wing_c = float(0.1 - 0.1 * torch.log(torch.tensor(1.0 + 0.1 / 0.02)).item())
        self.register_buffer("perms", CUBOID_SYMMETRY_PERMS)

    def _wing_per_sample(self, pred: torch.Tensor, target: torch.Tensor, vis: torch.Tensor) -> torch.Tensor:
        x = (pred - target).abs()
        loss = torch.where(x < self.wing_w, self.wing_w * torch.log(1.0 + x / self.wing_e), x - self.wing_c)
        w_vis = (0.25 + 0.75 * vis).unsqueeze(-1)
        return (loss * w_vis).mean(dim=(-2, -1))

    def _edge_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_tensor(0.0)
        for pairs in (L_PAIRS, W_PAIRS, H_PAIRS):
            p_vecs = torch.stack([pred[:, b] - pred[:, a] for a, b in pairs], dim=1)  # [B, 4, 2]
            t_vecs = torch.stack([target[:, b] - target[:, a] for a, b in pairs], dim=1)
            loss = loss + F.smooth_l1_loss(p_vecs, t_vecs, beta=0.02)
            p_dir = F.normalize(p_vecs, dim=-1, eps=1e-6)
            mean_dir = F.normalize(p_dir.mean(dim=1, keepdim=True), dim=-1, eps=1e-6)
            # Penalize non-parallel edges within each axis family (anti-crossing/twist)
            loss = loss + (1.0 - (p_dir * mean_dir).sum(dim=-1)).mean() * 0.35
        return loss / 3.0

    def match_gt_symmetry(
        self,
        coords_pred: torch.Tensor,
        coords_gt: torch.Tensor,
        vis_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Select the best valid SO(3) cuboid permutation of GT per sample (no_grad)."""
        with torch.no_grad():
            B = coords_pred.shape[0]
            # [B, 24, 8, 2]
            gt_all = coords_gt[:, self.perms, :]
            vis_all = vis_gt[:, self.perms]
            diff = (coords_pred.unsqueeze(1) - gt_all).norm(dim=-1)  # [B, 24, 8]
            w_vis = 0.25 + 0.75 * vis_all
            kp_cost = (diff * w_vis).mean(dim=-1)  # [B, 24]
            best_idx = kp_cost.argmin(dim=1)  # [B]
            b_idx = torch.arange(B, device=coords_pred.device)
            matched_coords = gt_all[b_idx, best_idx]
            matched_vis = vis_all[b_idx, best_idx]
        return matched_coords, matched_vis

    def forward(
        self,
        coords_pred: torch.Tensor,
        vis_prob: torch.Tensor,
        obj_logit: torch.Tensor,
        coords_gt: torch.Tensor,
        vis_gt: torch.Tensor,
        has_3d_mask: torch.Tensor,
        obj_gt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        obj_loss = F.binary_cross_entropy_with_logits(obj_logit.squeeze(-1), obj_gt.float())
        if has_3d_mask.sum() > 0:
            m = has_3d_mask.bool()
            m_coords, m_vis = self.match_gt_symmetry(coords_pred[m], coords_gt[m], vis_gt[m])
            l_kp = self._wing_per_sample(coords_pred[m], m_coords, m_vis).mean()
            l_vis = F.binary_cross_entropy(vis_prob[m].clamp(1e-4, 1.0 - 1e-4), m_vis)
            l_edge = self._edge_loss(coords_pred[m], m_coords)
        else:
            l_kp = coords_pred.new_tensor(0.0)
            l_vis = coords_pred.new_tensor(0.0)
            l_edge = coords_pred.new_tensor(0.0)

        total = (
            float(self.w.get("kp", 10.0)) * l_kp
            + float(self.w.get("vis", 0.5)) * l_vis
            + float(self.w.get("edge", 2.0)) * l_edge
            + float(self.w.get("obj", 0.5)) * obj_loss
        )
        return total, {
            "kp": float(l_kp.item()),
            "vis": float(l_vis.item()),
            "edge": float(l_edge.item()),
            "obj": float(obj_loss.item()),
        }
