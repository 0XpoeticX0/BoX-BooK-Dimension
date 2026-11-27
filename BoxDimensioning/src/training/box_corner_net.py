"""
src/training/box_corner_net.py
==============================
BoxCornerNet: Lightweight, high-accuracy deep learning architecture for:
1. Box Objectness & Validation: P(is_box) to reject non-boxes (keyboards, tables, clutter).
2. 2D Bounding Box: [x1, y1, x2, y2] normalized.
3. 8 Projected 3D Corners: 8 x 2 = 16 coordinates normalized to [0, 1].
4. Metric Aspect Dimensions: Relative [L, W, H] ratios.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


class BoxCornerNet(nn.Module):
    """Multi-task neural network for robust box detection and 8-corner localization."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        base = models.mobilenet_v3_small(weights=weights)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        in_dim = 576  # MobileNetV3-Small feature dimension

        # 1. Box Existence Classification Head (is it really a physical box?)
        self.head_cls = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

        # 2. 2D Bounding Box Extent Head: [x1, y1, x2, y2]
        self.head_bbox = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(128, 4),
            nn.Sigmoid(),
        )

        # 3. 8 Projected 3D Corner Vertices: (u0, v0) ... (u7, v7)
        self.head_corners = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.Hardswish(),
            nn.Linear(128, 16),
            nn.Sigmoid(),
        )

        # 4. Normalized Dimension Aspect Ratios: [L_ratio, W_ratio, H_ratio]
        self.head_dims = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.Hardswish(),
            nn.Linear(64, 3),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> dict:
        feat = self.features(x)
        pooled = self.pool(feat).flatten(1)

        is_box_logit = self.head_cls(pooled).squeeze(1)
        bbox = self.head_bbox(pooled)
        corners = self.head_corners(pooled)
        dims = self.head_dims(pooled)

        return {
            "is_box_logit": is_box_logit,
            "is_box_prob": torch.sigmoid(is_box_logit),
            "bbox": bbox,
            "corners": corners,
            "dims": dims,
        }
