"""
conftest.py
===========
Shared pytest fixtures for BoxDimensioning tests.
"""

from __future__ import annotations

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pytest
from src.metrics import box_corners_from_lwh_pose


@pytest.fixture
def synthetic_camera_K() -> np.ndarray:
    """Return 3x3 intrinsic matrix for a typical smartphone camera (e.g. 1920x1080)."""
    fx = 1500.0
    fy = 1500.0
    cx = 960.0
    cy = 540.0
    K = np.array(
        [[fx, 0.0, cx],
         [0.0, fy, cy],
         [0.0, 0.0, 1.0]],
        dtype=float,
    )
    return K


@pytest.fixture
def synthetic_box() -> dict:
    """Return a synthetic box with known dimensions in metres."""
    # Box: 0.30m x 0.20m x 0.15m (L, W, H) -> 30cm x 20cm x 15cm
    lwh = np.array([0.30, 0.20, 0.15], dtype=float)
    rotation = np.eye(3, dtype=float)
    translation = np.array([0.0, 0.0, 1.5], dtype=float)  # 1.5m in front of camera
    corners = box_corners_from_lwh_pose(lwh, rotation, translation)

    return {
        "lwh": lwh,
        "rotation": rotation,
        "translation": translation,
        "corners": corners,
    }


@pytest.fixture
def synthetic_objectron_frame(synthetic_camera_K, synthetic_box) -> dict:
    """Return a mock Objectron frame dict."""
    H, W = 1080, 1920
    # Create simple synthetic image with a drawn box
    image = np.zeros((H, W, 3), dtype=np.uint8)
    # Add simple background intensity
    image[:, :] = (30, 30, 30)

    # Frame dictionary matching ObjectronSequence yield contract
    return {
        "image": image,
        "camera_intrinsics": synthetic_camera_K,
        "camera_pose": np.eye(4, dtype=float),
        "plane_normal": np.array([0.0, 1.0, 0.0], dtype=float),
        "plane_offset": 0.0,
        "sparse_points": np.array([
            [0.1, 0.1, 1.5],
            [-0.1, 0.1, 1.5],
            [0.1, -0.1, 1.5],
            [-0.1, -0.1, 1.5],
            [0.0, 0.0, 1.5],
        ], dtype=float),
        "box_annotations": [
            {
                "scale": [float(synthetic_box["lwh"][0]), float(synthetic_box["lwh"][2]), float(synthetic_box["lwh"][1])],
                "rotation": synthetic_box["rotation"],
                "translation": synthetic_box["translation"],
                "label": "cereal_box",
            }
        ],
    }


@pytest.fixture
def chessboard_pattern() -> tuple[tuple[int, int], float]:
    """Return (9,6) pattern and 25.0 mm square size."""
    return ((9, 6), 25.0)
