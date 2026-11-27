""""
src/tracking/free_edge_tracker.py
=================================
Free-Edge AI 6-DoF 3D Box Tracker:
1. Multi-object Click-to-Focus with SAM 2 / MobileSAM.
2. Dense Metric Depth with Depth Anything V2 + Open3D Oriented Bounding Box (OBB).
3. Independent 8-Corner Pyramidal Lucas-Kanade Optical Flow + solvePnPRansac + EKF.
4. Persistent ObjectMemoryBank for multi-angle re-acquisition without dropping edges.
5. Active Distance Measurement & 360-Degree Orbit Model Fusion (.glb / .obj export).
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import open3d as o3d
import torch
from PIL import Image

from .base_tracker import CornerEKF, ForwardBackwardOpticalFlow

logger = logging.getLogger(__name__)

# Standard 12 cuboid edges connecting the 8 vertices
EDGES_12 = [
    (0, 1), (1, 2), (2, 3), (3, 0),  # Bottom/front quad
    (4, 5), (5, 6), (6, 7), (7, 4),  # Top/back quad
    (0, 4), (1, 5), (2, 6), (3, 7),  # 4 connecting depth pillars
]

# Lazy-loaded singleton AI models
_GLOBAL_SAM = None
_GLOBAL_DEPTH = None


def get_ai_models():
    """Load and cache MobileSAM and Depth-Anything-V2 models once."""
    global _GLOBAL_SAM, _GLOBAL_DEPTH
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if _GLOBAL_SAM is None:
        try:
            from ultralytics import SAM
            cand_paths = ["mobile_sam.pt", "BoxDimensioning/mobile_sam.pt", "../mobile_sam.pt"]
            mpath = "mobile_sam.pt"
            for p in cand_paths:
                if os.path.exists(p):
                    mpath = p
                    break
            _GLOBAL_SAM = SAM(mpath)
            logger.info("MobileSAM loaded.")
        except Exception as e:
            logger.warning("MobileSAM initialization note: %s", e)

    if _GLOBAL_DEPTH is None:
        try:
            from transformers import pipeline
  
<truncated 22930 bytes>