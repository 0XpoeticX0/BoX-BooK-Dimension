"""
objectron_reader.py
===================
Parse ARCore .pbdata binary sequence files from the Objectron dataset.

Coordinate system note (ARCore / Objectron):
  - Y-up world frame
  - Camera looks along -Z (OpenCV convention: +Z)
  - Transform from ARCore camera to OpenCV camera: flip Y and Z axes

Index files live at:
  https://storage.googleapis.com/objectron/v1/index/{category}_train
  https://storage.googleapis.com/objectron/v1/index/{category}_test

Each line in the index is a GCS path like:
  v1/sequences/cereal_box/batch-1/0/00001.pbdata

Binary .pbdata files are serialised ARFrame protobuf messages (see
https://github.com/google-research-datasets/Objectron/blob/master/objectron/schema/a_r_capture_metadata.proto).

Usage
-----
>>> seq = ObjectronSequence("v1/sequences/cereal_box/batch-1/0/00001.pbdata",
...                         base_url="https://storage.googleapis.com/objectron")
>>> for frame in seq:
...     img  = frame["image"]           # np.ndarray (H, W, 3) BGR
...     K    = frame["camera_intrinsics"]  # (3,3)
...     pose = frame["camera_pose"]        # (4,4) SE3 world-to-camera
...     boxes = frame["box_annotations"]   # list[dict]
"""

from __future__ import annotations

import io
import logging
import struct
import urllib.request
from pathlib import Path
from typing import Generator, Iterator, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Try to import the official objectron pip package; fall back to raw protobuf
# ---------------------------------------------------------------------------
try:
    from objectron.schema import a_r_capture_metadata_pb2 as ar_pb  # type: ignore
    _HAS_OBJECTRON_PKG = True
    logger.debug("Using objectron pip package for protobuf parsing.")
except ImportError:  # pragma: no cover
    _HAS_OBJECTRON_PKG = False
    logger.warning(
        "objectron pip package not found. Falling back to raw struct-based parsing. "
        "Install with: pip install objectron"
    )

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False
    logger.warning("opencv-python not found; image decoding unavailable.")


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

def get_ground_truth_dimensions(annotation: dict) -> tuple[float, float, float]:
    """Return (L, W, H) in **metres** from an annotation dict.

    The 'scale' field in Objectron represents the full-extent (diameter) of
    the box along each local axis — i.e. it is already L, W, H in metres.

    Parameters
    ----------
    annotation : dict
        One element of ``frame["box_annotations"]``.

    Returns
    -------
    (L, W, H) : tuple[float, float, float]
        Dimensions in metres.
    """
    scale = np.asarray(annotation["scale"], dtype=float)
    # Objectron scale = [sx, sy, sz] in object-local frame; order is x, y, z
    # By convention we map x→L, y→H, z→W (longest first is optional; keep raw)
    L, W, H = float(scale[0]), float(scale[2]), float(scale[1])
    return L, W, H


# ---------------------------------------------------------------------------
# Index file utilities
# ---------------------------------------------------------------------------

def download_index(category: str, split: str, base_url: str) -> List[str]:
    """Download and return a list of sequence GCS paths for *category/split*.

    Parameters
    ----------
    category : str
        e.g. ``"cereal_box"`` or ``"book"``.
    split : str
        ``"train"`` or ``"test"``.
    base_url : str
        Root URL, e.g. ``"https://storage.googleapis.com/objectron"``.

    Returns
    -------
    list[str]
        Each entry is a sequence path like ``"cereal_box/batch-14/36"``.
    """
    candidate_urls = [
        f"{base_url.rstrip('/')}/v1/index/{category}_annotations_{split}",
        f"{base_url.rstrip('/')}/v1/index/{category}_{split}",
    ]
    text = None
    for url in candidate_urls:
        try:
            logger.info("Downloading index from %s", url)
            with urllib.request.urlopen(url, timeout=30) as resp:
                text = resp.read().decode("utf-8")
            break
        except Exception as exc:
            logger.debug("Failed downloading index from %s: %s", url, exc)

    if text is None:
        raise RuntimeError(f"Could not download Objectron index for {category} ({split})")

    paths = [line.strip() for line in text.splitlines() if line.strip()]
    return paths


# ---------------------------------------------------------------------------
# Low-level protobuf / binary frame reader
# ---------------------------------------------------------------------------

class _RawFrameReader:
    """Iterate raw bytes of length-prefixed protobuf messages in a .pbdata file.

    Objectron .pbdata files use the ``delimited`` wire format: each message is
    preceded by a varint that encodes its byte length.
    """

    def __init__(self, data: bytes) -> None:
        self._buf = data
        self._pos = 0

    def __iter__(self) -> Iterator[bytes]:
        return self

    def __next__(self) -> bytes:
        if self._pos >= len(self._buf):
            raise StopIteration
        # Decode varint (little-endian 7-bit groups)
        length, shift = 0, 0
        while True:
            if self._pos >= len(self._buf):
                raise StopIteration
            b = self._buf[self._pos]
            self._pos += 1
            length |= (b & 0x7F) << shift
            shift += 7
            if not (b & 0x80):
                break
        raw = self._buf[self._pos : self._pos + length]
        self._pos += length
        return raw


# ---------------------------------------------------------------------------
# ARCore coordinate system helpers
# ---------------------------------------------------------------------------

#: Rotation that maps ARCore camera frame (+Y up, -Z forward) to OpenCV camera
#: frame (+Y down, +Z forward).  Apply to 3×3 rotation blocks.
_ARCORE_TO_OPENCV = np.array(
    [[1,  0,  0],
     [0, -1,  0],
     [0,  0, -1]],
    dtype=float,
)


def _arcore_pose_to_se3(view_matrix_row_major: list[float]) -> np.ndarray:
    """Convert a 16-element row-major ARCore view matrix to a 4×4 SE3 numpy array.

    ARCore stores the **model** matrix (world-to-camera inverse, i.e.
    camera-in-world).  We invert it to get world-to-camera pose used in
    standard computer vision.
    """
    M = np.array(view_matrix_row_major, dtype=float).reshape(4, 4)
    # M is camera-in-world (model matrix). Invert → world-to-camera.
    pose = np.linalg.inv(M)
    return pose


def _build_intrinsic_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    K = np.array(
        [[fx, 0.0, cx],
         [0.0, fy, cy],
         [0.0, 0.0, 1.0]],
        dtype=float,
    )
    return K


# ---------------------------------------------------------------------------
# Parser: official objectron package path
# ---------------------------------------------------------------------------

def _parse_frame_with_pkg(raw: bytes, frame_data: bytes) -> Optional[dict]:
    """Parse one ARFrame using the official ``objectron`` protobuf package."""
    frame_proto = ar_pb.ARFrame()
    frame_proto.ParseFromString(raw)

    # ---- Image -------------------------------------------------------
    jpg_bytes = frame_proto.camera.image_resolution_x  # sometimes stored separately
    # The protobuf schema uses frame.image.data for JPEG bytes
    image_bytes = frame_data  # caller supplies the JPEG bytes from the frame
    if _HAS_CV2 and image_bytes:
        buf = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    else:
        image = None

    # ---- Camera intrinsics -------------------------------------------
    cam = frame_proto.camera
    fx = cam.intrinsics.fx
    fy = cam.intrinsics.fy
    cx = cam.intrinsics.cx
    cy = cam.intrinsics.cy
    K = _build_intrinsic_matrix(fx, fy, cx, cy)

    # ---- Camera pose (world-to-camera SE3) ---------------------------
    view_elements = list(cam.transform)  # 16 floats, row-major
    pose = _arcore_pose_to_se3(view_elements) if len(view_elements) == 16 else np.eye(4)

    # ---- Plane (ground) ----------------------------------------------
    plane_normal = np.array(
        [frame_proto.plane_normal.x,
         frame_proto.plane_normal.y,
         frame_proto.plane_normal.z],
        dtype=float,
    )
    plane_offset = float(getattr(frame_proto, "plane_center_offset", 0.0))

    # ---- Sparse AR points -------------------------------------------
    sp = frame_proto.sparse_point_cloud
    if sp and len(sp.point) > 0:
        pts = [[p.x, p.y, p.z] for p in sp.point]
        sparse_points = np.array(pts, dtype=float)
    else:
        sparse_points = np.empty((0, 3), dtype=float)

    # ---- Box annotations --------------------------------------------
    box_annotations = []
    for obj in frame_proto.objects:
        scale = [obj.scale.x, obj.scale.y, obj.scale.z]
        rot = np.array([
            [obj.rotation.r1_c1, obj.rotation.r1_c2, obj.rotation.r1_c3],
            [obj.rotation.r2_c1, obj.rotation.r2_c2, obj.rotation.r2_c3],
            [obj.rotation.r3_c1, obj.rotation.r3_c2, obj.rotation.r3_c3],
        ], dtype=float)
        trans = np.array([obj.translation.x, obj.translation.y, obj.translation.z], dtype=float)
        box_annotations.append({
            "scale": scale,
            "rotation": rot,
            "translation": trans,
            "label": getattr(obj, "category", ""),
        })

    return {
        "image": image,
        "camera_intrinsics": K,
        "camera_pose": pose,
        "plane_normal": plane_normal,
        "plane_offset": plane_offset,
        "sparse_points": sparse_points,
        "box_annotations": box_annotations,
    }


# ---------------------------------------------------------------------------
# Parser: raw struct fallback (without objectron pip package)
# ---------------------------------------------------------------------------

def _decode_varint(data: bytes, pos: int) -> tuple[int, int]:
    """Decode a protobuf varint starting at *pos*. Returns (value, new_pos)."""
    result, shift = 0, 0
    while True:
        b = data[pos]; pos += 1
        result |= (b & 0x7F) << shift
        shift += 7
        if not (b & 0x80):
            return result, pos


def _skip_field(data: bytes, pos: int, wire_type: int) -> int:
    """Skip one protobuf field given its wire type. Returns new position."""
    if wire_type == 0:   # varint
        while data[pos] & 0x80: pos += 1
        return pos + 1
    elif wire_type == 1:  # 64-bit
        return pos + 8
    elif wire_type == 2:  # length-delimited
        length, pos = _decode_varint(data, pos)
        return pos + length
    elif wire_type == 5:  # 32-bit
        return pos + 4
    else:
        raise ValueError(f"Unknown wire type {wire_type}")


def _parse_float_field(data: bytes, pos: int) -> tuple[float, int]:
    """Read a fixed32 float."""
    val = struct.unpack_from("<f", data, pos)[0]
    return float(val), pos + 4


def _parse_double_field(data: bytes, pos: int) -> tuple[float, int]:
    """Read a fixed64 double."""
    val = struct.unpack_from("<d", data, pos)[0]
    return float(val), pos + 8


def _parse_embedded(data: bytes, pos: int) -> tuple[bytes, int]:
    """Read length-prefixed embedded message bytes."""
    length, pos = _decode_varint(data, pos)
    return data[pos:pos + length], pos + length


class _RawARFrameParser:
    """Minimal hand-written protobuf parser for ARFrame messages.

    This is a best-effort fallback; it may not parse all fields perfectly but
    provides enough for the frame dict contract.
    """

    # Field numbers from a_r_capture_metadata.proto (simplified)
    _FIELD_CAMERA = 1
    _FIELD_PLANE_NORMAL = 3
    _FIELD_SPARSE_POINT_CLOUD = 5
    _FIELD_OBJECTS = 11

    @classmethod
    def parse(cls, raw: bytes) -> dict:
        frame: dict = {
            "image": None,
            "camera_intrinsics": np.eye(3, dtype=float),
            "camera_pose": np.eye(4, dtype=float),
            "plane_normal": np.zeros(3, dtype=float),
            "plane_offset": 0.0,
            "sparse_points": np.empty((0, 3), dtype=float),
            "box_annotations": [],
        }
        pos = 0
        try:
            while pos < len(raw):
                tag_varint, pos = _decode_varint(raw, pos)
                field_num = tag_varint >> 3
                wire_type = tag_varint & 0x07
                if field_num == cls._FIELD_CAMERA and wire_type == 2:
                    cam_bytes, pos = _parse_embedded(raw, pos)
                    frame.update(cls._parse_camera(cam_bytes))
                elif field_num == cls._FIELD_PLANE_NORMAL and wire_type == 2:
                    pn_bytes, pos = _parse_embedded(raw, pos)
                    frame["plane_normal"] = cls._parse_vec3(pn_bytes)
                elif field_num == cls._FIELD_SPARSE_POINT_CLOUD and wire_type == 2:
                    spc_bytes, pos = _parse_embedded(raw, pos)
                    frame["sparse_points"] = cls._parse_point_cloud(spc_bytes)
                elif field_num == cls._FIELD_OBJECTS and wire_type == 2:
                    obj_bytes, pos = _parse_embedded(raw, pos)
                    ann = cls._parse_object(obj_bytes)
                    if ann:
                        frame["box_annotations"].append(ann)
                else:
                    pos = _skip_field(raw, pos, wire_type)
        except Exception as exc:
            logger.debug("Raw parser error at pos=%d: %s", pos, exc)
        return frame

    @classmethod
    def _parse_camera(cls, data: bytes) -> dict:
        """Parse ARCamera sub-message."""
        result = {
            "camera_intrinsics": np.eye(3, dtype=float),
            "camera_pose": np.eye(4, dtype=float),
            "image": None,
        }
        fx = fy = cx = cy = 0.0
        transform = []
        pos = 0
        try:
            while pos < len(data):
                tag, pos = _decode_varint(data, pos)
                fn, wt = tag >> 3, tag & 7
                if fn == 1 and wt == 2:  # intrinsics
                    intr_bytes, pos = _parse_embedded(data, pos)
                    fx, fy, cx, cy = cls._parse_intrinsics(intr_bytes)
                elif fn == 2 and wt == 2:  # transform (16 floats)
                    trs_bytes, pos = _parse_embedded(data, pos)
                    transform = cls._parse_float_array(trs_bytes)
                elif fn == 3 and wt == 2:  # image_resolution or image bytes
                    img_bytes, pos = _parse_embedded(data, pos)
                    if _HAS_CV2 and len(img_bytes) > 100:
                        buf = np.frombuffer(img_bytes, dtype=np.uint8)
                        decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                        if decoded is not None:
                            result["image"] = decoded
                else:
                    pos = _skip_field(data, pos, wt)
        except Exception as exc:
            logger.debug("Camera parse error: %s", exc)
        if fx and fy:
            result["camera_intrinsics"] = _build_intrinsic_matrix(fx, fy, cx, cy)
        if len(transform) == 16:
            result["camera_pose"] = _arcore_pose_to_se3(transform)
        return result

    @classmethod
    def _parse_intrinsics(cls, data: bytes) -> tuple[float, float, float, float]:
        vals = cls._parse_float_array(data)
        if len(vals) >= 4:
            return vals[0], vals[1], vals[2], vals[3]
        return 1.0, 1.0, 0.0, 0.0

    @classmethod
    def _parse_float_array(cls, data: bytes) -> list[float]:
        # Packed repeated float (wire type 2) or fixed32
        n = len(data) // 4
        return list(struct.unpack(f"<{n}f", data[:n*4]))

    @classmethod
    def _parse_vec3(cls, data: bytes) -> np.ndarray:
        vals = cls._parse_float_array(data)
        if len(vals) >= 3:
            return np.array(vals[:3], dtype=float)
        return np.zeros(3, dtype=float)

    @classmethod
    def _parse_point_cloud(cls, data: bytes) -> np.ndarray:
        pts = []
        pos = 0
        try:
            while pos < len(data):
                tag, pos = _decode_varint(data, pos)
                fn, wt = tag >> 3, tag & 7
                if fn == 1 and wt == 2:  # point sub-message
                    pt_bytes, pos = _parse_embedded(data, pos)
                    vec = cls._parse_vec3(pt_bytes)
                    pts.append(vec)
                else:
                    pos = _skip_field(data, pos, wt)
        except Exception:
            pass
        return np.array(pts, dtype=float) if pts else np.empty((0, 3), dtype=float)

    @classmethod
    def _parse_object(cls, data: bytes) -> Optional[dict]:
        scale = [1.0, 1.0, 1.0]
        rot = np.eye(3, dtype=float)
        trans = np.zeros(3, dtype=float)
        pos = 0
        try:
            while pos < len(data):
                tag, pos = _decode_varint(data, pos)
                fn, wt = tag >> 3, tag & 7
                if fn == 2 and wt == 2:  # scale
                    sc_bytes, pos = _parse_embedded(data, pos)
                    vals = cls._parse_float_array(sc_bytes)
                    if len(vals) >= 3:
                        scale = vals[:3]
                elif fn == 3 and wt == 2:  # rotation (9 floats)
                    rot_bytes, pos = _parse_embedded(data, pos)
                    vals = cls._parse_float_array(rot_bytes)
                    if len(vals) >= 9:
                        rot = np.array(vals[:9], dtype=float).reshape(3, 3)
                elif fn == 4 and wt == 2:  # translation
                    tr_bytes, pos = _parse_embedded(data, pos)
                    trans = cls._parse_vec3(tr_bytes)
                else:
                    pos = _skip_field(data, pos, wt)
        except Exception:
            pass
        return {"scale": scale, "rotation": rot, "translation": trans, "label": ""}


# ---------------------------------------------------------------------------
# Main public class
# ---------------------------------------------------------------------------

class ObjectronSequence:
    """Iterate frames of one Objectron sequence (.pbdata file).

    Parameters
    ----------
    sequence_path : str
        Either a local file path OR a GCS relative path like
        ``"v1/sequences/cereal_box/batch-1/0/00001.pbdata"``.
    base_url : str, optional
        Base URL for remote download.  Defaults to the public GCS bucket.
    cache_dir : str or Path, optional
        If set, downloaded .pbdata files are cached here.
    max_frames : int, optional
        Stop after this many frames (useful for quick iteration).

    Yields
    ------
    dict with keys:
        image               : np.ndarray (H, W, 3) BGR or None
        camera_intrinsics   : np.ndarray (3, 3)
        camera_pose         : np.ndarray (4, 4) SE3 world-to-camera
        plane_normal        : np.ndarray (3,)
        plane_offset        : float
        sparse_points       : np.ndarray (N, 3)
        box_annotations     : list[dict]  each has scale, rotation, translation, label
    """

    _DEFAULT_BASE_URL = "https://storage.googleapis.com/objectron"

    def __init__(
        self,
        sequence_path: str,
        base_url: str = _DEFAULT_BASE_URL,
        cache_dir: Optional[str | Path] = None,
        max_frames: Optional[int] = None,
    ) -> None:
        self.sequence_path = sequence_path
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.max_frames = max_frames
        self._data: Optional[bytes] = None

    # ------------------------------------------------------------------
    def _load_data(self) -> bytes:
        """Return raw .pbdata bytes, downloading if necessary."""
        path = Path(self.sequence_path)

        # 1. Local file
        if path.exists():
            return path.read_bytes()

        # 2. Cached remote file
        if self.cache_dir is not None:
            cached = self.cache_dir / self.sequence_path.lstrip("/")
            if cached.exists():
                logger.debug("Loading from cache: %s", cached)
                return cached.read_bytes()

        # 3. Download from GCS
        url = f"{self.base_url}/{self.sequence_path.lstrip('/')}"
        logger.info("Downloading sequence from %s", url)
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()

        # Cache it
        if self.cache_dir is not None:
            cached = self.cache_dir / self.sequence_path.lstrip("/")
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(data)
            logger.debug("Cached to %s", cached)

        return data

    # ------------------------------------------------------------------
    def __iter__(self) -> Generator[dict, None, None]:
        if self._data is None:
            self._data = self._load_data()

        count = 0
        for raw in _RawFrameReader(self._data):
            if not raw:
                continue
            if _HAS_OBJECTRON_PKG:
                try:
                    frame = _parse_frame_with_pkg(raw, b"")
                except Exception as exc:
                    logger.debug("objectron pkg parse failed (%s), trying raw parser", exc)
                    frame = _RawARFrameParser.parse(raw)
            else:
                frame = _RawARFrameParser.parse(raw)

            yield frame
            count += 1
            if self.max_frames is not None and count >= self.max_frames:
                break

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        """Count total frames (loads the file if not already loaded)."""
        if self._data is None:
            self._data = self._load_data()
        return sum(1 for _ in _RawFrameReader(self._data))

    # ------------------------------------------------------------------
    @classmethod
    def list_sequences(
        cls,
        category: str,
        split: str = "train",
        base_url: str = _DEFAULT_BASE_URL,
        limit: Optional[int] = None,
    ) -> List[str]:
        """Return a list of sequence GCS paths for *category/split*.

        Parameters
        ----------
        category : str
            e.g. ``"cereal_box"`` or ``"book"``.
        split : str
            ``"train"`` or ``"test"``.
        limit : int, optional
            Cap at this many entries.
        """
        paths = download_index(category, split, base_url)
        if limit is not None:
            paths = paths[:limit]
        return paths
