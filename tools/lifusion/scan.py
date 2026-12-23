"""Scan data model: loading, validation and coordinate helpers.

On-disk layout (produced by the iOS app, see ios/LiDARFusion/ScanController.swift):

    <scan>/manifest.json
    <scan>/frames.jsonl        one depth frame per line
    <scan>/photos.jsonl        one 12MP photo per line
    <scan>/depth/NNNNNN.f32    Float32 little-endian metres, row-major (h, w)
    <scan>/confidence/NNNNNN.u8
    <scan>/images/NNNNNN.jpg   regular resolution colour frame
    <scan>/photos/NNNNNN.jpg   12MP colour photo

Conventions
-----------
* ``transform`` is 16 floats, column-major, camera-to-world in ARKit/OpenGL
  camera axes (+X right, +Y up, camera looks down -Z).
* OpenCV camera axes (+X right, +Y down, +Z forward) are obtained with
  ``R_cv = R_arkit @ diag(1, -1, -1)``; the camera centre is unchanged.
* ``intrinsics`` = [fx, fy, cx, cy] in pixels of the saved frame image
  (``imageWidth`` x ``imageHeight``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

# ARKit <-> OpenCV flip
_CV_FLIP = np.diag([1.0, -1.0, -1.0])


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass
class ScanData:
    """A loaded scan directory (frames are plain dicts, keeping unknown keys)."""

    path: Path
    manifest: Dict[str, Any]
    frames: List[Dict[str, Any]]
    photos: List[Dict[str, Any]]

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, path: str | Path) -> "ScanData":
        root = Path(path)
        if root.is_file() and root.name == "manifest.json":
            root = root.parent
        if not root.is_dir():
            raise FileNotFoundError(f"scan directory not found: {root}")
        manifest: Dict[str, Any] = {}
        mf = root / "manifest.json"
        if mf.exists():
            manifest = json.loads(mf.read_text(encoding="utf-8-sig"))
        frames = _read_jsonl(root / "frames.jsonl")
        photos = _read_jsonl(root / "photos.jsonl")
        # Drop torn last line artefacts (e.g. app killed while writing): keep
        # only records with the mandatory keys.
        frames = [f for f in frames if isinstance(f, dict) and "transform" in f and "depth" in f]
        photos = [p for p in photos if isinstance(p, dict) and "transform" in p and "image" in p]
        return cls(root, manifest, frames, photos)

    # ------------------------------------------------------------------ #
    def verify(self) -> Dict[str, Any]:
        """Check structural integrity of the scan. Returns a report dict."""
        errors: List[str] = []
        warnings: List[str] = []
        frames_info: List[Dict[str, Any]] = []
        photos_info: List[Dict[str, Any]] = []

        state = self.manifest.get("recordState")
        if state != "complete":
            warnings.append(f"manifest.recordState is {state!r} (scan may have been interrupted)")
        if not self.frames:
            errors.append("no depth frames (frames.jsonl missing or empty)")
        if self.manifest.get("frameCount") not in (None, len(self.frames)):
            warnings.append(
                f"manifest.frameCount={self.manifest.get('frameCount')} but {len(self.frames)} frames readable"
            )
        if self.manifest.get("photoCount") not in (None, len(self.photos)):
            warnings.append(
                f"manifest.photoCount={self.manifest.get('photoCount')} but {len(self.photos)} photos readable"
            )

        for fr in self.frames:
            idx = fr.get("index", len(frames_info))
            info: Dict[str, Any] = {"index": idx, "ok": True}
            dw = int(fr.get("depthWidth", 0) or 0)
            dh = int(fr.get("depthHeight", 0) or 0)
            dp = self.path / str(fr.get("depth", ""))
            if not fr.get("depth") or not dp.exists():
                errors.append(f"frame {idx}: depth file missing ({fr.get('depth')!r})")
                info["ok"] = False
            else:
                size = dp.stat().st_size
                expected = dw * dh * 4
                if dw <= 0 or dh <= 0:
                    errors.append(f"frame {idx}: invalid depth size {dw}x{dh}")
                    info["ok"] = False
                elif size != expected:
                    errors.append(f"frame {idx}: depth size {size} != {dw}*{dh}*4 ({expected})")
                    info["ok"] = False
                elif dw % 8 or dh % 8:
                    warnings.append(f"frame {idx}: unusual depth dimensions {dw}x{dh}")
            conf = fr.get("confidence") or ""
            if conf:
                cp = self.path / conf
                if not cp.exists():
                    warnings.append(f"frame {idx}: confidence file missing ({conf})")
                elif dw * dh and cp.stat().st_size != dw * dh:
                    warnings.append(f"frame {idx}: confidence size {cp.stat().st_size} != {dw * dh}")
            img = fr.get("image") or ""
            if img:
                ip = self.path / img
                if not ip.exists():
                    warnings.append(f"frame {idx}: colour image missing ({img})")
                else:
                    try:
                        from PIL import Image

                        with Image.open(ip) as im:
                            if (im.width, im.height) != (int(fr.get("imageWidth", 0)), int(fr.get("imageHeight", 0))):
                                warnings.append(
                                    f"frame {idx}: image is {im.width}x{im.height}, record says "
                                    f"{fr.get('imageWidth')}x{fr.get('imageHeight')}"
                                )
                    except Exception as exc:  # noqa: BLE001
                        warnings.append(f"frame {idx}: cannot read image ({exc})")
            try:
                T = np.asarray(fr.get("transform", []), dtype=float)
                if T.size != 16:
                    raise ValueError("transform is not 16 numbers")
                T = T.reshape(4, 4).T
                R = T[:3, :3]
                err = float(np.abs(R.T @ R - np.eye(3)).max())
                if err > 1e-3:
                    raise ValueError(f"rotation not orthonormal (max err {err:.2e})")
                if abs(float(np.linalg.det(R)) - 1.0) > 1e-2:
                    raise ValueError(f"rotation determinant {np.linalg.det(R):.4f}")
                if not np.all(np.isfinite(T)):
                    raise ValueError("non-finite transform")
                intr = fr.get("intrinsics", [])
                if len(intr) != 4 or intr[0] <= 0 or intr[1] <= 0:
                    raise ValueError(f"invalid intrinsics {intr}")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"frame {idx}: {exc}")
                info["ok"] = False
            frames_info.append(info)

        for ph in self.photos:
            idx = ph.get("index", len(photos_info))
            ip = self.path / str(ph.get("image", ""))
            if not ip.exists():
                errors.append(f"photo {idx}: file missing ({ph.get('image')!r})")
                photos_info.append({"index": idx, "ok": False})
                continue
            info = {"index": idx, "ok": True}
            try:
                from PIL import Image

                with Image.open(ip) as im:
                    info["width"], info["height"] = im.size
                    rw, rh = int(ph.get("imageWidth", 0)), int(ph.get("imageHeight", 0))
                    if rw and (im.width, im.height) != (rw, rh):
                        info["ok"] = False
                        warnings.append(
                            f"photo {idx}: JPEG is {im.width}x{im.height}, record says {rw}x{rh} "
                            "(EXIF orientation or transcoding?)"
                        )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"photo {idx}: cannot read image ({exc})")
                info["ok"] = False
            T = np.asarray(ph.get("transform", []), dtype=float)
            if T.size == 16:
                R = T.reshape(4, 4).T[:3, :3]
                if np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
                    errors.append(f"photo {idx}: rotation not orthonormal")
                    info["ok"] = False
            else:
                errors.append(f"photo {idx}: transform is not 16 numbers")
                info["ok"] = False
            photos_info.append(info)

        summary = {
            "path": str(self.path),
            "scanId": self.manifest.get("scanId"),
            "name": self.manifest.get("name"),
            "recordState": state,
            "frames": len(self.frames),
            "photos": len(self.photos),
            "depthWidth": self.manifest.get("depthWidth"),
            "depthHeight": self.manifest.get("depthHeight"),
            "imageWidth": self.manifest.get("imageWidth"),
            "imageHeight": self.manifest.get("imageHeight"),
            "errors": errors,
            "warnings": warnings[:50],
            "warningCount": len(warnings),
            "ok": not errors,
            "frameDetails": frames_info,
            "photoDetails": photos_info,
        }
        return summary


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # torn trailing line: ignore
                continue
    return out


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def transform_cv_to_world_cv(frame: Dict[str, Any]) -> np.ndarray:
    """4x4 camera-to-world matrix with OpenCV camera axes."""
    raw = np.asarray(frame["transform"], dtype=np.float64)
    if raw.size != 16:
        raise ValueError("transform must contain 16 numbers")
    T = raw.reshape(4, 4).T  # column-major -> matrix
    T_cv = T.copy()
    T_cv[:3, :3] = T[:3, :3] @ _CV_FLIP
    return T_cv


def transform_world_to_camera_cv(frame: Dict[str, Any]) -> np.ndarray:
    return np.linalg.inv(transform_cv_to_world_cv(frame))


def image_intrinsics(frame_or_photo: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """[fx, fy, cx, cy] in pixels of the saved image (imageWidth x imageHeight)."""
    fx, fy, cx, cy = [float(v) for v in frame_or_photo["intrinsics"]]
    if fx <= 0 or fy <= 0:
        raise ValueError("intrinsics must be positive")
    return fx, fy, cx, cy


def depth_intrinsics(frame: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """Scale the frame intrinsics from image pixel space to depth-map pixels."""
    fx, fy, cx, cy = image_intrinsics(frame)
    iw = float(frame["imageWidth"])
    ih = float(frame["imageHeight"])
    dw = float(frame["depthWidth"])
    dh = float(frame["depthHeight"])
    if iw <= 0 or ih <= 0:
        raise ValueError("imageWidth/imageHeight must be positive")
    return fx * dw / iw, fy * dh / ih, cx * dw / iw, cy * dh / ih


def depth_to_camera_points(
    depth: np.ndarray, fx: float, fy: float, cx: float, cy: float
) -> np.ndarray:
    """Unproject a depth map (metres, HxW) to (H, W, 3) points in OpenCV camera space."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (u - cx) / fx * depth
    y = (v - cy) / fy * depth
    return np.stack([x, y, depth], axis=-1)


def unproject_frame(
    scan: ScanData,
    frame: Dict[str, Any],
    *,
    min_conf: int = 0,
    max_depth: float = 5.0,
    min_depth: float = 0.05,
    stride: int = 1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (N,3) world points and optional (N,3) uint8 colours for one frame."""
    h, w = int(frame["depthHeight"]), int(frame["depthWidth"])
    depth = np.fromfile(scan.path / frame["depth"], dtype="<f4")
    if depth.size != h * w:
        raise ValueError(f"depth file size mismatch for frame {frame.get('index')}: {depth.size} != {h*w}")
    depth = depth.reshape(h, w)
    valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
    if frame.get("confidence"):
        cp = scan.path / frame["confidence"]
        if cp.exists():
            conf = np.fromfile(cp, dtype=np.uint8)
            if conf.size == h * w:
                valid &= conf.reshape(h, w) >= min_conf
    fx, fy, cx, cy = depth_intrinsics(frame)
    pts_cam = depth_to_camera_points(np.where(valid, depth, 0.0), fx, fy, cx, cy)
    T = transform_cv_to_world_cv(frame)
    pts = pts_cam[valid]
    pts_world = pts @ T[:3, :3].T + T[:3, 3]
    if stride > 1:
        pts_world = pts_world[::stride]

    colors = None
    if frame.get("image"):
        ip = scan.path / frame["image"]
        if ip.exists():
            try:
                from PIL import Image

                with Image.open(ip) as im:
                    rgb = np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR), dtype=np.uint8)
                colors = rgb[valid]
                if stride > 1:
                    colors = colors[::stride]
            except Exception:  # noqa: BLE001
                colors = None
    return pts_world.astype(np.float32), colors


def frame_depth(scan: ScanData, frame: Dict[str, Any]) -> np.ndarray:
    h, w = int(frame["depthHeight"]), int(frame["depthWidth"])
    d = np.fromfile(scan.path / frame["depth"], dtype="<f4")
    if d.size != h * w:
        raise ValueError(f"depth size mismatch: {d.size} != {h}x{w}")
    return d.reshape(h, w)


def frame_confidence(scan: ScanData, frame: Dict[str, Any]) -> Optional[np.ndarray]:
    h, w = int(frame["depthHeight"]), int(frame["depthWidth"])
    rel = frame.get("confidence") or ""
    if not rel:
        return None
    cp = scan.path / rel
    if not cp.exists():
        return None
    c = np.fromfile(cp, dtype=np.uint8)
    if c.size != h * w:
        return None
    return c.reshape(h, w)


def find_scans(root: str | Path) -> List[Path]:
    """Find scan directories (containing frames.jsonl or manifest.json) under root."""
    root = Path(root)
    found: List[Path] = []
    if root.is_file():
        root = root.parent
    candidates = [root]
    if root.is_dir():
        candidates += [p for p in root.iterdir() if p.is_dir()]
        candidates += [p for p in root.glob("*") if p.is_dir()]
    seen = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if (c / "frames.jsonl").exists() or (c / "manifest.json").exists():
            found.append(c)
    # deeper: Scans/<id> when user passes app Documents root
    deep = root / "Scans" if root.is_dir() else None
    if deep and deep.is_dir():
        for p in deep.iterdir():
            if p.is_dir() and ((p / "frames.jsonl").exists() or (p / "manifest.json").exists()):
                if p not in found:
                    found.append(p)
    return found
