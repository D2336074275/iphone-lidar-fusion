"""Synthetic scan generator + accuracy self-test.

Builds a known scene (box + cylinder + sphere on a ground plane), renders
LiDAR-like depth maps (256x192, with noise) from known ARKit-style camera
poses, optionally renders 12 MP calibration-board photos, then runs the real
reconstruction pipeline.  Because the ground truth is known, we can measure
the absolute accuracy in millimetres without an iPhone.

This validates the Windows tools end-to-end (file formats, camera conventions,
TSDF fusion, ArUco scale calibration).  It does *not* replace a real iPhone
test: ARKit's own drift/pose errors cannot be simulated faithfully.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .calibration import DEFAULT_CENTER_DISTANCE_MM, DEFAULT_MARKER_SIZE_MM
from .scan import ScanData


def _part(mesh: Any, color: Tuple[int, int, int], o3d: Any) -> Tuple[Any, np.ndarray]:
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([c / 255.0 for c in color])
    tri_cols = np.tile(np.array(color, dtype=np.float32), (len(mesh.triangles), 1)).reshape(-1, 3)
    return mesh, tri_cols


def _build_scene() -> Tuple[Any, Any, np.ndarray]:
    """Returns (full_mesh_with_ground, object_only_mesh, triangle_colors)."""
    import open3d as o3d

    parts = []
    cols = []

    def add(mesh, color):
        m, c = _part(mesh, color, o3d)
        parts.append(m)
        cols.append(c)

    # ground plane (top at z = 0)
    ground = o3d.geometry.TriangleMesh.create_box(width=1.4, height=1.0, depth=0.02)
    ground.translate((-0.7, -0.5, -0.02))
    add(ground, (100, 100, 105))

    n_ground_tris = len(ground.triangles)

    # box: 0.32 x 0.22 x 0.10, top at z = 0.10
    box = o3d.geometry.TriangleMesh.create_box(width=0.32, height=0.22, depth=0.10)
    box.translate((-0.18, -0.11, 0.0))
    add(box, (175, 115, 80))

    # cylinder r=0.05 h=0.12 on the box
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=0.05, height=0.12, resolution=80, split=4)
    cyl.translate((0.05, 0.03, 0.16))
    add(cyl, (75, 145, 200))

    # sphere r=0.045 on the box
    sph = o3d.geometry.TriangleMesh.create_sphere(radius=0.045, resolution=60)
    sph.translate((-0.10, -0.03, 0.145))
    add(sph, (205, 180, 70))

    full = o3d.geometry.TriangleMesh()
    for p in parts:
        full += p
    tri_cols = np.vstack(cols)

    obj = o3d.geometry.TriangleMesh()
    for p in parts[1:]:
        obj += p
    return full, obj, tri_cols


def _look_at_cv(pos: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    """OpenCV-convention camera-to-world 4x4 (x right, y down, z forward)."""
    pos = np.asarray(pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    f = target - pos
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)
    T = np.eye(4)
    T[:3, 0] = r
    T[:3, 1] = d
    T[:3, 2] = f
    T[:3, 3] = pos
    return T


def _to_arkit_gl(T_cv: np.ndarray) -> np.ndarray:
    """Convert camera-to-world OpenCV convention to ARKit camera-to-world (OpenGL)."""
    D = np.diag([1.0, -1.0, -1.0])
    T = T_cv.copy()
    T[:3, :3] = T_cv[:3, :3] @ D
    return T


def _jitter(T_cv: np.ndarray, rng: np.random.Generator, pos_sigma: float = 0.0008, rot_deg: float = 0.25) -> np.ndarray:
    T = T_cv.copy()
    ang = rng.normal(0.0, math.radians(rot_deg), 3)
    Rx = np.array([[1, 0, 0], [0, math.cos(ang[0]), -math.sin(ang[0])], [0, math.sin(ang[0]), math.cos(ang[0])]])
    Ry = np.array([[math.cos(ang[1]), 0, math.sin(ang[1])], [0, 1, 0], [-math.sin(ang[1]), 0, math.cos(ang[1])]])
    Rz = np.array([[math.cos(ang[2]), -math.sin(ang[2]), 0], [math.sin(ang[2]), math.cos(ang[2]), 0], [0, 0, 1]])
    T[:3, :3] = T[:3, :3] @ (Rz @ Ry @ Rx)
    T[:3, 3] += rng.normal(0.0, pos_sigma, 3)
    return T


def generate_synthetic_scan(
    scan_dir: str | Path,
    *,
    n_frames: int = 18,
    noise_m: float = 0.0015,
    arkit_scale: float = 0.965,
    width: int = 256,
    height: int = 192,
    fx: float = 230.0,
    fy: float = 230.0,
    cx: float = 128.0,
    cy: float = 96.0,
    seed: int = 7,
) -> Dict[str, Any]:
    """Create a scan folder in the iPhone app's on-disk format.

    ``arkit_scale`` simulates the ARKit unit drift we want to correct:
    true_metres = arkit_scale * ARKit_units  (so ARKit reports distances too
    large by 1/arkit_scale when arkit_scale < 1).
    """
    import cv2
    import open3d as o3d

    rng = np.random.default_rng(seed)
    out = Path(scan_dir)
    if out.exists():
        for sub in ("depth", "confidence", "images", "photos"):
            d = out / sub
            if d.exists():
                for p in d.iterdir():
                    p.unlink()
    for sub in ("depth", "confidence", "images", "photos"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    full, obj, tri_cols = _build_scene()
    # ARKit's world is in ARKit units: true_metres = arkit_scale * ARKit_units,
    # so everything we render from an ARKit pose must live at true / arkit_scale.
    arkit_full = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(full.vertices) / arkit_scale), full.triangles
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(arkit_full))
    gt_obj_scene = o3d.t.geometry.RaycastingScene()
    gt_obj_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(obj))

    us, vs = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    dirs_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1).astype(np.float32)
    rays_cam = dirs_cam.reshape(-1, 3)

    colors = np.array([(245, 240, 232), (230, 235, 240)], dtype=np.float32)  # wall-ish colors (unused for geometry)
    frames = []
    for i in range(n_frames):
        az = math.radians(-105.0 + 210.0 * i / max(1, n_frames - 1))
        radius = 0.78 + 0.04 * math.sin(i * 1.7)
        elev = 26.0 + 9.0 * math.sin(i * 0.9)  # degrees
        pos_true = np.array(
            [radius * math.cos(az) * math.cos(math.radians(elev)), radius * math.sin(az) * math.cos(math.radians(elev)), 0.08 + radius * math.sin(math.radians(elev))]
        )
        # positions are in TRUE metres; ARKit coordinates = true / arkit_scale
        pos_arkit = pos_true / arkit_scale
        target_arkit = np.array([0.0, 0.0, 0.08]) / arkit_scale
        T_cv = _jitter(_look_at_cv(pos_arkit, target_arkit), rng, pos_sigma=0.0008, rot_deg=0.25)

        R = T_cv[:3, :3]
        t = T_cv[:3, 3]
        dirs_w = (R @ rays_cam.T).T.astype(np.float32)  # N,3 (unit directions)
        rays = np.concatenate([t.astype(np.float32).reshape(1, 3).repeat(len(dirs_w), axis=0), dirs_w], axis=1)
        ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        t_hit = ans["t_hit"].numpy().reshape(height, width)
        prim = ans["primitive_ids"].numpy().reshape(-1)
        normals = ans["primitive_normals"].numpy().reshape(-1, 3)
        valid = np.isfinite(t_hit) & (t_hit > 0.05) & (t_hit < 4.0)
        depth_arkit = np.zeros((height, width), dtype=np.float32)
        depth_noisy = t_hit + rng.normal(0.0, noise_m / arkit_scale, size=t_hit.shape)
        depth_arkit[valid] = np.clip(depth_noisy[valid], 0.0, 10.0).astype(np.float32)
        # quantise like a 16-bit-ish depth pipeline at 0.2 mm in ARKit units
        depth_arkit = np.round(depth_arkit * 5000.0) / 5000.0
        depth_arkit[~valid] = 0.0

        # shading colour image aligned with depth
        light = np.array([0.3, -0.4, 0.85], dtype=np.float32)
        light /= np.linalg.norm(light)
        shade = np.clip(0.5 + 0.5 * (normals @ light), 0.0, 1.0)
        ids = np.clip(prim.astype(np.int64), 0, len(tri_cols) - 1)
        base = tri_cols[ids] if len(tri_cols) else colors[0].reshape(1, 3).repeat(len(prim), axis=0)
        rgb = np.clip(base * (0.55 + 0.45 * shade[:, None]), 0, 255).astype(np.uint8).reshape(height, width, 3)
        rgb[~valid] = (30, 30, 34)

        rel_depth = f"depth/{i:06d}.f32"
        rel_conf = f"confidence/{i:06d}.u8"
        rel_img = f"images/{i:06d}.jpg"
        depth_arkit.astype("<f4").tofile(out / rel_depth)
        conf = np.where(valid, 2, 0).astype(np.uint8)
        conf.tofile(out / rel_conf)
        cv2.imwrite(str(out / rel_img), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])

        T_arkit = _to_arkit_gl(T_cv)
        frames.append(
            {
                "index": i,
                "timestamp": round(100.0 + i * 0.1, 4),
                "image": rel_img,
                "depth": rel_depth,
                "confidence": rel_conf,
                "depthWidth": width,
                "depthHeight": height,
                "imageWidth": width,
                "imageHeight": height,
                "intrinsics": [fx, fy, cx, cy],
                "transform": [float(v) for v in np.asarray(T_arkit, dtype=np.float64).reshape(-1, order="F")],
                "trackingState": "normal",
                "exposureDuration": 1.0 / 60.0,
                "iso": 100.0,
                "cameraImageWidth": width,
                "cameraImageHeight": height,
            }
        )

    (out / "frames.jsonl").write_text("\n".join(json.dumps(f, ensure_ascii=False) for f in frames) + "\n", encoding="utf-8")
    (out / "photos.jsonl").write_text("", encoding="utf-8")
    manifest = {
        "schemaVersion": 1,
        "scanId": out.name,
        "name": "SYNTHETIC " + out.name,
        "deviceModel": "Synthetic-iPhone",
        "systemVersion": "synthetic-1.0",
        "createdAt": "2026-01-01T00:00:00Z",
        "endedAt": "2026-01-01T00:00:10Z",
        "frameCount": len(frames),
        "photoCount": 0,
        "depthWidth": width,
        "depthHeight": height,
        "imageWidth": width,
        "imageHeight": height,
        "recordState": "idle",
        "capturePhotos": True,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # ground truth for evaluation (in TRUE metres)
    gt_info = {
        "arkit_scale": arkit_scale,
        "noise_m": noise_m,
        "n_frames": n_frames,
        "camera_radius_m": 0.78,
        "object_box_m": [0.32, 0.22, 0.10],
        "note": "ground truth object scene = box + cylinder + sphere; ground plane not evaluated",
    }
    return {"scan_dir": str(out), "gt": gt_info, "full_mesh": full, "obj_mesh": obj, "gt_scene": gt_obj_scene}


def render_board_photos(
    scan_dir: str | Path,
    *,
    arkit_scale: float = 0.965,
    n_photos: int = 6,
    width: int = 1600,
    height: int = 1200,
    fx: float = 1350.0,
    fy: float = 1350.0,
    seed: int = 11,
    dictionary_name: str = "DICT_4X4_50",
) -> Dict[str, Any]:
    """Append high-resolution synthetic photos of the ArUco board to a scan.

    The board is placed in ARKit-world coordinates using ``arkit_scale`` so
    that its measured size in ARKit units is true_size / arkit_scale.
    """
    import cv2

    rng = np.random.default_rng(seed)
    scan_path = Path(scan_dir)
    manifest = json.loads((scan_path / "manifest.json").read_text(encoding="utf-8"))
    photos = []
    photos_file = scan_path / "photos.jsonl"
    if photos_file.exists():
        for line in photos_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                photos.append(json.loads(line))
    start_idx = len(photos)

    side_arkit = (DEFAULT_MARKER_SIZE_MM / 1000.0) / arkit_scale
    dist_arkit = (DEFAULT_CENTER_DISTANCE_MM / 1000.0) / arkit_scale
    board_center = np.array([0.42, -0.05, 0.0]) / arkit_scale
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    marker_tex = {}
    for mid in (0, 1):
        try:
            m = cv2.aruco.generateImageMarker(dictionary, mid, 1024)
        except Exception:  # noqa: BLE001
            m = cv2.aruco.drawMarker(dictionary, mid, 1024)
        if m.ndim == 3:
            m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
        # 24px white quiet zone on all sides
        m = cv2.copyMakeBorder(m, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)
        marker_tex[mid] = m

    cx, cy = width / 2.0, height / 2.0
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    half = side_arkit / 2.0
    out_photos = []
    for k in range(n_photos):
        az = math.radians(-38.0 + 76.0 * k / max(1, n_photos - 1) + rng.normal(0, 2.0))
        radius = 0.40 + 0.03 * math.sin(k * 1.9)
        elev = math.radians(52.0 + 10.0 * math.sin(k * 1.3))
        pos = board_center + np.array([radius * math.cos(az) * math.cos(elev), radius * math.sin(az) * math.cos(elev), radius * math.sin(elev)])
        target = board_center + np.array([0.0, 0.0, 0.0])
        T_cv = _jitter(_look_at_cv(pos, target, up=np.array([0.0, 1.0, 0.0])), rng, pos_sigma=0.0006, rot_deg=0.2)
        # with up=+Y, camera x ~ horizontal; board marker "up" (+Y world) is roughly image up
        R_cw = T_cv[:3, :3].T
        t_cw = -R_cw @ T_cv[:3, 3]
        P = K @ np.hstack([R_cw, t_cw.reshape(3, 1)])

        canvas = np.full((height, width, 3), 235, dtype=np.uint8)
        for mid in (0, 1):
            c = board_center + np.array([(-1 if mid == 0 else 1) * dist_arkit / 2.0, 0.0, 0.0])
            # marker local frame: +X world right, +Y world up (+Y -> marker image top)
            corners_world = np.array(
                [
                    c + np.array([-half, half, 0.0]),  # TL
                    c + np.array([half, half, 0.0]),   # TR
                    c + np.array([half, -half, 0.0]),  # BR
                    c + np.array([-half, -half, 0.0]), # BL
                ],
                dtype=np.float64,
            )
            hom = np.hstack([corners_world, np.ones((4, 1))])
            proj = (P @ hom.T).T
            uv = proj[:, :2] / proj[:, 2:3]
            if np.any(proj[:, 2] <= 0):
                continue
            if uv[:, 0].min() < 5 or uv[:, 0].max() > width - 5 or uv[:, 1].min() < 5 or uv[:, 1].max() > height - 5:
                continue
            tex = marker_tex[mid]
            h, w = tex.shape[:2]
            src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
            H = cv2.getPerspectiveTransform(src, uv.astype(np.float32))
            warped = cv2.warpPerspective(tex, H, (width, height), flags=cv2.INTER_LINEAR, borderValue=0)
            mask = cv2.warpPerspective(np.full_like(tex, 255), H, (width, height), flags=cv2.INTER_NEAREST, borderValue=0)
            canvas[mask > 0] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[mask > 0]

        canvas = cv2.GaussianBlur(canvas, (3, 3), 0.6)
        canvas = np.clip(canvas.astype(np.float32) + rng.normal(0, 2.5, canvas.shape), 0, 255).astype(np.uint8)
        idx = start_idx + k + 1
        rel = f"photos/{idx:06d}.jpg"
        cv2.imwrite(str(scan_path / rel), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
        T_arkit = _to_arkit_gl(T_cv)
        rec = {
            "index": idx,
            "timestamp": round(200.0 + k * 0.8, 4),
            "image": rel,
            "kind": "highres",
            "imageWidth": width,
            "imageHeight": height,
            "intrinsics": [fx, fy, cx, cy],
            "transform": [float(v) for v in np.asarray(T_arkit).reshape(-1, order="F")],
            "trackingState": "normal",
            "cameraImageWidth": width,
            "cameraImageHeight": height,
        }
        photos.append(rec)
        out_photos.append(rec)

    photos_file.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in photos) + "\n", encoding="utf-8")
    manifest["photoCount"] = len(photos)
    manifest["capturePhotos"] = True
    (scan_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"photos_added": len(out_photos), "total_photos": len(photos)}


def render_textured_photos(
    scan_dir: str | Path,
    *,
    arkit_scale: float = 0.965,
    n_photos: int = 12,
    width: int = 1280,
    height: int = 960,
    fx: float = 1150.0,
    fy: float = 1150.0,
    seed: int = 21,
    az_span_deg: float = 100.0,
) -> Dict[str, Any]:
    """Append synthetic multi-view scene photos for the photogrammetry branch.

    Each photo is rendered by ray casting the textured demo scene (world-fixed
    2.5 cm colour cells + nested 4x4 sub-cell dark dots, so SIFT finds stable
    corners) from a jittered ARKit-scaled camera pose.  The azimuth span is kept
    small (~100 deg) so consecutive photos overlap heavily, like a real sweep.
    Returns the indices of the scene photos (use them as ``photo_ids`` so the
    ArUco calibration photos are not fed to COLMAP).
    """
    import cv2
    import open3d as o3d

    rng = np.random.default_rng(seed)
    scan_path = Path(scan_dir)
    manifest = json.loads((scan_path / "manifest.json").read_text(encoding="utf-8"))
    photos: List[Dict[str, Any]] = []
    photos_file = scan_path / "photos.jsonl"
    if photos_file.exists():
        for line in photos_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                photos.append(json.loads(line))
    start_idx = max((int(p.get("index", -1)) for p in photos), default=-1) + 1

    full, _, _ = _build_scene()
    arkit_full = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(full.vertices) / arkit_scale), full.triangles
    )
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(arkit_full))

    cx, cy = width / 2.0, height / 2.0
    us, vs = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    dirs_cam = np.stack([(us - cx) / fx, (vs - cy) / fy, np.ones_like(us)], axis=-1).astype(np.float32)
    rays_cam = dirs_cam.reshape(-1, 3)
    palette = np.array(
        [[230, 60, 50], [50, 200, 80], [60, 80, 230], [240, 220, 50], [200, 70, 210], [70, 220, 220],
         [250, 140, 40], [120, 90, 60], [240, 240, 240], [30, 30, 40]], dtype=np.float32)
    cell = 0.025
    light = np.array([0.25, -0.45, 0.86], dtype=np.float32)
    light /= np.linalg.norm(light)
    scene_ids: List[int] = []
    for k in range(n_photos):
        az = math.radians(-az_span_deg / 2.0 + az_span_deg * k / max(1, n_photos - 1))
        radius = 0.76 + 0.03 * math.sin(k * 1.3)
        elev = math.radians(32.0 + 4.0 * math.sin(k * 0.7))
        target = np.array([0.0, 0.0, 0.09])
        pos = target + np.array(
            [radius * math.cos(az) * math.cos(elev), radius * math.sin(az) * math.cos(elev), radius * math.sin(elev)]
        )
        T_cv = _jitter(_look_at_cv(pos / arkit_scale, target / arkit_scale), rng, pos_sigma=0.0005, rot_deg=0.1)
        R = T_cv[:3, :3]
        t = T_cv[:3, 3]
        rw = (R @ rays_cam.T).T.astype(np.float32)
        rays = np.concatenate([np.tile(t.astype(np.float32), (len(rw), 1)), rw], axis=1)
        ans = scene.cast_rays(o3d.core.Tensor(rays, dtype=o3d.core.Dtype.Float32))
        th = ans["t_hit"].numpy()
        normals = ans["primitive_normals"].numpy()
        valid = np.isfinite(th) & (th > 0.05) & (th < 3.0)
        hit = np.where(valid[:, None], t[None, :] + th[:, None] * rw, 0.0)
        P = hit * arkit_scale  # ARKit units -> true metres
        idx = np.floor(P / cell).astype(np.int64)
        h = (idx[:, 0] * 73856093) ^ (idx[:, 1] * 19349663) ^ (idx[:, 2] * 83492791)
        h = (h ^ (h >> 13)) * 1274126177
        h = h ^ (h >> 16)
        base = palette[np.abs(h) % len(palette)]
        sub = np.floor(P / (cell / 4.0)).astype(np.int64)
        h2 = (sub[:, 0] * 92837111) ^ (sub[:, 1] * 689287499) ^ (sub[:, 2] * 283923481)
        h2 = (h2 ^ (h2 >> 15)) * 2246822519
        h2 = h2 ^ (h2 >> 13)
        base = base * np.where((np.abs(h2) % 5) < 2, 0.25, 1.0)[:, None]
        shade = np.clip(0.45 + 0.55 * (normals @ light), 0.0, 1.0)
        rgb = np.clip(base * (0.55 + 0.45 * shade[:, None]), 0, 255).astype(np.uint8).reshape(height, width, 3)
        rgb[~valid.reshape(height, width)] = (40, 40, 44)
        rgb = np.clip(rgb.astype(np.float32) + rng.normal(0, 2.5, rgb.shape), 0, 255).astype(np.uint8)
        idx_photo = start_idx + k
        rel = f"photos/{idx_photo:06d}.jpg"
        cv2.imwrite(str(scan_path / rel), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
        rec = {
            "index": idx_photo,
            "timestamp": round(300.0 + 0.5 * k, 3),
            "image": rel,
            "kind": "textured_scene",
            "imageWidth": width,
            "imageHeight": height,
            "intrinsics": [fx, fy, cx, cy],
            "transform": [float(v) for v in np.asarray(_to_arkit_gl(T_cv)).reshape(-1, order="F")],
            "trackingState": "normal",
            "cameraImageWidth": width,
            "cameraImageHeight": height,
        }
        photos.append(rec)
        scene_ids.append(idx_photo)

    photos_file.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in photos) + "\n", encoding="utf-8")
    manifest["photoCount"] = len(photos)
    (scan_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"photos_added": len(scene_ids), "photo_ids": scene_ids, "total_photos": len(photos)}


def evaluate_mesh_accuracy(report: Dict[str, Any], out_dir: Path, gt_scene: Any, gt: Dict[str, Any]) -> Dict[str, Any]:
    """Compare reconstructed vertices near the object against the true surface."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(out_dir / "lidar_mesh.stl"))
    verts = np.asarray(mesh.vertices)
    # object region (true metres): above ground, near object
    sel = (verts[:, 2] > 0.012) & (np.abs(verts[:, 0]) < 0.32) & (np.abs(verts[:, 1]) < 0.25) & (verts[:, 2] < 0.45)
    v = verts[sel]
    if len(v) == 0:
        return {"error": "no reconstructed vertices near the object"}
    d = gt_scene.compute_distance(o3d.core.Tensor(v.astype(np.float32), dtype=o3d.core.Dtype.Float32)).numpy()
    # true object extent for size check
    gt_obj = gt["obj_mesh"]
    gt_v = np.asarray(gt_obj.vertices)
    rec_extent = (v.max(axis=0) - v.min(axis=0)).tolist()
    gt_extent = (gt_v.max(axis=0) - gt_v.min(axis=0)).tolist()
    return {
        "vertices_evaluated": int(len(v)),
        "mean_error_mm": float(d.mean() * 1000),
        "rms_error_mm": float(np.sqrt(np.mean(d**2)) * 1000),
        "p50_error_mm": float(np.percentile(d, 50) * 1000),
        "p95_error_mm": float(np.percentile(d, 95) * 1000),
        "max_error_mm": float(d.max() * 1000),
        "reconstructed_extent_m": rec_extent,
        "ground_truth_extent_m": gt_extent,
        "scale_ground_truth": gt["arkit_scale"],
        "scale_estimated": report.get("calibration", {}).get("scale_used"),
        "scale_method": report.get("calibration", {}).get("method"),
    }


def run_demo(
    out_dir: str | Path, *,
    voxel_size: float = 0.005, n_frames: int = 18, noise_mm: float = 1.5,
    arkit_scale: float = 0.965, board_photos: int = 6, calibrate: bool = True,
    with_photogrammetry: bool = False, scene_photos: int = 12,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    from .reconstruct import reconstruct

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scan_dir = out / "synthetic_scan"
    log(f"[demo] generating synthetic scan ({n_frames} frames, noise {noise_mm} mm, simulated ARKit scale {arkit_scale}) …")
    info = generate_synthetic_scan(scan_dir, n_frames=n_frames, noise_m=noise_mm / 1000.0, arkit_scale=arkit_scale)
    if board_photos > 0:
        log(f"[demo] rendering {board_photos} synthetic calibration-board photos …")
        res = render_board_photos(scan_dir, arkit_scale=arkit_scale, n_photos=board_photos)
        log(f"[demo] board photos: {res['photos_added']}")
    photo_ids: Optional[List[int]] = None
    if with_photogrammetry:
        log(f"[demo] rendering {scene_photos} synthetic textured scene photos (for photogrammetry) …")
        pres = render_textured_photos(scan_dir, arkit_scale=arkit_scale, n_photos=scene_photos)
        photo_ids = pres["photo_ids"]
        log(f"[demo] textured scene photos: {pres['photos_added']} (indices {photo_ids[0]}..{photo_ids[-1]})")
    rec_out = out / "reconstruction"
    report = reconstruct(
        scan_dir, rec_out, voxel_size=voxel_size, calibrate=calibrate and board_photos > 0,
        board_center_mm=DEFAULT_CENTER_DISTANCE_MM, board_marker_mm=DEFAULT_MARKER_SIZE_MM,
        photogrammetry=with_photogrammetry, photo_ids=photo_ids, log=log,
    )
    gt_eval = dict(info["gt"])
    gt_eval["obj_mesh"] = info["obj_mesh"]
    acc = evaluate_mesh_accuracy(report, rec_out, info["gt_scene"], gt_eval)
    ph = report.get("photogrammetry") or {}
    demo_report = {
        "demo": info["gt"], "calibration": report.get("calibration"), "lidar": report.get("lidar"), "accuracy": acc,
        "photogrammetry": {k: ph.get(k) for k in ("ok", "photos_requested", "registered_images", "registered_fraction", "points3d", "mean_reprojection_error_px", "alignment", "scaled_ply") if k in ph},
    }
    (out / "demo_report.json").write_text(json.dumps(demo_report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(
        "[demo] accuracy: mean {:.2f} mm, RMS {:.2f} mm, P95 {:.2f} mm (scale {} → {:.4f})".format(
            acc.get("mean_error_mm", float("nan")), acc.get("rms_error_mm", float("nan")), acc.get("p95_error_mm", float("nan")),
            acc.get("scale_method"), acc.get("scale_estimated") or float("nan"),
        )
    )
    return demo_report
