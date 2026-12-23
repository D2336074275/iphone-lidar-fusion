"""LiDAR multi-frame TSDF fusion (Open3D)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .scan import (
    ScanData,
    depth_intrinsics,
    frame_confidence,
    frame_depth,
    transform_world_to_camera_cv,
)

DEPTH_SCALE = 5000.0  # depth conveyed as uint16 at 0.2 mm resolution


def _tracking_ok(frame: Dict[str, Any], include_limited: bool) -> bool:
    state = str(frame.get("trackingState", "normal"))
    return include_limited or state == "normal" or state == ""


def select_frames(
    scan: ScanData,
    *,
    frame_stride: int = 1,
    max_frames: int = 0,
    include_limited: bool = False,
    start: int = 0,
) -> List[Dict[str, Any]]:
    frames = [f for f in scan.frames if _tracking_ok(f, include_limited)]
    if not frames:
        frames = list(scan.frames)
    frames = frames[start:]
    if frame_stride and frame_stride > 1:
        frames = frames[::frame_stride]
    if max_frames and len(frames) > max_frames:
        # evenly subsample the trajectory
        idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in sorted(set(idx.tolist()))]
    return frames


def fuse_tsdf(
    scan: ScanData,
    out_dir: str | Path,
    *,
    voxel_size: float = 0.005,
    sdf_trunc_factor: float = 4.0,
    max_depth: float = 5.0,
    min_depth: float = 0.05,
    min_conf: int = 0,
    frame_stride: int = 1,
    max_frames: int = 0,
    start: int = 0,
    include_limited: bool = False,
    scale: float = 1.0,
    save: bool = True,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Integrate all depth frames into a TSDF volume, extract and export a mesh.

    ``scale`` multiplies the ARKit-world geometry (metres) to true metres
    (determined from calibration). The TSDF is built in ARKit units.
    """
    import open3d as o3d
    from PIL import Image

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = select_frames(
        scan, frame_stride=frame_stride, max_frames=max_frames, include_limited=include_limited, start=start
    )
    if not frames:
        raise ValueError("no frames to integrate")

    t0 = time.time()
    has_color = any(f.get("image") and (scan.path / f["image"]).exists() for f in frames)
    color_type = (
        o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        if has_color
        else o3d.pipelines.integration.TSDFVolumeColorType.NoColor
    )
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(voxel_size),
        sdf_trunc=float(voxel_size * sdf_trunc_factor),
        color_type=color_type,
    )

    integrated = 0
    skipped = 0
    for i, fr in enumerate(frames):
        try:
            dw, dh = int(fr["depthWidth"]), int(fr["depthHeight"])
            depth = frame_depth(scan, fr).astype(np.float32)
            valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
            conf = frame_confidence(scan, fr) if min_conf > 0 else None
            if conf is not None:
                valid &= conf >= min_conf
            if not valid.any():
                skipped += 1
                continue
            d_u16 = np.clip(np.rint(np.where(valid, depth, 0.0) * DEPTH_SCALE), 0, 65535).astype(np.uint16)

            # colour frame aligned to the depth map
            if has_color:
                rgb = np.zeros((dh, dw, 3), dtype=np.uint8)
                img_rel = fr.get("image") or ""
                if img_rel and (scan.path / img_rel).exists():
                    with Image.open(scan.path / img_rel) as im:
                        rgb = np.asarray(im.convert("RGB").resize((dw, dh), Image.BILINEAR), dtype=np.uint8)
                color_img = o3d.geometry.Image(np.ascontiguousarray(rgb))
            else:
                color_img = o3d.geometry.Image(np.zeros((dh, dw), dtype=np.uint8))

            depth_img = o3d.geometry.Image(np.ascontiguousarray(d_u16))
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                color_img,
                depth_img,
                depth_scale=DEPTH_SCALE,
                depth_trunc=max_depth,
                convert_rgb_to_intensity=False,
            )
            fx, fy, cx, cy = depth_intrinsics(fr)
            intr = o3d.camera.PinholeCameraIntrinsic(dw, dh, fx, fy, cx, cy)
            extrinsic = transform_world_to_camera_cv(fr)
            volume.integrate(rgbd, intr, extrinsic)
            integrated += 1
        except Exception as exc:  # noqa: BLE001
            skipped += 1
            log(f"[tsdf] frame {fr.get('index')} skipped: {exc}")
            continue
        if (i + 1) % 50 == 0:
            log(f"[tsdf] integrated {integrated}/{len(frames)} frames ({time.time()-t0:.1f}s)")

    if integrated == 0:
        raise RuntimeError("no frame could be integrated into the TSDF volume")

    log(f"[tsdf] extracting mesh from volume ({time.time()-t0:.1f}s) …")
    mesh = volume.extract_triangle_mesh()
    try:
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()
        mesh.remove_unreferenced_vertices()
    except Exception as exc:  # noqa: BLE001
        log(f"[tsdf] mesh cleanup warning: {exc}")

    # point cloud: extract from TSDF, fall back to mesh vertices
    pcd = None
    try:
        pcd = volume.extract_point_cloud()
    except Exception:  # noqa: BLE001
        pcd = o3d.geometry.PointCloud(mesh.vertices)
        pcd.colors = mesh.vertex_colors
        pcd.normals = mesh.vertex_normals

    if abs(scale - 1.0) > 1e-12:
        S = np.diag([scale, scale, scale, 1.0])
        mesh.transform(S)
        pcd.transform(S)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    if not pcd.has_normals():
        pcd.estimate_normals()

    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    area = float(mesh.get_surface_area()) if len(tris) else 0.0
    stats: Dict[str, Any] = {
        "frames_total": len(scan.frames),
        "frames_selected": len(frames),
        "frames_integrated": integrated,
        "frames_skipped": skipped,
        "vertices": int(len(verts)),
        "triangles": int(len(tris)),
        "surface_area_m2": area,
        "voxel_size_m": float(voxel_size * scale),
        "sdf_trunc_m": float(voxel_size * sdf_trunc_factor * scale),
        "max_depth_m": max_depth,
        "min_confidence": min_conf,
        "frame_stride": frame_stride,
        "scale_applied": float(scale),
        "seconds": round(time.time() - t0, 2),
        "files": {},
    }
    if len(verts):
        stats["bbox_min_m"] = verts.min(axis=0).tolist()
        stats["bbox_max_m"] = verts.max(axis=0).tolist()
        stats["extent_m"] = (verts.max(axis=0) - verts.min(axis=0)).tolist()

    if save:
        files = {
            "mesh_ply": out / "lidar_mesh.ply",
            "mesh_obj": out / "lidar_mesh.obj",
            "mesh_stl": out / "lidar_mesh.stl",
            "mesh_glb": out / "lidar_mesh.glb",
            "pointcloud_ply": out / "lidar_fused.ply",
        }
        ok = o3d.io.write_triangle_mesh(str(files["mesh_ply"]), mesh, write_vertex_colors=True, write_vertex_normals=True)
        if not ok:
            log("[tsdf] warning: PLY write reported failure")
        try:
            o3d.io.write_triangle_mesh(
                str(files["mesh_obj"]), mesh, write_vertex_colors=True, write_vertex_normals=True, write_ascii=True
            )
        except Exception as exc:  # noqa: BLE001
            log(f"[tsdf] OBJ write failed: {exc}")
        try:
            o3d.io.write_triangle_mesh(str(files["mesh_stl"]), mesh, write_ascii=False)
        except Exception as exc:  # noqa: BLE001
            log(f"[tsdf] STL write failed: {exc}")
        try:
            o3d.io.write_triangle_mesh(str(files["mesh_glb"]), mesh)
        except Exception as exc:  # noqa: BLE001
            log(f"[tsdf] GLB write failed: {exc}")
        o3d.io.write_point_cloud(str(files["pointcloud_ply"]), pcd, write_ascii=False)
        stats["files"] = {k: str(v) for k, v in files.items() if Path(v).exists()}
        stats["file_sizes"] = {k: Path(v).stat().st_size for k, v in files.items() if Path(v).exists()}
    return {"stats": stats, "mesh": mesh, "pointcloud": pcd}
