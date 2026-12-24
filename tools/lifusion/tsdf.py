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
    image_intrinsics,
    transform_cv_to_world_cv,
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


def colorize_mesh_from_frames(
    scan: ScanData,
    mesh: Any,
    frames: List[Dict[str, Any]],
    *,
    max_depth: float = 5.0,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Colour every mesh vertex by projecting it into the full-resolution RGB frames.

    The TSDF volume color layer (Open3D 0.19) only receives a 256x192 copy of the
    frame and leaves many vertices black, which looks blurry/dark.  Here each
    vertex picks the closest camera that sees it (inside the frustum and not
    hidden behind the measured depth) and takes the colour from that frame's
    1920x1440 JPEG, giving crisp per-vertex colors for free.

    Vertex coordinates are expected in ARKit world units (same as ``frames``).
    """
    from PIL import Image

    t0 = time.time()
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    n = len(vertices)
    if n == 0:
        return {"colored": 0, "total": 0}
    best_dist2 = np.full(n, np.inf, dtype=np.float64)
    best_rgb = np.zeros((n, 3), dtype=np.uint8)
    used = 0
    margin = 8
    for fr in frames:
        img_rel = fr.get("image") or ""
        img_path = scan.path / img_rel if img_rel else None
        if img_path is None or not img_path.exists():
            continue
        W, H = int(fr["imageWidth"]), int(fr["imageHeight"])
        try:
            T = transform_cv_to_world_cv(fr)
            fx, fy, cx, cy = image_intrinsics(fr)
        except Exception:  # noqa: BLE001
            continue
        R, C = T[:3, :3], T[:3, 3]
        pc = (vertices - C) @ R  # world -> camera (OpenCV: +Z forward)
        z = pc[:, 2]
        u = fx * pc[:, 0] / z + cx
        v = fy * pc[:, 1] / z + cy
        inside = (z > 0.08) & (z < max_depth) & (u >= margin) & (u < W - margin) & (v >= margin) & (v < H - margin)
        idx = np.flatnonzero(inside)
        if idx.size == 0:
            continue
        # Occlusion test using the measured (low-res) depth map.
        try:
            depth = frame_depth(scan, fr)
            dh, dw = depth.shape
            du = np.clip((u[idx] * dw / W).astype(np.int32), 0, dw - 1)
            dv = np.clip((v[idx] * dh / H).astype(np.int32), 0, dh - 1)
            dz = depth[dv, du]
            vis = np.isfinite(dz) & (dz > 0.0) & (z[idx] <= dz * 1.06 + 0.03)
            idx = idx[vis]
        except Exception:  # noqa: BLE001
            pass
        if idx.size == 0:
            continue
        d2 = z[idx] ** 2
        closer = d2 < best_dist2[idx]
        idx = idx[closer]
        if idx.size == 0:
            continue
        try:
            with Image.open(img_path) as im:
                rgb = np.asarray(im.convert("RGB"))
            if rgb.shape[0] != H or rgb.shape[1] != W:
                rgb = np.asarray(Image.fromarray(rgb).resize((W, H), Image.BILINEAR))
        except Exception:  # noqa: BLE001
            continue
        ui = np.clip(np.rint(u[idx]).astype(np.int32), 0, W - 1)
        vi = np.clip(np.rint(v[idx]).astype(np.int32), 0, H - 1)
        best_rgb[idx] = rgb[vi, ui]
        best_dist2[idx] = d2[closer]
        used += 1

    seen = np.isfinite(best_dist2)
    n_seen = int(seen.sum())
    if n_seen:
        fill = np.median(best_rgb[seen].astype(np.float32), axis=0).astype(np.uint8)
    else:
        fill = np.array([150, 150, 150], dtype=np.uint8)
    best_rgb[~seen] = fill
    import open3d as o3d

    mesh.vertex_colors = o3d.utility.Vector3dVector(best_rgb.astype(np.float64) / 255.0)
    log(f"[tsdf] colourised {n_seen}/{n} vertices from {used} frames ({time.time()-t0:.1f}s)")
    return {"colored": n_seen, "total": n, "frames_used": used, "seconds": round(time.time() - t0, 2)}


def fuse_tsdf(
    scan: ScanData,
    out_dir: str | Path,
    *,
    voxel_size: float = 0.005,
    sdf_trunc_factor: float = 4.0,
    max_depth: float = 5.0,
    min_depth: float = 0.05,
    min_conf: int = 0,
    edge_filter: float = 0.0,
    smooth_iters: int = 0,
    min_cluster_tris: int = 0,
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
    integrated_frames: List[Dict[str, Any]] = []
    for i, fr in enumerate(frames):
        try:
            dw, dh = int(fr["depthWidth"]), int(fr["depthHeight"])
            depth = frame_depth(scan, fr).astype(np.float32)
            valid = np.isfinite(depth) & (depth > min_depth) & (depth < max_depth)
            conf = frame_confidence(scan, fr) if min_conf > 0 else None
            if conf is not None:
                valid &= conf >= min_conf
            if edge_filter and edge_filter > 0:
                # Flying pixels live on depth edges: drop any pixel whose 3x3
                # neighbourhood spans a depth jump >= edge_filter (metres).
                from scipy.ndimage import maximum_filter, minimum_filter

                nb_ok = minimum_filter(valid.astype(np.uint8), size=3, mode="constant", cval=0) > 0
                dmax = maximum_filter(np.where(valid, depth, 0.0), size=3, mode="constant", cval=0.0)
                dmin = minimum_filter(np.where(valid, depth, 1e6), size=3, mode="constant", cval=1e6)
                valid = nb_ok & ((dmax - dmin) < edge_filter)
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
            integrated_frames.append(fr)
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

    # Drop small floating islands left by noisy/no-confidence depth samples.
    cluster_stats: Dict[str, Any] = {}
    if min_cluster_tris and min_cluster_tris > 0 and len(mesh.triangles):
        try:
            tri_clusters, cluster_n_tris, cluster_area = mesh.cluster_connected_triangles()
            tri_clusters = np.asarray(tri_clusters)
            cluster_n_tris = np.asarray(cluster_n_tris)
            keep = cluster_n_tris >= int(min_cluster_tris)
            keep_mask = keep[tri_clusters]
            removed = int((~keep_mask).sum())
            mesh.remove_triangles_by_mask(~keep_mask)
            mesh.remove_unreferenced_vertices()
            cluster_stats = {
                "clusters_before": int(len(cluster_n_tris)),
                "clusters_kept": int(keep.sum()),
                "triangles_removed": removed,
            }
            log(f"[tsdf] cluster filter: kept {int(keep.sum())}/{len(cluster_n_tris)} clusters, removed {removed} tiny triangles")
        except Exception as exc:  # noqa: BLE001
            log(f"[tsdf] cluster filter warning: {exc}")

    if smooth_iters and smooth_iters > 0 and len(mesh.vertices):
        try:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=int(smooth_iters), lambda_filter=0.5, mu=-0.53)
            log(f"[tsdf] Taubin smoothing x{smooth_iters}")
        except Exception as exc:  # noqa: BLE001
            log(f"[tsdf] smoothing warning: {exc}")

    # High-resolution per-vertex colours projected from the saved 1920x1440
    # frames.  This replaces the dark/blurry colour layer produced by Open3D's
    # 256x192 depth-resolution colour integration.
    color_stats: Dict[str, Any] = {}
    if has_color and len(mesh.vertices):
        try:
            color_stats = colorize_mesh_from_frames(scan, mesh, integrated_frames, max_depth=max_depth, log=log)
        except Exception as exc:  # noqa: BLE001
            log(f"[tsdf] colour projection warning: {exc}")

    # Point cloud = the coloured mesh surface samples (vertices + normals).
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(mesh.vertices)))
    if mesh.has_vertex_colors():
        pcd.colors = mesh.vertex_colors
    if mesh.has_vertex_normals():
        pcd.normals = mesh.vertex_normals
    else:
        pcd.estimate_normals()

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
        "edge_filter_m": float(edge_filter),
        "smooth_iters": int(smooth_iters),
        "min_cluster_tris": int(min_cluster_tris),
        "cluster_filter": cluster_stats,
        "frame_stride": frame_stride,
        "scale_applied": float(scale),
        "seconds": round(time.time() - t0, 2),
        "color": color_stats,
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
