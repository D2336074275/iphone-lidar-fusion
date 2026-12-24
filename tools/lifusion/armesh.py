"""ARKit scene-reconstruction mesh (ARMeshAnchor snapshot) reader and exporter.

While scanning, ARKit's own SLAM fuses the LiDAR depth into world-anchored
``ARMeshAnchor`` chunks.  Since app v1.6 the iOS side snapshots those anchors when
a scan stops:

* ``mesh.jsonl`` — one JSON object per anchor::

      {"id": "UUID", "transform": [16 doubles, column-major local->world],
       "vertexCount": N, "faceCount": F,
       "vertexFile": "mesh/<UUID>.v.f32", "indexFile": "mesh/<UUID>.i.u32"}

* ``mesh/<UUID>.v.f32`` — little-endian Float32 xyz per vertex (anchor-local metres)
* ``mesh/<UUID>.i.u32`` — little-endian UInt32 triangle indices (3 per triangle)

Using ARKit's fused mesh avoids the ghosting/drift of integrating per-frame depth
ourselves with approximate poses: the geometry is already in a single consistent
ARKit-world frame.  We only need to add colour (projected from the 12 MP photos or
the full-res frame images with the saved poses) and apply the optional metric scale.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from .scan import ScanData
from .tsdf import colorize_mesh_from_frames, select_frames


def mesh_file(scan_dir: str | Path) -> Path:
    return Path(scan_dir) / "mesh.jsonl"


def has_armesh(scan_dir: str | Path) -> bool:
    """True if the scan folder carries at least one ARKit mesh anchor snapshot."""
    p = mesh_file(scan_dir)
    try:
        if not p.exists() or p.stat().st_size == 0:
            return False
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip():
                return True
    except OSError:
        return False
    return False


def load_armesh(scan: ScanData, *, log: Callable[[str], None] = print) -> Tuple[Any, Dict[str, Any]]:
    """Concatenate all ARMeshAnchor snapshots into one Open3D mesh in ARKit world metres.

    Returns ``(mesh, load_stats)``.
    """
    import open3d as o3d

    mp = mesh_file(scan.path)
    if not mp.exists():
        raise FileNotFoundError("scan has no ARKit mesh snapshot (mesh.jsonl)")
    all_v: List[np.ndarray] = []
    all_t: List[np.ndarray] = []
    base = 0
    anchors = 0
    skipped = 0
    raw_vertices = 0
    raw_triangles = 0
    for line_no, line in enumerate(mp.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            T = np.asarray(rec["transform"], dtype=np.float64).reshape(4, 4).T  # column-major -> row-major
            vk = np.fromfile(scan.path / rec["vertexFile"], dtype="<f4").astype(np.float64)
            ik = np.fromfile(scan.path / rec["indexFile"], dtype="<u4").astype(np.int64)
            v = vk.reshape(-1, 3)
            idx = ik.reshape(-1, 3)
        except Exception as exc:  # noqa: BLE001
            skipped += 1
            log(f"[armesh] line {line_no}: skipped unreadable anchor ({exc})")
            continue
        if v.size == 0 or idx.size == 0:
            skipped += 1
            continue
        if idx.min() < 0 or idx.max() >= len(v):
            # drop out-of-range triangles rather than failing the whole anchor
            ok = (idx >= 0).all(axis=1) & (idx < len(v)).all(axis=1)
            idx = idx[ok]
            if idx.size == 0:
                skipped += 1
                continue
        v_world = v @ T[:3, :3].T + T[:3, 3]
        all_v.append(v_world)
        all_t.append(idx + base)
        base += len(v_world)
        anchors += 1
        raw_vertices += len(v_world)
        raw_triangles += len(idx)

    if not all_v:
        raise RuntimeError("ARKit mesh snapshots contain no usable geometry")
    V = np.concatenate(all_v, axis=0)
    F = np.concatenate(all_t, axis=0)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(V.astype(np.float64)),
        o3d.utility.Vector3iVector(F.astype(np.int32)),
    )
    try:
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()
        mesh.remove_unreferenced_vertices()
    except Exception as exc:  # noqa: BLE001
        log(f"[armesh] mesh cleanup warning: {exc}")
    stats = {
        "anchors": anchors,
        "anchors_skipped": skipped,
        "raw_vertices": int(raw_vertices),
        "raw_triangles": int(raw_triangles),
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.triangles)),
    }
    return mesh, stats


def _export_bundle(out: Path, mesh: Any, pcd: Any, scale: float, log: Callable[[str], None]) -> Tuple[Any, Any, Dict[str, str]]:
    """Apply metric scale and write the same artifact set as the TSDF path."""
    import open3d as o3d

    if abs(scale - 1.0) > 1e-12:
        S = np.diag([scale, scale, scale, 1.0])
        mesh.transform(S)
        pcd.transform(S)
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    if not pcd.has_normals():
        pcd.estimate_normals()

    files = {
        "mesh_ply": out / "lidar_mesh.ply",
        "mesh_obj": out / "lidar_mesh.obj",
        "mesh_stl": out / "lidar_mesh.stl",
        "mesh_glb": out / "lidar_mesh.glb",
        "pointcloud_ply": out / "lidar_fused.ply",
    }
    try:
        ok = o3d.io.write_triangle_mesh(
            str(files["mesh_ply"]), mesh, write_vertex_colors=True, write_vertex_normals=True
        )
        if not ok:
            log("[armesh] warning: PLY write reported failure")
    except Exception as exc:  # noqa: BLE001
        log(f"[armesh] PLY write failed: {exc}")
    try:
        o3d.io.write_triangle_mesh(
            str(files["mesh_obj"]), mesh, write_vertex_colors=True, write_vertex_normals=True, write_ascii=True
        )
    except Exception as exc:  # noqa: BLE001
        log(f"[armesh] OBJ write failed: {exc}")
    try:
        o3d.io.write_triangle_mesh(str(files["mesh_stl"]), mesh, write_ascii=False)
    except Exception as exc:  # noqa: BLE001
        log(f"[armesh] STL write failed: {exc}")
    try:
        o3d.io.write_triangle_mesh(str(files["mesh_glb"]), mesh)
    except Exception as exc:  # noqa: BLE001
        log(f"[armesh] GLB write failed: {exc}")
    try:
        o3d.io.write_point_cloud(str(files["pointcloud_ply"]), pcd, write_ascii=False)
    except Exception as exc:  # noqa: BLE001
        log(f"[armesh] point cloud write failed: {exc}")
    return mesh, pcd, {k: str(v) for k, v in files.items() if Path(v).exists()}


def fuse_armesh(
    scan: ScanData,
    out_dir: str | Path,
    *,
    min_cluster_tris: int = 0,
    smooth_iters: int = 0,
    max_depth: float = 5.0,
    scale: float = 1.0,
    skip_color_frames: int = 3,
    save: bool = True,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Load ARKit's fused mesh, clean it, project colours and export like ``fuse_tsdf``."""
    import open3d as o3d

    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mesh, load_stats = load_armesh(scan, log=log)
    log(
        f"[armesh] ARKit mesh: {load_stats['anchors']} anchors, "
        f"{load_stats['raw_vertices']} vertices/{load_stats['raw_triangles']} triangles "
        f"→ cleaned {len(mesh.vertices)} vertices/{len(mesh.triangles)} triangles"
    )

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
            log(
                f"[armesh] cluster filter: kept {int(keep.sum())}/{len(cluster_n_tris)} clusters, "
                f"removed {removed} tiny triangles"
            )
        except Exception as exc:  # noqa: BLE001
            log(f"[armesh] cluster filter warning: {exc}")

    if smooth_iters and smooth_iters > 0 and len(mesh.vertices):
        try:
            mesh = mesh.filter_smooth_taubin(number_of_iterations=int(smooth_iters), lambda_filter=0.5, mu=-0.53)
            log(f"[armesh] Taubin smoothing x{smooth_iters}")
        except Exception as exc:  # noqa: BLE001
            log(f"[armesh] smoothing warning: {exc}")

    frames = select_frames(scan, frame_stride=1, max_frames=0, include_limited=False, start=max(0, int(skip_color_frames)))
    color_frames = [f for f in frames if f.get("image") and (scan.path / f["image"]).exists()]
    color_stats: Dict[str, Any] = {}
    if color_frames and len(mesh.vertices):
        try:
            color_stats = colorize_mesh_from_frames(scan, mesh, color_frames, max_depth=max_depth, log=log)
        except Exception as exc:  # noqa: BLE001
            log(f"[armesh] colour projection warning: {exc}")

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(mesh.vertices)))
    if mesh.has_vertex_colors():
        pcd.colors = mesh.vertex_colors

    if save:
        mesh, pcd, files = _export_bundle(out, mesh, pcd, scale, log)
    else:
        if abs(scale - 1.0) > 1e-12:
            S = np.diag([scale, scale, scale, 1.0])
            mesh.transform(S)
            pcd.transform(S)
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        files = {}

    verts = np.asarray(mesh.vertices)
    tris = np.asarray(mesh.triangles)
    area = float(mesh.get_surface_area()) if len(tris) else 0.0
    stats: Dict[str, Any] = {
        "source": "arkit_mesh",
        "anchors": load_stats["anchors"],
        "anchors_skipped": load_stats["anchors_skipped"],
        "raw_vertices": load_stats["raw_vertices"],
        "raw_triangles": load_stats["raw_triangles"],
        "frames_total": len(scan.frames),
        "frames_selected": len(frames),
        "frames_integrated": len(frames),
        "frames_skipped": 0,
        "vertices": int(len(verts)),
        "triangles": int(len(tris)),
        "surface_area_m2": area,
        "max_depth_m": max_depth,
        "smooth_iters": int(smooth_iters),
        "min_cluster_tris": int(min_cluster_tris),
        "cluster_filter": cluster_stats,
        "scale_applied": float(scale),
        "seconds": round(time.time() - t0, 2),
        "color": color_stats,
        "files": files,
    }
    if len(verts):
        stats["bbox_min_m"] = verts.min(axis=0).tolist()
        stats["bbox_max_m"] = verts.max(axis=0).tolist()
        stats["extent_m"] = (verts.max(axis=0) - verts.min(axis=0)).tolist()
    if save:
        stats["file_sizes"] = {k: Path(v).stat().st_size for k, v in files.items() if Path(v).exists()}
    return {"stats": stats, "mesh": mesh, "pointcloud": pcd}
