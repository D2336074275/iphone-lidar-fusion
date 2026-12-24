"""End-to-end reconstruction orchestration."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .calibration import (
    DEFAULT_CENTER_DISTANCE_MM,
    DEFAULT_MARKER_SIZE_MM,
    estimate_scale,
)
from .armesh import fuse_armesh, has_armesh
from .photogrammetry import run_colmap_sparse
from .scan import ScanData
from .tsdf import fuse_tsdf


def _rescale_ply(src: Path, dst: Path, scale: float) -> bool:
    try:
        import open3d as o3d

        pcd = o3d.io.read_point_cloud(str(src))
        if len(pcd.points) == 0:
            return False
        pcd.scale(float(scale), center=(0.0, 0.0, 0.0))
        o3d.io.write_point_cloud(str(dst), pcd, write_ascii=False)
        return True
    except Exception:  # noqa: BLE001
        return False


def reconstruct(
    scan_dir: str | Path,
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
    calibrate: bool = False,
    board_center_mm: Optional[float] = None,
    board_marker_mm: Optional[float] = None,
    calib_max_photos: int = 0,
    calib_stride: int = 1,
    scale_override: Optional[float] = None,
    photogrammetry: bool = True,
    photo_ids: Optional[List[int]] = None,
    photo_stride: int = 1,
    max_photos: int = 0,
    matcher: str = "auto",
    sift_max_size: int = 2400,
    sift_max_features: int = 8192,
    source: str = "auto",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    t_all = time.time()
    scan = ScanData.load(scan_dir)
    verification = scan.verify()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mp = scan.manifest
    log(
        f"[scan] {mp.get('name') or scan.path.name}: {len(scan.frames)} frames, {len(scan.photos)} photos, "
        f"{mp.get('depthWidth')}x{mp.get('depthHeight')} depth, device={mp.get('deviceModel')}"
    )
    if not verification["ok"]:
        raise RuntimeError("scan verification failed: " + "; ".join(verification["errors"][:6]))
    for w in verification["warnings"][:6]:
        log(f"[scan] warning: {w}")

    report: Dict[str, Any] = {
        "schema": "lifusion.report/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scan": {
            "path": str(scan.path),
            "scan_id": mp.get("scanId"),
            "name": mp.get("name"),
            "device": mp.get("deviceModel"),
            "ios": mp.get("systemVersion"),
            "frames": len(scan.frames),
            "photos": len(scan.photos),
            "verification": verification,
        },
        "settings": {
            "voxel_size": voxel_size,
            "sdf_trunc_factor": sdf_trunc_factor,
            "max_depth": max_depth,
            "min_depth": min_depth,
            "min_conf": min_conf,
            "edge_filter": edge_filter,
            "smooth_iters": smooth_iters,
            "min_cluster_tris": min_cluster_tris,
            "frame_stride": frame_stride,
            "max_frames": max_frames,
            "include_limited": include_limited,
            "photogrammetry": photogrammetry,
            "source": source,
        },
        "warnings": [],
    }

    # ---------------- 1. metric scale ----------------
    scale = 1.0
    calib: Dict[str, Any] = {"method": "none", "scale": 1.0}
    center_mm = float(board_center_mm) if board_center_mm is not None else DEFAULT_CENTER_DISTANCE_MM
    marker_mm = float(board_marker_mm) if board_marker_mm is not None else DEFAULT_MARKER_SIZE_MM
    if scale_override is not None:
        scale = float(scale_override)
        calib = {"method": "override", "scale": scale}
        log(f"[calib] manual scale override: {scale:.6f}")
    elif calibrate:
        log("[calib] detecting ArUco calibration board in high-resolution photos …")
        try:
            calib = estimate_scale(
                scan, marker_size_mm=marker_mm, center_distance_mm=center_mm,
                max_photos=calib_max_photos, stride=calib_stride, log=log,
            )
        except Exception as exc:  # noqa: BLE001
            calib = {"method": "none", "scale": None, "error": str(exc)}
            log(f"[calib] failed: {exc}")
        if calib.get("scale"):
            scale = float(calib["scale"])
            log(f"[calib] scale = {scale:.6f} ({calib.get('method')}) — ARKit units x scale = true metres")
            if not (0.80 <= scale <= 1.25):
                report["warnings"].append(
                    f"calibration scale {scale:.4f} is far from 1.0; double-check board centre distance and marker size"
                )
        else:
            report["warnings"].append(
                "calibration board was not usable (" + str(calib.get("reason") or calib.get("error") or "unknown") + "); using scale 1.0"
            )
    else:
        report["warnings"].append(
            "no metric calibration requested: ARKit units treated as metres. Use --calibrate with the printed board for verified millimetres."
        )
    calib["scale_used"] = scale
    calib["board_center_mm"] = center_mm
    calib["board_marker_mm"] = marker_mm
    report["calibration"] = calib

    # ---------------- 2. geometry: ARKit fused mesh (preferred) or per-frame TSDF ----------------
    use_armesh = source in ("auto", "mesh") and has_armesh(scan.path)
    if source == "mesh" and not use_armesh:
        report["ok"] = False
        report["error"] = "source=mesh requested but the scan has no ARKit mesh snapshot (mesh.jsonl)"
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError(report["error"])
    tsdf: Optional[Dict[str, Any]] = None
    if use_armesh:
        log("[lidar] using ARKit scene-reconstruction mesh (ARMeshAnchor snapshots) + colour projection …")
        try:
            tsdf = fuse_armesh(
                scan, out,
                min_cluster_tris=min_cluster_tris, smooth_iters=smooth_iters,
                max_depth=max_depth, scale=scale, log=log,
            )
            report["lidar"] = tsdf["stats"]
            report["lidar"]["source"] = "arkit_mesh"
            log(
                f"[lidar] mesh: {tsdf['stats']['vertices']} vertices, {tsdf['stats']['triangles']} triangles, "
                f"{tsdf['stats']['surface_area_m2']:.4f} m², {tsdf['stats']['seconds']}s"
            )
        except Exception as exc:  # noqa: BLE001
            if source == "mesh":
                report["ok"] = False
                report["error"] = f"ARKit mesh reconstruction failed: {exc}"
                (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                raise
            log(f"[lidar] ARKit mesh path failed ({exc}); falling back to TSDF")
            report["warnings"].append("ARKit mesh export was unusable; fell back to TSDF: " + str(exc))
            use_armesh = False

    if not use_armesh:
        log(f"[lidar] TSDF fusion: voxel={voxel_size*1000:.1f} mm, sdf_trunc={voxel_size*sdf_trunc_factor*1000:.1f} mm …")
        try:
            tsdf = fuse_tsdf(
                scan, out,
                voxel_size=voxel_size, sdf_trunc_factor=sdf_trunc_factor,
                max_depth=max_depth, min_depth=min_depth, min_conf=min_conf,
                edge_filter=edge_filter,
                smooth_iters=smooth_iters, min_cluster_tris=min_cluster_tris,
                frame_stride=frame_stride, max_frames=max_frames, start=start,
                include_limited=include_limited, scale=scale, log=log,
            )
        except Exception as exc:  # noqa: BLE001
            report["ok"] = False
            report["error"] = f"LiDAR TSDF fusion failed: {exc}"
            (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            raise
        report["lidar"] = tsdf["stats"]
        report["lidar"]["source"] = "tsdf"
        log(
            f"[lidar] mesh: {tsdf['stats']['vertices']} vertices, {tsdf['stats']['triangles']} triangles, "
            f"{tsdf['stats']['surface_area_m2']:.4f} m², {tsdf['stats']['seconds']}s"
        )

    # ---------------- 3. photogrammetry ----------------
    if photogrammetry:
        if len(scan.photos) >= 2:
            log("[photo] high-resolution photogrammetry (pycolmap, CPU) …")
            try:
                meta = run_colmap_sparse(
                    scan, out, max_photos=max_photos, stride=photo_stride, photo_ids=photo_ids, matcher=matcher,
                    max_image_size=sift_max_size, sift_max_features=sift_max_features, log=log,
                )
            except Exception as exc:  # noqa: BLE001
                meta = {"ok": False, "error": str(exc)}
                log(f"[photo] failed: {exc}")
            if meta.get("ok"):
                # apply the metric scale factor to the aligned sparse cloud + camera poses
                src_ply = meta.get("sparse_ply_arkit")
                if src_ply and Path(src_ply).exists():
                    dst_ply = out / "photo_sparse.ply"
                    if _rescale_ply(Path(src_ply), dst_ply, scale):
                        meta["scaled_ply"] = str(dst_ply)
                for cam in meta.get("cameras", []):
                    T = cam["transform_arkit_cv"]
                    for r in range(3):
                        T[r][3] *= scale
                    cam["transform_world_m"] = T
                meta["scale_applied"] = scale
                (out / "photogrammetry.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                log(
                    f"[photo] registered {meta['registered_images']}/{meta['photos_requested']} photos, "
                    f"{meta['points3d']} sparse points; alignment RMS {meta['alignment']['rms_m']*1000:.1f} mm"
                )
            else:
                report["warnings"].append("photogrammetry did not produce a model: " + str(meta.get("error")))
            report["photogrammetry"] = {k: v for k, v in meta.items() if k not in ("cameras", "cameras_by_id")}
        else:
            report["photogrammetry"] = {"ok": False, "error": "fewer than 2 high-resolution photos in scan"}
            report["warnings"].append("scan has fewer than 2 high-resolution photos; photogrammetry skipped")
    else:
        report["photogrammetry"] = {"ok": False, "error": "disabled"}

    # ---------------- 4. outputs & report ----------------
    files = {}
    for p in sorted(out.iterdir()):
        if p.is_file() and p.name != "report.json":
            files[p.name] = {"bytes": p.stat().st_size}
    report["outputs"] = files
    report["ok"] = True
    report["seconds"] = round(time.time() - t_all, 2)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[done] outputs in {out} ({report['seconds']}s)")
    return report
