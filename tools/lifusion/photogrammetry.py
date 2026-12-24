"""Photogrammetry with PyCOLMAP (CPU) and alignment to the ARKit world frame.

Pipeline (all local, no GPU required):

1. Copy the selected 12 MP photos into a COLMAP workspace and run SIFT
   extraction on CPU (pycolmap wheels do not ship CUDA).
2. Match features (exhaustive for small sets, sequential otherwise) and run
   incremental SfM.  Intrinsics are initialised from ARKit so the solver does
   not have to guess the focal length from scratch.
3. Recover the similarity transform (scale + rotation + translation) between
   the COLMAP gauge and the ARKit world using camera centres of the registered
   photos, then express the sparse cloud and camera poses in ARKit coordinates
   (metres, ARKit world axes).  Metric calibration is applied later by the
   reconstruction pipeline.

The sparse cloud is what makes the result more than LiDAR: it carries 12 MP
detail (finer relief, sharp object boundaries) and is exported as a separate
layer / mesh alongside the fused LiDAR mesh.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .scan import ScanData, transform_cv_to_world_cv


# --------------------------------------------------------------------------- #
# Small geometry / IO helpers
# --------------------------------------------------------------------------- #
def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True) -> Tuple[float, np.ndarray, np.ndarray]:
    """Similarity transform mapping src -> dst: dst ~= s * R @ src + t."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n, dim = src.shape
    if n < 3 or dst.shape != src.shape:
        raise ValueError("need at least 3 correspondences of the same dimension")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = (xd.T @ xs) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[dim - 1, dim - 1] = -1.0
    R = U @ S @ Vt
    if with_scale:
        var_s = float(np.mean(np.sum(xs**2, axis=1)))
        s = float(np.sum(D * np.diag(S)) / var_s) if var_s > 1e-15 else 1.0
    else:
        s = 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def _apply_similarity(points: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return (s * (R @ np.asarray(points, dtype=np.float64).T)).T + t


def _write_ply(path: Path, xyz: np.ndarray, rgb: Optional[np.ndarray] = None) -> None:
    xyz = np.asarray(xyz, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(f"element vertex {len(xyz)}\n".encode())
        f.write(b"property float x\nproperty float y\nproperty float z\n")
        if rgb is not None:
            f.write(b"property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write(b"end_header\n")
        if rgb is not None:
            cols = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255).astype(np.uint8)
            rec = np.empty(len(xyz), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
            rec["r"], rec["g"], rec["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
            f.write(rec.tobytes())
        else:
            f.write(xyz.astype("<f4").tobytes())


def _select_photo_indices(
    scan: ScanData, *, max_photos: int = 0, stride: int = 1, photo_ids: Optional[List[int]] = None
) -> List[int]:
    photos = scan.photos
    if photo_ids:
        wanted = set(photo_ids)
        idx = [i for i, p in enumerate(photos) if p.get("index") in wanted or i in wanted]
    else:
        idx = list(range(len(photos)))
    idx = idx[:: max(1, stride)]
    if max_photos and len(idx) > max_photos:
        sel = np.linspace(0, len(idx) - 1, max_photos).round().astype(int)
        idx = [idx[i] for i in sorted(set(sel.tolist()))]
    return idx


# --------------------------------------------------------------------------- #
# Main routine
# --------------------------------------------------------------------------- #
def run_colmap_sparse(
    scan: ScanData,
    out_dir: str | Path,
    *,
    max_photos: int = 0,
    stride: int = 1,
    matcher: str = "auto",
    max_image_size: int = 2400,
    sift_max_features: int = 16384,
    outlier_m: float = 0.08,
    photo_ids: Optional[List[int]] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Run CPU SfM on the high-resolution photos and align the result to ARKit."""
    import pycolmap

    t0 = time.time()
    out = Path(out_dir)
    work = out / "colmap"
    img_dir = work / "images"
    sparse_dir = work / "sparse"
    # Fresh workspace each run (small: db + copies of selected photos)
    if work.exists():
        shutil.rmtree(work)
    img_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    db_path = work / "database.db"

    photos = scan.photos
    sel = _select_photo_indices(scan, max_photos=max_photos, stride=stride, photo_ids=photo_ids)
    if len(sel) < 2:
        return {"ok": False, "error": "need at least 2 high-resolution photos for photogrammetry", "photos": len(sel)}

    name_to_photo: Dict[str, Dict[str, Any]] = {}
    names: List[str] = []
    missing = 0
    for k, pi in enumerate(sel):
        ph = photos[pi]
        rel = str(ph.get("image") or "")
        src = scan.path / rel
        if not rel or not src.exists():
            missing += 1
            continue
        ext = Path(rel).suffix.lower() or ".jpg"
        name = f"p_{k:05d}{ext}"
        try:
            os_link = img_dir / name
            try:
                os_link.hardlink_to(src)
            except Exception:  # noqa: BLE001 - cross-device / unsupported
                shutil.copy2(src, os_link)
        except Exception as exc:  # noqa: BLE001
            log(f"[photo] skip {rel}: {exc}")
            missing += 1
            continue
        names.append(name)
        name_to_photo[name] = ph
    if len(names) < 2:
        return {"ok": False, "error": "fewer than 2 readable photos", "photos": 0}

    # Intrinsics of the first usable photo; ARKit gives one consistent camera.
    ph0 = name_to_photo[names[0]]
    fx, fy, cx, cy = [float(v) for v in ph0["intrinsics"]]
    f0 = 0.5 * (fx + fy)
    W0, H0 = int(ph0["imageWidth"]), int(ph0["imageHeight"])
    varying = any(
        abs(float(p["intrinsics"][0]) - fx) > 0.5 or int(p["imageWidth"]) != W0 or int(p["imageHeight"]) != H0
        for p in name_to_photo.values()
    )
    log(f"[photo] {len(names)} photos ({missing} missing), {W0}x{H0}, f0={f0:.1f}px, varying intrinsics={varying}")

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    if not varying:
        reader.camera_params = f"{f0:.4f},{cx:.4f},{cy:.4f},0"
        camera_mode = pycolmap.CameraMode.SINGLE
    else:
        camera_mode = pycolmap.CameraMode.AUTO

    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.use_gpu = False
    ext_opts.max_image_size = int(max_image_size)
    try:
        ext_opts.sift.max_num_features = int(sift_max_features)
        # Low-texture scenes (pastel/plain objects) yield few keypoints at the
        # COLMAP default peak_threshold (0.0067).  Using a lower threshold
        # extracts weaker but still valid corners, which greatly helps sparse
        # real-device photos register.
        ext_opts.sift.peak_threshold = 0.002
    except Exception:  # noqa: BLE001
        pass

    log("[photo] extracting SIFT features …")
    pycolmap.extract_features(
        db_path, img_dir, image_names=names, camera_mode=camera_mode,
        reader_options=reader, extraction_options=ext_opts, device=pycolmap.Device.cpu,
    )

    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.use_gpu = False
    try:
        match_opts.sift.max_ratio = 0.8
        match_opts.sift.cross_check = True
    except Exception:  # noqa: BLE001
        pass
    match_opts.guided_matching = True

    use_exhaustive = matcher == "exhaustive" or (matcher == "auto" and len(names) <= 70)
    if use_exhaustive:
        log(f"[photo] matching (exhaustive) {len(names)} images …")
        pycolmap.match_exhaustive(db_path, matching_options=match_opts, device=pycolmap.Device.cpu)
    else:
        log(f"[photo] matching (sequential, overlap 10) {len(names)} images …")
        seq = pycolmap.SequentialPairingOptions()
        seq.overlap = 10
        seq.quadratic_overlap = True
        seq.loop_detection = False
        pycolmap.match_sequential(db_path, matching_options=match_opts, pairing_options=seq, device=pycolmap.Device.cpu)

    log("[photo] incremental mapping (CPU, this can take a while) …")
    map_opts = pycolmap.IncrementalPipelineOptions()
    map_opts.multiple_models = False
    map_opts.ba_refine_principal_point = False
    map_opts.ba_refine_focal_length = True
    map_opts.ba_refine_extra_params = True
    map_opts.min_num_matches = 15
    map_opts.init_num_trials = 200
    map_opts.random_seed = 0

    reconstructions = pycolmap.incremental_mapping(db_path, img_dir, sparse_dir, options=map_opts)
    if isinstance(reconstructions, dict):
        recs = list(reconstructions.values())
    else:
        recs = list(reconstructions)
    if not recs:
        return {
            "ok": False,
            "error": "COLMAP could not reconstruct any model (not enough overlap/texture)",
            "photos": len(names),
            "seconds": round(time.time() - t0, 1),
        }
    rec = max(recs, key=lambda r: r.num_reg_images())
    log(f"[photo] registered {rec.num_reg_images()}/{len(names)} images, {len(rec.points3D)} 3D points")

    # save best sparse model
    model_dir = work / "best_model"
    model_dir.mkdir(exist_ok=True)
    try:
        rec.write(str(model_dir))
    except Exception as exc:  # noqa: BLE001
        log(f"[photo] warning: could not write sparse model: {exc}")

    # ---------------- collect registered cameras in COLMAP world ----------------
    cols = []
    centers = []
    for img_id in rec.reg_image_ids():
        im = rec.images[img_id]
        T_cw = np.asarray(im.cam_from_world().matrix(), dtype=np.float64)
        if T_cw.shape == (3, 4):
            pose = np.vstack([T_cw, [0, 0, 0, 1]])
        else:
            pose = T_cw
        R_cw = pose[:3, :3]
        t_cw = pose[:3, 3]
        C = -R_cw.T @ t_cw
        cols.append({"name": im.name, "center": C.tolist(), "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist()})
        centers.append(C)

    # ---------------- ARKit camera centres for the same photos ----------------
    src_pts, dst_pts, paired = [], [], []
    for c in cols:
        ph = name_to_photo.get(c["name"])
        if ph is None:
            continue
        T = transform_cv_to_world_cv(ph)
        src_pts.append(c["center"])
        dst_pts.append(T[:3, 3])
        paired.append(c["name"])
    n_pairs = len(paired)
    if n_pairs < 3:
        return {
            "ok": False,
            "error": f"only {n_pairs} registered photos have an ARKit pose; need >=3 to align",
            "registered_images": rec.num_reg_images(),
            "photos": len(names),
        }
    src_pts = np.asarray(src_pts, dtype=np.float64)
    dst_pts = np.asarray(dst_pts, dtype=np.float64)

    s, R, t = umeyama(src_pts, dst_pts, with_scale=True)
    resid = np.linalg.norm(_apply_similarity(src_pts, s, R, t) - dst_pts, axis=1)
    inliers = resid <= max(outlier_m, 2.5 * float(np.median(resid)))
    if inliers.sum() >= 3 and (~inliers).any():
        s, R, t = umeyama(src_pts[inliers], dst_pts[inliers], with_scale=True)
        resid = np.linalg.norm(_apply_similarity(src_pts, s, R, t) - dst_pts, axis=1)
        inliers = resid <= max(outlier_m, 2.5 * float(np.median(resid)))
    rms = float(np.sqrt(np.mean(resid[inliers] ** 2))) if inliers.any() else float("nan")
    log(f"[photo] ARKit alignment: pairs={n_pairs}, inliers={int(inliers.sum())}, rms={rms*1000:.1f} mm, gauge scale={s:.5f}")

    # camera poses in ARKit world (CV camera convention)
    cams_out = []
    for c in cols:
        Cc = np.asarray(c["center"])
        Ca = s * R @ Cc + t
        R_wc = R @ np.asarray(c["R_cw"])  # rotation only (scale does not change axes)
        T_wc = np.eye(4)
        T_wc[:3, :3] = R_wc.T
        T_wc[:3, 3] = Ca
        ph = name_to_photo.get(c["name"])
        cams_out.append(
            {
                "name": c["name"],
                "photo_index": ph.get("index") if ph else None,
                "timestamp": ph.get("timestamp") if ph else None,
                "transform_arkit_cv": T_wc.tolist(),  # camera-to-world, ARKit units/axes
                "arkit_pose_used_for_alignment": bool(c["name"] in paired),
                "align_residual_m": float(resid[paired.index(c["name"])]) if c["name"] in paired else None,
            }
        )

    # ---------------- sparse cloud -----------------
    pts_colmap = []
    rgb = []
    for pid, p in rec.points3D.items():
        col = p.color
        if isinstance(col, (int, np.integer)):
            col = ((int(col) >> 16) & 255, (int(col) >> 8) & 255, int(col) & 255)
        cols_arr = list(col) if hasattr(col, "__iter__") else [0, 0, 0]
        pts_colmap.append(p.xyz)
        rgb.append(cols_arr[:3] if len(cols_arr) >= 3 else [0, 0, 0])
    pts_colmap = np.asarray(pts_colmap, dtype=np.float64).reshape(-1, 3)
    rgb_arr = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    pts_arkit = _apply_similarity(pts_colmap, s, R, t) if len(pts_colmap) else np.zeros((0, 3))

    aligned_ply = work / "sparse_points_aligned_arkit.ply"
    colmap_ply = work / "sparse_points_colmap.ply"
    if len(pts_colmap):
        _write_ply(aligned_ply, pts_arkit, rgb_arr)
        _write_ply(colmap_ply, pts_colmap, rgb_arr)

    meta: Dict[str, Any] = {
        "ok": True,
        "photos_requested": len(names),
        "registered_images": int(rec.num_reg_images()),
        "registered_fraction": float(rec.num_reg_images() / len(names)),
        "points3d": int(len(pts_colmap)),
        "mean_reprojection_error_px": float(rec.compute_mean_reprojection_error()) if hasattr(rec, "compute_mean_reprojection_error") else None,
        "alignment": {
            "scale": float(s),
            "rotation": np.asarray(R).tolist(),
            "translation": np.asarray(t).tolist(),
            "pairs": n_pairs,
            "inliers": int(inliers.sum()),
            "rms_m": rms,
            "residuals_m": resid.tolist(),
            "paired_names": paired,
        },
        "camera": {"model": "SIMPLE_RADIAL", "width": W0, "height": H0, "initial_intrinsics": [fx, fy, cx, cy]},
        "cameras": cams_out,
        "sparse_ply_arkit": str(aligned_ply) if len(pts_colmap) else None,
        "sparse_ply_colmap": str(colmap_ply) if len(pts_colmap) else None,
        "workspace": str(work),
        "seconds": round(time.time() - t0, 1),
    }
    if len(pts_arkit):
        meta["points_bbox_arkit_min"] = pts_arkit.min(axis=0).tolist()
        meta["points_bbox_arkit_max"] = pts_arkit.max(axis=0).tolist()
    # refined COLMAP camera parameters for each camera in the model
    try:
        meta["cameras_by_id"] = {
            str(cid): {"params": [float(x) for x in cam.params], "width": int(cam.width), "height": int(cam.height), "model": str(cam.model_name)}
            for cid, cam in rec.cameras.items()
        }
    except Exception:  # noqa: BLE001
        pass
    (work / "photogrammetry.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
