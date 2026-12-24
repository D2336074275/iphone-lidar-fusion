"""Align a reconstructed scan mesh to a CAD model (e.g. an STL exported from Inventor).

Workflow
--------
1. Sample both surfaces, normalise each to a unit-diagonal bounding box.
2. Find a coarse pose with FPFH + RANSAC (fallback: PCA axis-permutation candidates).
3. Refine with multi-stage ICP; optionally estimate one uniform scale factor.
4. Report deviation statistics in millimetres and export the transformed CAD mesh,
   a deviation-coloured copy of the scan, PNG previews and ``cadfit.json``.

Usage via CLI::

    python tools/lifusion_cli.py cadfit --scan real_out/scanX/lidar_mesh.ply \
        --cad my_part.stl --out cadfit_out
"""
from __future__ import annotations

import itertools
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- IO


def _load_mesh(path: str | Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    import trimesh

    m = trimesh.load(str(path), process=False, force="mesh")
    if isinstance(m, trimesh.Scene):
        if not m.geometry:
            raise ValueError(f"no geometry in {path}")
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    v = np.asarray(m.vertices, dtype=np.float64)
    if v.size == 0:
        raise ValueError(f"mesh has no vertices: {path}")
    f = getattr(m, "faces", None)
    f = np.asarray(f, dtype=np.int64) if f is not None and len(f) else None
    return v, f


def _sample_surface(v: np.ndarray, f: Optional[np.ndarray], n: int, seed: int = 0) -> np.ndarray:
    if f is None or len(f) == 0:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(v), size=n, replace=len(v) < n)
        return v[idx].copy()
    import trimesh

    m = trimesh.Trimesh(vertices=v, faces=f, process=False)
    pts, _ = trimesh.sample.sample_surface(m, int(n), seed=seed)
    return np.asarray(pts, dtype=np.float64)


def _to_pcd(points: np.ndarray):
    import open3d as o3d

    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(np.ascontiguousarray(points, dtype=np.float64))
    return p


# --------------------------------------------------------------------- geometry


def _pca_frame(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = points.mean(axis=0)
    x = points - c
    cov = x.T @ x / max(len(points) - 1, 1)
    w, v = np.linalg.eigh(cov + np.eye(3) * 1e-12)
    v = v[:, np.argsort(w)[::-1]]
    if np.linalg.det(v) < 0:
        v[:, 2] *= -1.0
    return c, v


def _pca_candidates(cad_n: np.ndarray, scan_n: np.ndarray) -> List[np.ndarray]:
    cs, vs = _pca_frame(scan_n)
    cc, vc = _pca_frame(cad_n)
    out: List[np.ndarray] = []
    for s in itertools.product((1.0, -1.0), repeat=3):
        if np.prod(s) < 0:
            continue
        p = np.diag(s)
        r = vs @ p @ vc.T
        t = np.eye(4)
        t[:3, :3] = r
        t[:3, 3] = cs - r @ cc
        out.append(t)
    return out


def _chamfer_score(t: np.ndarray, cad_pts: np.ndarray, scan_pts: np.ndarray, trim: float = 0.7) -> float:
    from scipy.spatial import cKDTree

    tree = cKDTree(scan_pts)
    q = cad_pts @ t[:3, :3].T + t[:3, 3]
    d, _ = tree.query(q, k=1)
    k = max(int(len(d) * trim), 1)
    return float(np.mean(np.partition(d, k - 1)[:k]))


def _icp(src, dst, init: np.ndarray, max_dist: float, iters: int, with_scaling: bool):
    import open3d as o3d
    from open3d.pipelines import registration as reg

    est = reg.TransformationEstimationPointToPoint(with_scaling=with_scaling)
    crit = reg.ICPConvergenceCriteria(max_iteration=int(iters))
    return reg.registration_icp(src, dst, float(max_dist), init, est, crit)


def _stats(d: np.ndarray, inlier: Optional[float] = None) -> Dict[str, float]:
    if len(d) == 0:
        return {}
    out = {
        "median_mm": float(np.median(d) * 1000.0),
        "mean_mm": float(np.mean(d) * 1000.0),
        "p90_mm": float(np.percentile(d, 90) * 1000.0),
        "p95_mm": float(np.percentile(d, 95) * 1000.0),
        "p99_mm": float(np.percentile(d, 99) * 1000.0),
        "max_mm": float(np.max(d) * 1000.0),
    }
    if inlier is not None:
        out["fraction_within_inlier"] = float(np.mean(d <= inlier))
        sel = d <= inlier
        if sel.any():
            out["rms_inlier_mm"] = float(np.sqrt(np.mean(d[sel] ** 2)) * 1000.0)
            out["count_inlier"] = int(sel.sum())
        else:
            out["rms_inlier_mm"] = float("nan")
            out["count_inlier"] = 0
    out["count"] = int(len(d))
    return out


# ----------------------------------------------------------------------- driver


def align_to_cad(
    scan_path: str | Path,
    cad_path: str | Path,
    out_dir: str | Path,
    *,
    samples: int = 160000,
    cad_samples: int = 220000,
    scale_mode: str = "uniform",
    inlier_mm: float = 2.0,
    seed: int = 0,
    preview: bool = True,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Align ``cad_path`` onto ``scan_path``; returns the report dict."""
    import open3d as o3d
    import trimesh
    from open3d.pipelines import registration as reg
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    t0 = time.time()
    scan_v, scan_f = _load_mesh(scan_path)
    cad_v, cad_f = _load_mesh(cad_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log(f"[cadfit] scan: {len(scan_v)} verts, {0 if scan_f is None else len(scan_f)} faces  ({scan_path})")
    log(f"[cadfit] cad : {len(cad_v)} verts, {0 if cad_f is None else len(cad_f)} faces  ({cad_path})")

    scan_pts = _sample_surface(scan_v, scan_f, samples, seed=seed)
    cad_pts = _sample_surface(cad_v, cad_f, cad_samples, seed=seed + 1)

    cs = scan_pts.mean(axis=0)
    cc = cad_pts.mean(axis=0)
    ds = float(np.linalg.norm(np.ptp(scan_pts, axis=0)))
    dc = float(np.linalg.norm(np.ptp(cad_pts, axis=0)))
    if ds <= 0 or dc <= 0:
        raise ValueError("degenerate point cloud (zero diagonal)")
    scan_n = (scan_pts - cs) / ds
    cad_n = (cad_pts - cc) / dc
    log(f"[cadfit] diag: scan={ds:.5f} (scan units), cad={dc:.5f} (cad units)")

    scan_pcd = _to_pcd(scan_n)
    cad_pcd = _to_pcd(cad_n)

    # ---- coarse pose candidates -------------------------------------------------
    candidates: List[Tuple[str, np.ndarray]] = []
    try:
        vox = 0.01
        s_small = scan_pcd.voxel_down_sample(vox)
        c_small = cad_pcd.voxel_down_sample(vox)
        for p in (s_small, c_small):
            p.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=30))
        s_feat = reg.compute_fpfh_feature(s_small, o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=100))
        c_feat = reg.compute_fpfh_feature(c_small, o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=100))
        res = reg.registration_ransac_based_on_feature_matching(
            c_small, s_small, c_feat, s_feat, True, 0.035,
            reg.TransformationEstimationPointToPoint(False), 4,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
             reg.CorrespondenceCheckerBasedOnDistance(0.035)],
            reg.RANSACConvergenceCriteria(100000, 0.999),
        )
        candidates.append(("ransac", np.asarray(res.transformation, dtype=np.float64)))
        log(f"[cadfit] RANSAC: fitness={res.fitness:.3f} inlier_rmse={res.inlier_rmse:.4f}")
    except Exception as exc:  # noqa: BLE001
        log(f"[cadfit] RANSAC skipped: {type(exc).__name__}: {exc}")

    for i, t in enumerate(_pca_candidates(cad_n, scan_n)):
        candidates.append((f"pca{i}", t))

    # score candidates on a subsample, keep the best two
    sub_c = cad_n[rng.choice(len(cad_n), size=min(15000, len(cad_n)), replace=False)]
    sub_s = scan_n[rng.choice(len(scan_n), size=min(25000, len(scan_n)), replace=False)]
    scored: List[Tuple[str, float, np.ndarray]] = [
        (n, _chamfer_score(t, sub_c, sub_s), t) for n, t in candidates
    ]
    scored.sort(key=lambda x: x[1])
    for n, sc, _ in scored[:4]:
        log(f"[cadfit] candidate {n}: trimmed chamfer {sc * ds * 1000:.2f} mm")
    starts = scored[:4]

    # ---- ICP refinement -----------------------------------------------------------
    best: Optional[Tuple[str, float, np.ndarray]] = None
    for n, sc, t in starts:
        cur = t.copy()
        # coarse stage, rigid
        cur = np.asarray(_icp(cad_pcd, scan_pcd, cur, 0.05, 40, False).transformation, dtype=np.float64)
        cur = np.asarray(_icp(cad_pcd, scan_pcd, cur, 0.02, 40, False).transformation, dtype=np.float64)
        # final stage: optional uniform scale
        if scale_mode == "uniform":
            cur = np.asarray(_icp(cad_pcd, scan_pcd, cur, 0.02, 40, True).transformation, dtype=np.float64)
        cur = np.asarray(_icp(cad_pcd, scan_pcd, cur, 0.01, 40, False).transformation, dtype=np.float64)
        s_final = float(np.cbrt(np.linalg.det(cur[:3, :3])))
        sc = _chamfer_score(cur, sub_c, sub_s)
        log(f"[cadfit] rot/trans from {n}: chamfer {sc * ds * 1000:.2f} mm, inner scale {s_final:.4f}")
        if best is None or sc < best[1]:
            best = (n, sc, cur)
    assert best is not None
    name, sc, t_norm = best

    # ---- assemble absolute transform ------------------------------------------------
    a = t_norm[:3, :3]
    b = t_norm[:3, 3]
    s_a = float(np.cbrt(np.linalg.det(a)))  # includes mirror-free scaling
    if s_a <= 0:
        raise RuntimeError("degenerate transform (non-positive scale)")
    scale_total = (ds / dc) * s_a  # scan-units per one CAD unit
    r_abs = a / s_a
    m_abs = np.eye(4)
    m_abs[:3, :3] = (ds / dc) * a
    m_abs[:3, 3] = ds * b + cs - m_abs[:3, :3] @ cc

    # guard against an absurd scale that ICP sometimes produces on flat/partial input
    if scale_mode == "uniform" and (s_a < 0.5 or s_a > 2.0):
        log(f"[cadfit] WARNING: ICP inner scale {s_a:.3f} looks implausible; re-running rigid-only")
        return align_to_cad(
            scan_path, cad_path, out_dir, samples=samples, cad_samples=cad_samples,
            scale_mode="rigid", inlier_mm=inlier_mm, seed=seed, preview=preview, log=log,
        )

    # ---- metrics ---------------------------------------------------------------------
    inlier = float(inlier_mm) / 1000.0  # metres in scan units
    q_cad = cad_pts @ m_abs[:3, :3].T + m_abs[:3, 3]
    tree_scan = cKDTree(scan_pts)
    d_c2s, _ = tree_scan.query(q_cad, k=1)
    tree_cad = cKDTree(q_cad)
    d_s2c, _ = tree_cad.query(scan_pts, k=1)
    cad2scan = _stats(d_c2s, inlier)
    scan2cad = _stats(d_s2c)
    scan_within = float(np.mean(d_s2c <= inlier))

    report: Dict[str, Any] = {
        "schema": "lifusion.cadfit/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scan": {"path": str(Path(scan_path).resolve()), "vertices": int(len(scan_v)),
                 "triangles": 0 if scan_f is None else int(len(scan_f))},
        "cad": {"path": str(Path(cad_path).resolve()), "vertices": int(len(cad_v)),
                "triangles": 0 if cad_f is None else int(len(cad_f))},
        "params": {"scale_mode": scale_mode, "inlier_mm": float(inlier_mm),
                   "samples": int(samples), "cad_samples": int(cad_samples), "seed": int(seed)},
        "transform": {
            "matrix": m_abs.tolist(),
            "scale": scale_total,
            "scan_units_per_cad_unit": scale_total,
            "rotation": r_abs.tolist(),
            "translation": m_abs[:3, 3].tolist(),
            "icp_scale_factor": s_a,
            "candidate": name,
        },
        "metrics": {
            "inlier_mm": float(inlier_mm),
            "cad_to_scan": cad2scan,
            "scan_to_cad": scan2cad,
            "scan_fraction_within_inlier": scan_within,
        },
        "outputs": {},
        "warnings": [],
    }
    if scale_mode == "rigid":
        report["warnings"].append("scale_mode=rigid: only the unit ratio from bounding-box diagonals was used, not an estimated scale")

    # ---- outputs ------------------------------------------------------------------------
    try:
        if scale_mode == "uniform":
            pass
        # transformed CAD mesh
        cq = cad_v @ m_abs[:3, :3].T + m_abs[:3, 3]
        cm = trimesh.Trimesh(vertices=cq, faces=cad_f, process=False) if cad_f is not None else None
        if cm is not None:
            pth = out / "cad_in_scan_frame.ply"
            cm.export(pth)
            report["outputs"]["cad_in_scan_frame.ply"] = pth.name
        # deviation-coloured scan
        q_scan_vert = scan_v  # distances computed from scan vertices to transformed CAD cloud
        dv, _ = tree_cad.query(scan_v, k=1)
        vmax = float(np.percentile(dv, 95)) if len(dv) else 1.0
        vmax = max(vmax, inlier)
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import colormaps

        cmap = colormaps.get_cmap("turbo")
        norm = np.clip(dv / max(vmax, 1e-9), 0.0, 1.0)
        colors = (cmap(norm)[:, :3] * 255).astype(np.uint8)
        sm = trimesh.Trimesh(vertices=scan_v, faces=scan_f, process=False) if scan_f is not None else None
        if sm is not None:
            sm.visual.vertex_colors = np.column_stack([colors, np.full(len(colors), 255, dtype=np.uint8)])
            pth = out / "scan_deviation.ply"
            sm.export(pth)
            report["outputs"]["scan_deviation.ply"] = pth.name
        report["outputs"]["deviation_cap_mm"] = float(vmax * 1000.0)

        if preview:
            _render_previews(out, scan_pts, q_cad, dv, scan_v, vmax, cmap)
            report["outputs"]["cadfit_overlay.png"] = "cadfit_overlay.png"
            report["outputs"]["cadfit_deviation.png"] = "cadfit_deviation.png"
    except Exception as exc:  # noqa: BLE001
        report["warnings"].append(f"output export issue: {type(exc).__name__}: {exc}")

    report["seconds"] = round(time.time() - t0, 2)
    (out / "cadfit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[cadfit] scale(scan units per CAD unit)={scale_total:.6g}; "
        f"CAD->scan RMS(inlier)={cad2scan.get('rms_inlier_mm', float('nan')):.2f} mm, "
        f"median={cad2scan.get('median_mm', float('nan')):.2f} mm; "
        f"scan->CAD median={scan2cad.get('median_mm', float('nan')):.2f} mm; "
        f"{time.time() - t0:.1f}s")
    return report


def _render_previews(out: Path, scan_pts: np.ndarray, q_cad: np.ndarray, dv: np.ndarray,
                     scan_v: np.ndarray, vmax: float, cmap) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rs = np.random.default_rng(1)
    s_idx = rs.choice(len(scan_pts), size=min(60000, len(scan_pts)), replace=False)
    c_idx = rs.choice(len(q_cad), size=min(60000, len(q_cad)), replace=False)
    sp = scan_pts[s_idx]
    cp = q_cad[c_idx]
    views = [(22, -60), (22, 60), (70, -90)]
    fig = plt.figure(figsize=(15, 5), dpi=110)
    fig.patch.set_facecolor("#0d1016")
    for i, (el, az) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.set_facecolor("#0d1016")
        ax.scatter(sp[:, 0], sp[:, 1], sp[:, 2], s=0.35, c="#5fa8d3", alpha=0.35, linewidths=0, depthshade=False)
        ax.scatter(cp[:, 0], cp[:, 1], cp[:, 2], s=0.35, c="#ff9d2e", alpha=0.30, linewidths=0, depthshade=False)
        lim = _equal_limits(sp, cp)
        _setup_ax(ax, lim, el, az)
    fig.suptitle("LiDAR Fusion scan (blue) vs CAD aligned (orange)", color="white", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "cadfit_overlay.png", facecolor=fig.get_facecolor())
    plt.close(fig)

    vi = rs.choice(len(scan_v), size=min(90000, len(scan_v)), replace=False)
    dvp = dv[vi] * 1000.0
    col = cmap(np.clip(dv[vi] / max(vmax, 1e-9), 0.0, 1.0))
    fig = plt.figure(figsize=(15, 5), dpi=110)
    fig.patch.set_facecolor("#0d1016")
    for i, (el, az) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.set_facecolor("#0d1016")
        ax.scatter(scan_v[vi, 0], scan_v[vi, 1], scan_v[vi, 2], s=0.4, c=col, alpha=0.8, linewidths=0, depthshade=False)
        lim = _equal_limits(scan_v[vi])
        _setup_ax(ax, lim, el, az)
    fig.suptitle(f"Scan -> CAD distance (mm). cap={vmax * 1000:.1f} mm", color="white", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "cadfit_deviation.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def _equal_limits(*arrs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    allp = np.concatenate([np.asarray(a)[:, :3] for a in arrs], axis=0)
    lo = np.percentile(allp, 1, axis=0)
    hi = np.percentile(allp, 99, axis=0)
    mid = (lo + hi) / 2
    half = float(np.max(hi - lo)) / 2 * 1.05
    return mid - half, mid + half


def _setup_ax(ax, lim, el: float, az: float) -> None:
    ax.set_xlim(lim[0][0], lim[1][0])
    ax.set_ylim(lim[0][1], lim[1][1])
    ax.set_zlim(lim[0][2], lim[1][2])
    ax.view_init(elev=el, azim=az)
    ax.set_axis_off()
