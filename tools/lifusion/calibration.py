"""Metric-scale calibration with a two-marker ArUco board.

The printed board has two ArUco markers (ids 0 and 1) whose centres are a known
distance ``center_distance_mm`` apart.  ARKit/LiDAR coordinates are nominally
in metres but can drift by a few percent (and high-resolution frames can have
slightly different intrinsics), so we measure the board in ARKit coordinates
and derive a correction factor:

    scale = true_distance_m / measured_distance_arkit_units
    true_metres = scale * ARKit_metres

Two independent estimators are provided:

1. ``triangulation`` (preferred): triangulates the four corners of every
   marker from all photos where it was seen.  Only uses image points and the
   ARKit camera poses/intrinsics — it does *not* assume the marker size, so
   it is a genuine scale measurement.
2. ``pnp`` (fallback for a single view): solves each marker's pose with
   SOLVEPNP_IPPE_SQUARE using the printed marker size and compares the
   distance between the two marker centres with the true distance.

Both are reported when available; triangulation wins when it is healthy.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .scan import ScanData, transform_cv_to_world_cv

DEFAULT_MARKER_SIZE_MM = 45.0
DEFAULT_CENTER_DISTANCE_MM = 144.0
BOARD_DPI = 300
BOARD_MARKER_IDS = (0, 1)


# --------------------------------------------------------------------------- #
# Board generation
# --------------------------------------------------------------------------- #
def generate_board(
    out_path: str | Path,
    *,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    center_distance_mm: float = DEFAULT_CENTER_DISTANCE_MM,
    dpi: int = BOARD_DPI,
    dictionary_name: str = "DICT_4X4_50",
) -> Dict[str, Any]:
    """Generate a print-ready A4 board (PDF + PNG) with exact geometry."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mm = dpi / 25.4
    page_w, page_h = int(round(210 * mm)), int(round(297 * mm))  # A4 portrait

    side_px = int(round(marker_size_mm * mm))
    center_dist_px = int(round(center_distance_mm * mm))
    if 2 * (center_dist_px / 2 + side_px / 2) > page_w - 100:
        raise ValueError("markers do not fit on A4 width; reduce sizes/distance")

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    canvas = Image.new("L", (page_w, page_h), 255)

    cy = int(page_h * 0.43)
    cx = page_w // 2
    centers = {0: (cx - center_dist_px // 2, cy), 1: (cx + center_dist_px // 2, cy)}
    for mid, (mx, my) in centers.items():
        try:
            marker = cv2.aruco.generateImageMarker(dictionary, mid, side_px)
        except Exception:  # older OpenCV
            marker = cv2.aruco.drawMarker(dictionary, mid, side_px)
        if marker.ndim == 2:
            marker_rgb = Image.fromarray(marker).convert("L")
        else:
            marker_rgb = Image.fromarray(marker).convert("L")
        # paste so that the marker is centred on (mx, my)
        canvas.paste(marker_rgb, (int(round(mx - side_px / 2)), int(round(my - side_px / 2))))

    img = canvas.convert("RGB")
    draw = ImageDraw.Draw(img)

    def font(size: int) -> Any:
        for cand in (
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
            "/System/Library/Fonts/PingFang.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ):
            try:
                return ImageFont.truetype(cand, size)
            except Exception:  # noqa: BLE001
                continue
        return ImageFont.load_default()

    def centered_text(text: str, y: int, f: Any, fill: int = 20) -> None:
        box = draw.textbbox((0, 0), text, font=f)
        draw.text(((page_w - (box[2] - box[0])) // 2, y), text, font=f, fill=fill)

    centered_text("LiDAR Fusion · 标定板", int(page_h * 0.045), font(104))
    centered_text("A4 · 300 dpi · 必须按「实际大小 / 100%」打印，不要选「适合页面」", int(page_h * 0.045) + 150, font(50), 70)

    # dimension line between the two centres
    y_dim = int(cy + side_px / 2 + int(32 * mm))
    x0, x1 = centers[0][0], centers[1][0]
    tick = int(5 * mm)
    draw.line([(x0, y_dim), (x1, y_dim)], fill=20, width=8)
    for x in (x0, x1):
        draw.line([(x, cy), (x, y_dim + tick)], fill=(160, 160, 160), width=4)
        draw.line([(x, y_dim - tick), (x, y_dim + tick)], fill=20, width=8)
    label = f"两码中心距 = {center_distance_mm:.1f} mm    单码边长 = {marker_size_mm:.1f} mm"
    box = draw.textbbox((0, 0), label, font=font(58))
    draw.rectangle([(page_w - (box[2] - box[0])) // 2 - 30, y_dim + tick + 14,
                    (page_w + (box[2] - box[0])) // 2 + 30, y_dim + tick + 84], fill=(255, 255, 255))
    centered_text(label, y_dim + tick + 20, font(58))

    for mid, (mx, my) in centers.items():
        txt = f"id {mid}"
        box = draw.textbbox((0, 0), txt, font=font(54))
        draw.text((mx - (box[2] - box[0]) // 2, int(cy - side_px / 2 - 86)), txt, font=font(54), fill=20)

    y = int(page_h * 0.76)
    lines = [
        "使用说明",
        "1. 打印后用尺子量两码中心距，若不是标称值，以实测为准。",
        "   扫描建模时传入 --board-center-mm <实测毫米数> --board-marker-mm <实测边长>",
        "2. 扫描时把整张板放在物体旁边，保持平整，从不同角度都拍到。",
        "3. 重建程序会自动测出修正系数；AR 坐标 × 系数 = 真实米数。",
    ]
    for i, line in enumerate(lines):
        centered_text(line, y + i * 92, font(56 if i == 0 else 48), 20 if i == 0 else 70)

    png_path = out.with_suffix(".png")
    pdf_path = out.with_suffix(".pdf")
    img.save(png_path, dpi=(dpi, dpi))
    img.save(pdf_path, "PDF", resolution=float(dpi), title="LiDAR Fusion calibration board")

    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
        "dpi": dpi,
        "page_mm": [210, 297],
        "marker_size_mm": marker_size_mm,
        "center_distance_mm": center_distance_mm,
        "marker_ids": list(BOARD_MARKER_IDS),
        "dictionary": dictionary_name,
        "centers_px": {str(k): v for k, v in centers.items()},
        "side_px": side_px,
    }


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def _make_detector(dictionary_name: str = "DICT_4X4_50") -> Any:
    import cv2

    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    params = cv2.aruco.DetectorParameters()
    # sub-pixel corner refinement for accurate triangulation
    try:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 7
        params.cornerRefinementMaxIterations = 50
        params.cornerRefinementMinAccuracy = 0.01
    except Exception:  # noqa: BLE001
        pass
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 23
    params.adaptiveThreshWinSizeStep = 10
    return cv2.aruco.ArucoDetector(dictionary, params)


def _photo_K(ph: Dict[str, Any], actual_w: int, actual_h: int) -> np.ndarray:
    fx, fy, cx, cy = [float(v) for v in ph["intrinsics"]]
    rw = float(ph.get("imageWidth") or actual_w)
    rh = float(ph.get("imageHeight") or actual_h)
    sx, sy = actual_w / rw, actual_h / rh
    return np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]], dtype=np.float64)


def detect_board_observations(
    scan: ScanData,
    *,
    dictionary_name: str = "DICT_4X4_50",
    marker_ids: Tuple[int, int] = BOARD_MARKER_IDS,
    max_photos: int = 0,
    stride: int = 1,
    log: Callable[[str], None] = lambda *_: None,
) -> Dict[int, List[Dict[str, Any]]]:
    """Return {marker_id: [observation, ...]} with corners in saved-JPEG pixels."""
    import cv2

    detector = _make_detector(dictionary_name)
    photos = scan.photos[::stride]
    if max_photos and len(photos) > max_photos:
        idx = np.linspace(0, len(photos) - 1, max_photos).round().astype(int)
        photos = [photos[i] for i in sorted(set(idx.tolist()))]
    obs: Dict[int, List[Dict[str, Any]]] = {int(m): [] for m in marker_ids}
    for ph in photos:
        ip = scan.path / str(ph.get("image", ""))
        if not ip.exists():
            continue
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if img is None:
            log(f"[calib] cannot decode {ip}")
            continue
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            continue
        found = {int(i): c.reshape(4, 2).astype(np.float64) for c, i in zip(corners, ids.ravel())}
        for mid in marker_ids:
            if int(mid) in found:
                T = transform_cv_to_world_cv(ph)
                obs[int(mid)].append(
                    {
                        "photo": ph.get("index"),
                        "corners": found[int(mid)],  # (4,2)
                        "K": _photo_K(ph, w, h),
                        "R_wc": T[:3, :3],
                        "t_wc": T[:3, 3],
                        "image_size": (w, h),
                    }
                )
    return obs


def _triangulate(points_per_view: List[Tuple[np.ndarray, float, float]]) -> Tuple[np.ndarray, float]:
    """Linear multi-view triangulation. points_per_view = [(P(3x4), u, v), ...]."""
    A = []
    for P, u, v in points_per_view:
        A.append(u * P[2] - P[0])
        A.append(v * P[2] - P[1])
    A = np.asarray(A, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    Xh = vt[-1]
    if abs(Xh[3]) < 1e-12:
        return Xh[:3] / (np.linalg.norm(Xh[:3]) or 1.0), float("inf")
    X = Xh[:3] / Xh[3]
    # RMS reprojection error
    errs = []
    for P, u, v in points_per_view:
        p = P @ np.append(X, 1.0)
        if abs(p[2]) < 1e-12:
            return X, float("inf")
        errs.append((p[0] / p[2] - u) ** 2 + (p[1] / p[2] - v) ** 2)
    return X, float(math.sqrt(float(np.mean(errs))))


def estimate_scale(
    scan: ScanData,
    *,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    center_distance_mm: float = DEFAULT_CENTER_DISTANCE_MM,
    dictionary_name: str = "DICT_4X4_50",
    marker_ids: Tuple[int, int] = BOARD_MARKER_IDS,
    max_photos: int = 0,
    stride: int = 1,
    min_views: int = 2,
    log: Callable[[str], None] = lambda *_: None,
) -> Dict[str, Any]:
    """Estimate the ARKit-units -> true metres scale factor from board photos."""
    import cv2

    if not scan.photos:
        return {"method": "none", "scale": None, "reason": "scan has no high-resolution photos"}

    obs = detect_board_observations(
        scan, dictionary_name=dictionary_name, marker_ids=marker_ids,
        max_photos=max_photos, stride=stride, log=log,
    )
    counts = {str(k): len(v) for k, v in obs.items()}
    log(f"[calib] marker detections per id (photos): {counts}")
    if any(len(obs[int(m)]) == 0 for m in marker_ids):
        return {
            "method": "none",
            "scale": None,
            "reason": "at least one marker id was not detected in any photo",
            "detections": counts,
            "marker_size_mm": marker_size_mm,
            "center_distance_mm": center_distance_mm,
        }

    true_center = center_distance_mm / 1000.0
    true_side = marker_size_mm / 1000.0
    result: Dict[str, Any] = {
        "method": "none",
        "scale": None,
        "detections": counts,
        "marker_size_mm": marker_size_mm,
        "center_distance_mm": center_distance_mm,
        "true_center_m": true_center,
        "true_side_m": true_side,
    }

    # ---------------- triangulation ----------------
    tri_ok = all(len(obs[int(m)]) >= max(2, min_views) for m in marker_ids)
    if tri_ok:
        centers = {}
        sides = {}
        rms_all = []
        for mid in marker_ids:
            views = obs[int(mid)]
            Ps = []
            for o in views:
                R, t, K = o["R_wc"], o["t_wc"], o["K"]
                Ps.append(K @ np.hstack([R.T, (-R.T @ t).reshape(3, 1)]))
            corners3d = []
            for ci in range(4):
                pts = [(Ps[i], views[i]["corners"][ci][0], views[i]["corners"][ci][1]) for i in range(len(views))]
                X, rms = _triangulate(pts)
                corners3d.append(X)
                rms_all.append(rms)
            corners3d = np.asarray(corners3d)
            centers[int(mid)] = corners3d.mean(axis=0)
            edges = [np.linalg.norm(corners3d[i] - corners3d[(i + 1) % 4]) for i in range(4)]
            sides[int(mid)] = float(np.mean(edges))
        center_dist = float(np.linalg.norm(centers[int(marker_ids[0])] - centers[int(marker_ids[1])]))
        side_est = float(np.mean(list(sides.values())))
        rms = float(np.sqrt(np.mean(np.square(rms_all)))) if rms_all else float("inf")
        result["triangulation"] = {
            "center_distance_arkit_m": center_dist,
            "marker_side_arkit_m": side_est,
            "reproj_rms_px": rms,
            "views": counts,
        }
        plausible = np.isfinite(center_dist) and center_dist > 0.01 and np.isfinite(rms) and rms < 5.0
        if plausible:
            # Triangulated square side depends on printer accuracy, so centre
            # distance (measured with a ruler by the user) is the primary anchor.
            result["scale"] = true_center / center_dist
            result["method"] = "triangulation"
            result["side_scale_check"] = true_side / side_est if side_est > 0 else None
            log(
                f"[calib] triangulation: centre distance {center_dist*1000:.2f} mm (ARKit units), "
                f"true {center_distance_mm:.2f} mm -> scale {result['scale']:.5f}, rms {rms:.3f} px"
            )
        else:
            result["triangulation"]["rejected"] = "implausible distance or reprojection error"
            log(f"[calib] triangulation rejected (centre={center_dist:.4f}, rms={rms:.2f}px); falling back to PnP")

    # ---------------- PnP per view (fallback / cross-check) ----------------
    if result["method"] == "none":
        h = true_side / 2.0
        objp = np.array(
            [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64
        )
        by_photo: Dict[Any, Dict[int, np.ndarray]] = {}
        for mid in marker_ids:
            for o in obs[int(mid)]:
                photo_index = o["photo"]
                # each photo has its own K (identical resolution across photos normally)
                entry = by_photo.setdefault(photo_index, {})
                try:
                    ok, rvec, tvec = cv2.solvePnP(objp, o["corners"], o["K"], None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                    if ok:
                        entry[int(mid)] = np.asarray(tvec, dtype=np.float64).reshape(3)
                except Exception as exc:  # noqa: BLE001
                    log(f"[calib] PnP failed on photo {photo_index} marker {mid}: {exc}")
        samples = []
        for photo_index, center_by_id in by_photo.items():
            if all(int(m) in center_by_id for m in marker_ids):
                measured = float(np.linalg.norm(center_by_id[int(marker_ids[0])] - center_by_id[int(marker_ids[1])]))
                if measured > 0.01:
                    samples.append({"photo": photo_index, "measured_m": measured, "scale": true_center / measured})
        if samples:
            scales = np.array([s["scale"] for s in samples])
            result["pnp"] = {
                "samples": samples,
                "scale_median": float(np.median(scales)),
                "scale_std": float(np.std(scales)),
                "views": len(samples),
            }
            if result["method"] == "none":
                result["scale"] = float(np.median(scales))
                result["method"] = "pnp"
                log(f"[calib] PnP: {len(samples)} views -> median scale {result['scale']:.5f} (std {np.std(scales):.5f})")
    else:
        # cheap cross-check: single-view PnP on a few photos
        try:
            h = true_side / 2.0
            objp = np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64)
            by_photo = {}
            for mid in marker_ids:
                for o in obs[int(mid)]:
                    entry = by_photo.setdefault(o["photo"], {})
                    ok, rvec, tvec = cv2.solvePnP(objp, o["corners"], o["K"], None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                    if ok:
                        entry[int(mid)] = np.asarray(tvec, dtype=np.float64).reshape(3)
            scales = []
            for entry in by_photo.values():
                if all(int(m) in entry for m in marker_ids):
                    measured = float(np.linalg.norm(entry[int(marker_ids[0])] - entry[int(marker_ids[1])]))
                    if measured > 0.01:
                        scales.append(true_center / measured)
            if scales:
                result["pnp"] = {
                    "views": len(scales),
                    "scale_median": float(np.median(scales)),
                    "scale_std": float(np.std(scales)),
                }
        except Exception as exc:  # noqa: BLE001
            log(f"[calib] PnP cross-check skipped: {exc}")

    if result["scale"] is not None:
        result["scale"] = float(result["scale"])
    return result
