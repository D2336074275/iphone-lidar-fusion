"""Command line interface for LiDAR Fusion PC tools.

Run from the repo root with the helper script:  python tools/lifusion_cli.py ...
or:  set PYTHONPATH=tools && python -m lifusion ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .calibration import DEFAULT_CENTER_DISTANCE_MM, DEFAULT_MARKER_SIZE_MM, generate_board
from .scan import ScanData, find_scans


def _print_json(obj: object) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


# --------------------------------------------------------------------------- #
def cmd_devices(args: argparse.Namespace) -> int:
    from .usb import list_devices

    devs = list_devices(pmd3_path=args.pmd3_path)
    if not devs:
        print("未检测到 USB 连接的 iPhone。")
        print("请检查：1) 数据线是数据线且插稳；2) iPhone 已解锁并点「信任此电脑」；3) Apple Mobile Device Service 正在运行。")
        return 2
    print(f"检测到 {len(devs)} 台设备：")
    for d in devs:
        print(f"  - {d['name']}  iOS {d['ios']}  UDID={d['udid']}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    scans: List[Path] = []
    for p in args.paths:
        pp = Path(p)
        if (pp / "manifest.json").is_file():
            scans.append(pp)
        elif pp.is_dir():
            scans.extend(find_scans(pp))
        else:
            print(f"[error] not found: {p}")
            return 1
    if not scans:
        print("没有找到包含 manifest.json 的扫描文件夹。")
        return 1
    all_ok = True
    for sd in scans:
        scan = ScanData.load(sd)
        v = scan.verify()
        all_ok &= bool(v["ok"])
        print(f"\n== {scan.path.name} :: {v['ok'] and 'OK' or 'FAIL'} ==")
        print(f"   name={scan.manifest.get('name')} device={scan.manifest.get('deviceModel')} ios={scan.manifest.get('systemVersion')}")
        print(f"   frames={v['frames']} photos={v['photos']} depth={v.get('depthWidth')}x{v.get('depthHeight')}")
        print(f"   total size: {v.get('total_bytes', 0) / 1048576:.1f} MB")
        for e in v["errors"][:20]:
            print(f"   ERROR: {e}")
        for w in v["warnings"][:20]:
            print(f"   warning: {w}")
    return 0 if all_ok else 1


def cmd_pull(args: argparse.Namespace) -> int:
    from .usb import APP_BUNDLE_ID, find_app, list_devices, pull_scans

    udid = args.udid
    if not udid:
        devs = list_devices(pmd3_path=args.pmd3_path)
        if not devs:
            print("未检测到 USB 连接的 iPhone。请解锁手机、连接数据线并点「信任此电脑」，然后重试。")
            return 2
        if len(devs) > 1 and not args.first:
            print("检测到多台设备，请用 --udid 指定：")
            for d in devs:
                print(f"  {d['udid']}  {d['name']}  iOS {d['ios']}")
            return 2
        udid = devs[0]["udid"]
        print(f"使用设备: {devs[0]['name']} (iOS {devs[0]['ios']}) UDID={udid}")

    bundle = args.bundle_id or APP_BUNDLE_ID
    if not args.skip_app_check:
        try:
            app = find_app(udid, bundle_id=bundle, pmd3_path=args.pmd3_path)
            if app["installed"]:
                if app["bundle_id"] != bundle:
                    print(f"[ok] 已找到 App：{app['bundle_id']}（安装后的实际 bundle id，原始为 {bundle}）")
                else:
                    print(f"[ok] 已找到 App {bundle}")
                bundle = app["bundle_id"]
            else:
                print(f"[warn] 没有在用户 App 列表里明确看到 {bundle}；仍会尝试拉取（列表解析可能漏项）。")
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] 查询已安装 App 失败（继续尝试拉取）：{exc}")

    print(f"正在通过 USB 拉取 {'Scans/' + args.scan_id if args.scan_id else 'Documents/Scans（全部扫描）'} -> {args.dest} …")
    print("提示：拉取期间不要同时开其他 iPhone 工具；大扫描可能要几分钟。")
    res = pull_scans(
        udid, args.dest, bundle_id=bundle, scan_id=args.scan_id,
        pmd3_path=args.pmd3_path, timeout=args.timeout, log=lambda s: print(s) if s else None,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if not res["ok"]:
        print(f"[error] 拉取失败（exit {res['exit_code']}）。{res.get('hint', '')}")
        if res.get("stderr_tail"):
            print("---- stderr ----")
            print(res["stderr_tail"])
        return 1
    dirs = res["scan_dirs"]
    print(f"[ok] 拉取到 {len(dirs)} 个扫描：")
    for d in dirs:
        sd = ScanData.load(d)
        v = sd.verify()
        print(f"  - {d}  ({v['frames']} 帧, {v['photos']} 张照片, {(v.get('total_bytes', 0) / 1048576):.1f} MB) {'OK' if v['ok'] else '校验有问题'}")
    print("\n下一步：python tools/lifusion_cli.py reconstruct <扫描文件夹> --out <输出文件夹> --calibrate")
    return 0


def cmd_board(args: argparse.Namespace) -> int:
    out = Path(args.out)
    info = generate_board(
        out, marker_size_mm=args.marker_size_mm, center_distance_mm=args.center_distance_mm,
        dpi=args.dpi, dictionary_name=args.dictionary,
    )
    print("标定板已生成：")
    print(f"  PDF（打印用这个）: {info['pdf']}")
    print(f"  PNG              : {info['png']}")
    print(f"  页面 A4 · {info['marker_size_mm']:.1f} mm 码 / 中心距 {info['center_distance_mm']:.1f} mm · id 0 与 id 1")
    print("打印时必须选「实际大小 / 100%」。打印后用尺子量两码中心距；若不是标称值，重建时用 --board-center-mm 传实测毫米数。")
    return 0


def cmd_verify_ipa(args: argparse.Namespace) -> int:
    from .ipa import format_report, inspect_ipa

    rep = inspect_ipa(args.ipa)
    print(format_report(rep))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if rep.get("ok") else 1


def cmd_reconstruct(args: argparse.Namespace) -> int:
    from .reconstruct import reconstruct

    report = reconstruct(
        args.scan_dir, args.out,
        voxel_size=args.voxel_size, sdf_trunc_factor=args.sdf_trunc_factor,
        max_depth=args.max_depth, min_depth=args.min_depth, min_conf=args.min_conf,
        edge_filter=args.edge_filter_mm / 1000.0,
        smooth_iters=args.smooth, min_cluster_tris=args.min_cluster_tris,
        frame_stride=args.frame_stride, max_frames=args.max_frames, start=args.start,
        include_limited=args.include_limited,
        calibrate=args.calibrate, board_center_mm=args.board_center_mm,
        board_marker_mm=args.board_marker_mm, calib_max_photos=args.calib_max_photos,
        calib_stride=args.calib_stride, scale_override=args.scale_override,
        photogrammetry=not args.no_photogrammetry, photo_stride=args.photo_stride,
        max_photos=args.max_photos, matcher=args.matcher,
        sift_max_size=args.sift_max_size, sift_max_features=args.sift_max_features,
        source=args.source,
        log=lambda s: print(s, flush=True),
    )
    print("\n===== 重建完成 =====")
    print(f"输出目录: {Path(args.out).resolve()}")
    if report.get("outputs"):
        print("主要文件:")
        for name, meta in report["outputs"].items():
            print(f"  {name:24s} {meta['bytes'] / 1048576:8.2f} MB")
    calib = report.get("calibration", {})
    print(f"尺度: {calib.get('method')} → x{calib.get('scale_used', 1.0):.5f}")
    for w in report.get("warnings", []):
        print(f"注意: {w}")
    print("完整报告: report.json")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from .demo import run_demo

    rep = run_demo(
        args.out, voxel_size=args.voxel_mm / 1000.0, n_frames=args.frames,
        noise_mm=args.noise_mm, arkit_scale=args.arkit_scale,
        board_photos=args.board_photos, calibrate=not args.no_calibrate,
        with_photogrammetry=args.photogrammetry,
        log=lambda s: print(s, flush=True),
    )
    acc = rep["accuracy"]
    print("\n===== 合成数据自测结果 =====")
    print(f"模拟 ARKit 尺度: 1 ARKit单位 = {rep['demo']['arkit_scale']} 真实米")
    print(f"标定方式: {rep['calibration'].get('method')} → 估计尺度 {rep['calibration'].get('scale')}")
    print(f"顶点误差(对真值表面): mean={acc.get('mean_error_mm', float('nan')):.2f} mm, RMS={acc.get('rms_error_mm', float('nan')):.2f} mm, P95={acc.get('p95_error_mm', float('nan')):.2f} mm")
    ph = rep.get("photogrammetry") or {}
    if args.photogrammetry:
        al = ph.get("alignment") or {}
        print(f"摄影测量: ok={ph.get('ok')} 注册 {ph.get('registered_images')}/{ph.get('photos_requested')} 张, {ph.get('points3d')} 点, 对齐 RMS {float(al.get('rms_m') or 0) * 1000:.2f} mm")
    print(f"输出: {Path(args.out).resolve()}  (demo_report.json / reconstruction/)")
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    """Open a reconstruction result (or a single mesh/point-cloud file) in an interactive Open3D window."""
    import open3d as o3d

    path = Path(args.path)
    if path.is_dir():
        chosen: Optional[Path] = None
        for name in ("lidar_mesh.ply", "lidar_mesh.obj", "lidar_fused.ply"):
            if (path / name).exists():
                chosen = path / name
                break
        if chosen is None:
            print(f"目录里没有找到 lidar_mesh.ply / .obj / lidar_fused.ply: {path}")
            return 1
        path = chosen
    if not path.exists():
        print(f"文件不存在: {path}")
        return 1

    suffix = path.suffix.lower()
    is_pointcloud = suffix == ".ply" and "mesh" not in path.stem.lower()
    if is_pointcloud:
        geom = o3d.io.read_point_cloud(str(path))
    else:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if len(mesh.triangles) == 0 and len(mesh.vertices) == 0:
            print(f"读取失败或为空: {path}")
            return 1
        mesh.compute_vertex_normals()
        geom = mesh
    print(f"[view] {path}  ({'point cloud' if is_pointcloud else 'mesh'}) — 关闭窗口退出")
    o3d.visualization.draw_geometries(
        [geom],
        window_name=f"LiDAR Fusion - {path.name}",
        width=1280,
        height=900,
        left=80,
        top=60,
    )
    return 0


def cmd_cadfit(args: argparse.Namespace) -> int:
    from .cadfit import align_to_cad

    rep = align_to_cad(
        args.scan, args.cad, args.out, samples=args.samples, cad_samples=args.cad_samples,
        scale_mode=args.scale_mode, inlier_mm=args.inlier_mm, seed=args.seed,
        preview=not args.no_preview, log=lambda s: print(s, flush=True),
    )
    tr = rep["transform"]
    mt = rep["metrics"]
    c2s = mt["cad_to_scan"]
    s2c = mt["scan_to_cad"]
    print("\n===== CAD 对齐 / 尺寸校准完成 =====")
    print(f"输出目录: {Path(args.out).resolve()}")
    print(f"尺度系数: {tr['scale']:.6g} 扫描单位 / 1 CAD 单位")
    print("  （扫描来自 ARKit，单位≈米；若 Inventor 按毫米导出，理想值≈0.001）")
    print(f"CAD→扫描偏差: 中位 {c2s.get('median_mm', float('nan')):.2f} mm, P90 {c2s.get('p90_mm', float('nan')):.2f} mm, "
          f"内点 RMS {c2s.get('rms_inlier_mm', float('nan')):.2f} mm ({c2s.get('fraction_within_inlier', 0) * 100:.1f}% CAD 表面在 {args.inlier_mm} mm 内)")
    print(f"扫描→CAD 距离: 中位 {s2c.get('median_mm', float('nan')):.2f} mm, P90 {s2c.get('p90_mm', float('nan')):.2f} mm, "
          f"{mt.get('scan_fraction_within_inlier', 0) * 100:.1f}% 的扫描表面在 {args.inlier_mm} mm 内")
    for w in rep.get("warnings", []):
        print(f"注意: {w}")
    print("完整报告: cadfit.json（含 4×4 变换矩阵）")
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    """量一个扫描网格的最小体积外接盒三边（mm），可与官方/图纸尺寸对比做快速校准。"""
    import numpy as np
    import trimesh
    from .cadfit import _load_mesh

    v, f = _load_mesh(args.scan)
    pts = np.asarray(v, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 4:
        print("[error] 点太少，无法量尺寸")
        return 2
    if args.crop:
        lo = np.array([float(x) for x in args.crop.split(",")[:3]])
        hi = np.array([float(x) for x in args.crop.split(",")[3:6]])
        pts = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
    try:
        hull = trimesh.convex.convex_hull(pts)
        _, ext = trimesh.bounds.oriented_bounds(hull, angle_digits=2)
    except Exception as exc:  # noqa: BLE001
        print(f"[error] 外接盒计算失败: {exc}")
        return 1
    dims = np.sort(np.asarray(ext, dtype=np.float64))[::-1] * args.unit_mm
    print(f"扫描: {args.scan}  (凸包 {len(hull.vertices)} 顶点)")
    print(f"外接盒三边: {dims[0]:.2f} × {dims[1]:.2f} × {dims[2]:.2f} mm")
    if args.expect:
        exp = np.sort(np.array([float(x) for x in args.expect.split(",")], dtype=np.float64))[::-1]
        if len(exp) != 3:
            print("[error] --expect 需要三个数，如 99,99,98.3")
            return 2
        for i, (d, e) in enumerate(zip(dims, exp), 1):
            print(f"  边{i}: 扫描 {d:.2f} vs 期望 {e:.2f} mm → 偏差 {d - e:+.2f} mm ({(d - e) / e * 100:+.2f}%)")
        ratio = float(np.mean(exp / dims))
        print(f"  三边比例(期望/扫描)均值 {ratio:.6f}  → 扫描尺寸 × 该比例即为校准后的毫米值")
    print("提示：这是扫描网格凸包的最小体积外接盒；孤立飞点、没扫全（缺面）都会让数字偏大/偏小。")
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lifusion", description="iPhone LiDAR Fusion — 电脑端工具（USB 导出 / 标定 / TSDF 融合 / 摄影测量）")
    p.add_argument("-v", "--verbose", action="store_true", help="出错时打印完整堆栈")
    p.add_argument("--version", action="version", version=f"lifusion {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("devices", help="列出 USB 连接的 iPhone")
    d.add_argument("--pmd3-path", default=None, help="pymobiledevice3 源码目录（默认自动查找 .tools/pmd3）")
    d.set_defaults(func=cmd_devices)

    v = sub.add_parser("verify", help="校验扫描文件夹完整性")
    v.add_argument("paths", nargs="+")
    v.set_defaults(func=cmd_verify)

    pl = sub.add_parser("pull", help="通过 USB 把扫描从 iPhone 拉到电脑")
    pl.add_argument("--dest", default="pulled", help="本地保存目录（默认 pulled）")
    pl.add_argument("--udid", default=None)
    pl.add_argument("--scan-id", default=None, help="只拉某个扫描（省略则拉全部 Scans）")
    pl.add_argument("--bundle-id", default=None)
    pl.add_argument("--pmd3-path", default=None)
    pl.add_argument("--skip-app-check", action="store_true")
    pl.add_argument("--first", action="store_true", help="多台设备时直接用第一台")
    pl.add_argument("--timeout", type=float, default=7200)
    pl.add_argument("--json-out", default=None)
    pl.set_defaults(func=cmd_pull)

    b = sub.add_parser("board", help="生成 A4 标定板（PDF/PNG）")
    b.add_argument("--out", default="calibration_board", help="输出文件前缀（不含扩展名）")
    b.add_argument("--marker-size-mm", type=float, default=DEFAULT_MARKER_SIZE_MM)
    b.add_argument("--center-distance-mm", type=float, default=DEFAULT_CENTER_DISTANCE_MM)
    b.add_argument("--dpi", type=int, default=300)
    b.add_argument("--dictionary", default="DICT_4X4_50")
    b.set_defaults(func=cmd_board)

    vi = sub.add_parser("verify-ipa", help="检查未签名 IPA（bundle id / 架构 / 最低 iOS 版本）")
    vi.add_argument("ipa")
    vi.add_argument("--json-out", default=None)
    vi.set_defaults(func=cmd_verify_ipa)

    r = sub.add_parser("reconstruct", help="对扫描文件夹做 LiDAR 融合（+ 可选标定 / 摄影测量）")
    r.add_argument("scan_dir")
    r.add_argument("--out", required=True)
    r.add_argument("--voxel-size", type=float, default=0.005, help="TSDF 体素边长，米（默认 5 mm；越小越细但越慢/越吃内存）")
    r.add_argument("--sdf-trunc-factor", type=float, default=4.0)
    r.add_argument("--max-depth", type=float, default=5.0)
    r.add_argument("--min-depth", type=float, default=0.05)
    r.add_argument("--min-conf", type=int, default=0, help="0=全部, 1=medium+high, 2=只 high")
    r.add_argument("--edge-filter-mm", type=float, default=0.0, help="丢弃 3x3 邻域深度差 ≥ N 毫米的边缘/飞点像素（0=关闭；推荐 15–30）")
    r.add_argument("--smooth", type=int, default=0, help="Taubin 平滑迭代次数（如 10；让表面更连贯，0=关闭）")
    r.add_argument("--min-cluster-tris", type=int, default=0, help="丢弃三角面数小于 N 的碎片（如 200；0=关闭）")
    r.add_argument("--frame-stride", type=int, default=1)
    r.add_argument("--max-frames", type=int, default=0)
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--include-limited", action="store_true", help="也融合 trackingState=limited 的帧（默认只融合 normal）")
    r.add_argument("--calibrate", action="store_true", help="用高清照片里的 ArUco 标定板求尺度修正系数")
    r.add_argument("--board-center-mm", type=float, default=None, help="打印后实测的两码中心距（默认 144）")
    r.add_argument("--board-marker-mm", type=float, default=None, help="打印后实测的码边长（默认 45）")
    r.add_argument("--calib-max-photos", type=int, default=0)
    r.add_argument("--calib-stride", type=int, default=1)
    r.add_argument("--scale-override", type=float, default=None, help="手动指定最终尺度系数（真实米 = 系数 × ARKit 单位）")
    r.add_argument("--no-photogrammetry", action="store_true", help="不做 pycolmap 高清摄影测量")
    r.add_argument("--photo-stride", type=int, default=1)
    r.add_argument("--max-photos", type=int, default=0)
    r.add_argument("--matcher", choices=["auto", "exhaustive", "sequential"], default="auto")
    r.add_argument("--sift-max-size", type=int, default=2400, help="SIFT 前把照片缩到的最长边（像素）")
    r.add_argument("--sift-max-features", type=int, default=8192)
    r.add_argument(
        "--source", choices=["auto", "mesh", "tsdf"], default="auto",
        help="几何来源：auto（有新 App 导出的 ARKit 网格快照就用它，否则逐帧 TSDF）；mesh=只用 ARKit 网格；tsdf=只用逐帧深度融合",
    )
    r.set_defaults(func=cmd_reconstruct)

    dm = sub.add_parser("demo", help="合成已知场景自测（无需 iPhone）")
    dm.add_argument("--out", default="demo_out")
    dm.add_argument("--voxel-mm", type=float, default=5.0)
    dm.add_argument("--frames", type=int, default=18)
    dm.add_argument("--noise-mm", type=float, default=1.5)
    dm.add_argument("--arkit-scale", type=float, default=0.965)
    dm.add_argument("--board-photos", type=int, default=6)
    dm.add_argument("--no-calibrate", action="store_true")
    dm.add_argument("--photogrammetry", action="store_true", help="额外渲染多视角纹理照片并跑 pycolmap 摄影测量（较慢，约 40 秒）")
    dm.set_defaults(func=cmd_demo)

    vw = sub.add_parser("view", help="用 Open3D 交互窗口查看重建结果（可直接给输出目录或 .ply/.obj/.stl 文件）")
    vw.add_argument("path", help="重建输出目录（含 lidar_mesh.ply）或模型文件路径")
    vw.set_defaults(func=cmd_view)

    cf = sub.add_parser("cadfit", help="把扫描网格与 CAD 模型（Inventor 导出的 STL/OBJ/PLY）对齐，估计缩放并输出尺寸偏差")
    cf.add_argument("--scan", required=True, help="扫描网格，如 real_out/scanX/lidar_mesh.ply")
    cf.add_argument("--cad", required=True, help="CAD 网格：STL / OBJ / PLY（Inventor: 导出 → CAD 格式 → STL）")
    cf.add_argument("--out", required=True)
    cf.add_argument("--samples", type=int, default=160000, help="扫描表面采样点数")
    cf.add_argument("--cad-samples", type=int, default=220000, help="CAD 表面采样点数")
    cf.add_argument("--scale-mode", choices=["uniform", "rigid"], default="uniform",
                    help="uniform=自动估计一个统一缩放系数（推荐）；rigid=只用包围盒对角线比例，不估缩放")
    cf.add_argument("--inlier-mm", type=float, default=2.0, help="内点阈值（毫米，默认 2）")
    cf.add_argument("--seed", type=int, default=0)
    cf.add_argument("--no-preview", action="store_true", help="不生成对比预览 PNG")
    cf.set_defaults(func=cmd_cadfit)

    ms = sub.add_parser("measure", help="量扫描网格的外接盒三边（mm），可与官方尺寸对比：--expect 99,99,98.3")
    ms.add_argument("--scan", required=True, help="扫描网格 / 点云文件（PLY/OBJ/STL）")
    ms.add_argument("--expect", default=None, help="期望外形三边（mm，逗号分隔，如 99,99,98.3）")
    ms.add_argument("--unit-mm", type=float, default=1000.0, help="1 个扫描单位等于多少毫米（默认 1000，即 ARKit 米）")
    ms.add_argument("--crop", default=None, help="裁剪范围 minx,miny,minz,maxx,maxy,maxz（扫描单位），去背景用")
    ms.set_defaults(func=cmd_measure)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\n[interrupted]")
        return 130
    except Exception as exc:  # noqa: BLE001
        if getattr(args, "verbose", False):
            raise
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        print("（加 -v 查看完整堆栈）", file=sys.stderr)
        return 1
