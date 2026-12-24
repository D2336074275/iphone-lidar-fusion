"""USB export of scans from the iPhone app via pymobiledevice3 (Windows-friendly)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

APP_BUNDLE_ID = "com.dafeiyu.lidarfusion"


def default_pmd3_path() -> Optional[Path]:
    """Locate the vendored pymobiledevice3 tree (workspace/.tools/pmd3)."""
    env = os.environ.get("PYMOBILEDEVICE3_PATH")
    candidates = []
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve()
    # <workspace>/lidar-fusion/tools/lifusion/usb.py -> parents[3] == <workspace>
    for up in (3, 2, 4):
        if len(here.parents) > up:
            candidates.append(here.parents[up] / ".tools" / "pmd3")
    for c in candidates:
        if (c / "pymobiledevice3").is_dir():
            return c
    return None


def _env(pmd3_path: Optional[str | Path] = None) -> Dict[str, str]:
    env = os.environ.copy()
    p = Path(pmd3_path) if pmd3_path else default_pmd3_path()
    if p and p.is_dir():
        old = env.get("PYTHONPATH", "")
        if str(p) not in old.split(os.pathsep):
            env["PYTHONPATH"] = str(p) + (os.pathsep + old if old else "")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    return env


def _run(
    args: List[str],
    *,
    pmd3_path: Optional[str | Path] = None,
    timeout: float = 600,
    log: Callable[[str], None] = lambda *_: None,
) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "pymobiledevice3", *args]
    log("[usb] " + " ".join(cmd[1:]))
    return subprocess.run(cmd, env=_env(pmd3_path), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def list_devices(
    *, pmd3_path: Optional[str | Path] = None, timeout: float = 45
) -> List[Dict[str, Any]]:
    """Return USB-connected iOS devices (empty list when none / usbmuxd down)."""
    res = _run(["usbmux", "list"], pmd3_path=pmd3_path, timeout=timeout)
    out = (res.stdout or "").strip()
    start, end = out.find("["), out.rfind("]")
    if start == -1 or end == -1:
        raise RuntimeError(f"cannot parse usbmux output (exit {res.returncode}): {out[:300]} {res.stderr[:300]}")
    raw = json.loads(out[start : end + 1])
    devices = []
    for item in raw:
        props = item.get("Properties") or {}
        devices.append(
            {
                "udid": item.get("Identifier") or item.get("UniqueDeviceID") or "",
                "device_id": item.get("DeviceID"),
                "name": props.get("DeviceName") or "iPhone",
                "ios": props.get("ProductVersion") or "",
                "build": props.get("BuildVersion") or "",
            }
        )
    return devices


def _installed_ids(text: str, base: str = APP_BUNDLE_ID) -> List[str]:
    """Bundle ids in ``apps list`` output that belong to our app.

    Sideloadly installs a free-provisioning build under ``<base>.<TEAMID>`` (the
    app's ALTBundleIdentifier keeps the original ``<base>``), so a pull must use
    the suffixed id, not the original one. Longest (most specific) id first.
    """
    ids = set(re.findall(re.escape(base) + r"(?:\.[A-Za-z0-9]+)?", text))
    return sorted(ids, key=lambda s: (-len(s), s))


def find_app(
    udid: str,
    *,
    bundle_id: str = APP_BUNDLE_ID,
    pmd3_path: Optional[str | Path] = None,
    timeout: float = 120,
) -> Dict[str, Any]:
    """Check whether the scanner app is installed; returns installed flag + bundle ids."""
    res = _run(["apps", "list", "--udid", udid, "--type", "User"], pmd3_path=pmd3_path, timeout=timeout)
    text = (res.stdout or "") + "\n" + (res.stderr or "")
    ids = _installed_ids(text, bundle_id)
    resolved = ids[0] if ids else bundle_id
    return {
        "bundle_id": resolved,
        "requested_bundle_id": bundle_id,
        "installed": bool(ids) or bundle_id in text,
        "matching_bundle_ids": ids,
        "user_apps": ids,
        "exit_code": res.returncode,
    }


def pull_scans(
    udid: str,
    dest: str | Path,
    *,
    bundle_id: Optional[str] = None,
    scan_id: Optional[str] = None,
    pmd3_path: Optional[str | Path] = None,
    timeout: float = 7200,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Copy one scan, or every scan (Documents/Scans), from the iPhone to ``dest``.

    Multiple raw USB/RangeAndDepth sessions cannot be open at once on Windows;
    make sure no other pymobiledevice3/libimobiledevice tool holds the device.

    Uses the full-container house_arrest session and the path ``Documents/Scans``.
    (``apps pull --documents`` resolves ``Scans`` against the wrong root and fails
    with AFC OBJECT_NOT_FOUND on iOS 18.5, even though the folder exists.)
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    bundle = bundle_id or APP_BUNDLE_ID
    if bundle == APP_BUNDLE_ID:
        try:
            info = find_app(udid, bundle_id=APP_BUNDLE_ID, pmd3_path=pmd3_path, timeout=120)
            if info.get("matching_bundle_ids"):
                bundle = info["matching_bundle_ids"][0]
                log(f"[usb] installed bundle id: {bundle}")
        except Exception as exc:  # noqa: BLE001
            log(f"[usb] bundle id lookup failed, trying {bundle}: {exc}")
    remote = f"Documents/Scans/{scan_id}" if scan_id else "Documents/Scans"
    res = _run(
        ["apps", "pull", "--udid", udid, bundle, remote, str(dest)],
        pmd3_path=pmd3_path,
        timeout=timeout,
        log=log,
    )
    local = dest
    stdout_tail = "\n".join((res.stdout or "").splitlines()[-6:])
    stderr_tail = "\n".join((res.stderr or "").splitlines()[-12:])
    log(stdout_tail)
    if stderr_tail:
        log(stderr_tail)

    # Locate pulled manifests. Depending on pymobiledevice3 version the files
    # may land directly in `local` or in `local/<scanId>`.
    manifests: List[Path] = []
    seen = set()
    for cand in [local] + ([dest] if not scan_id else []):
        for mp in list(cand.rglob("manifest.json"))[:200]:
            d = mp.parent
            if d not in seen:
                seen.add(d)
                manifests.append(d)
    if not manifests:
        # fall back to any manifest under dest
        for mp in list(dest.rglob("manifest.json"))[:200]:
            d = mp.parent
            if d not in seen:
                seen.add(d)
                manifests.append(d)

    ok = res.returncode == 0 and bool(manifests)
    result = {
        "ok": ok,
        "exit_code": res.returncode,
        "dest": str(dest),
        "scan_dirs": [str(m) for m in manifests],
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }
    if not ok:
        result["hint"] = (
            "Common causes: iPhone locked / 'Trust This Computer' not accepted; "
            "another tool is using the USB session; the app has never opened its Documents folder; "
            "or the app is not installed. Unlock the phone and retry."
        )
    return result
