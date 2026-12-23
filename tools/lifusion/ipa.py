"""Inspect an iOS .ipa archive on any OS (no Xcode required).

Used to sanity-check the unsigned IPA produced by CI before handing it to
Sideloadly: bundle id, executable name, architectures, minimum iOS version,
presence of assets and code-signature directory.
"""

from __future__ import annotations

import hashlib
import plistlib
import struct
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

CPU_TYPE_ARM64 = 0x0100000C
CPU_TYPE_ARM64_32 = 0x0200000C
CPU_TYPE_X86_64 = 0x01000007
CPU_TYPE_ARM = 12
_MACH_NAMES = {
    CPU_TYPE_ARM64: "arm64",
    CPU_TYPE_ARM64_32: "arm64_32",
    CPU_TYPE_X86_64: "x86_64",
    CPU_TYPE_ARM: "armv7",
}


def macho_architectures(data: bytes) -> List[str]:
    """Return CPU architecture names found in a Mach-O or universal binary."""
    if len(data) < 8:
        return []
    magic_le = struct.unpack_from("<I", data, 0)[0]
    if magic_le in (0xFEEDFACF, 0xFEEDFACE):  # thin, little endian
        cputype = struct.unpack_from("<I", data, 4)[0] & 0xFFFFFFFF
        return [_MACH_NAMES.get(cputype, f"cpu-0x{cputype:x}")]
    magic_be = struct.unpack_from(">I", data, 0)[0]
    if magic_be in (0xFEEDFACF, 0xFEEDFACE):  # thin, big endian (unusual)
        cputype = struct.unpack_from(">I", data, 4)[0]
        return [_MACH_NAMES.get(cputype, f"cpu-0x{cputype:x}")]
    # FAT_MAGIC / FAT_MAGIC_64 are stored big-endian.
    if magic_be == 0xCAFEBABE:
        if len(data) < 8:
            return []
        n = struct.unpack_from(">I", data, 4)[0]
        out: List[str] = []
        for i in range(min(n, 16)):
            off = 8 + i * 20
            if off + 4 > len(data):
                break
            cputype = struct.unpack_from(">I", data, off)[0]
            out.append(_MACH_NAMES.get(cputype, f"cpu-0x{cputype:x}"))
        return out
    if magic_be == 0xCAFEBABF:  # 64-bit fat header
        if len(data) < 8:
            return []
        n = struct.unpack_from(">I", data, 4)[0]
        out = []
        for i in range(min(n, 16)):
            off = 8 + i * 32
            if off + 4 > len(data):
                break
            cputype = struct.unpack_from(">I", data, off)[0]
            out.append(_MACH_NAMES.get(cputype, f"cpu-0x{cputype:x}"))
        return out
    return []


def _find_app_dir(names: List[str]) -> Optional[str]:
    for n in names:
        parts = n.split("/")
        if len(parts) >= 2 and parts[0] == "Payload" and parts[1].endswith(".app"):
            return "Payload/" + parts[1]
    return None


def inspect_ipa(path: str | Path) -> Dict[str, object]:
    """Open an IPA and return a JSON-serialisable inspection report."""
    p = Path(path)
    result: Dict[str, object] = {
        "path": str(p), "exists": p.is_file(),
        "errors": [], "warnings": [], "ok": False,
    }
    errors: List[str] = result["errors"]  # type: ignore[assignment]
    warnings: List[str] = result["warnings"]  # type: ignore[assignment]
    if not p.is_file():
        errors.append(f"file not found: {p}")
        return result
    result["bytes"] = p.stat().st_size
    result["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()

    try:
        zf = zipfile.ZipFile(p)
    except zipfile.BadZipFile as exc:
        errors.append(f"not a zip/ipa: {exc}")
        return result
    with zf:
        names = zf.namelist()
        bad = zf.testzip()
        if bad is not None:
            errors.append(f"corrupt zip member: {bad}")
        app_dir = _find_app_dir(names)
        if not app_dir:
            errors.append("no Payload/*.app directory inside the archive")
            return result
        result["app_dir"] = app_dir
        result["files"] = len(names)

        info_name = app_dir + "/Info.plist"
        if info_name not in names:
            errors.append(f"missing {info_name}")
            return result
        try:
            info = plistlib.loads(zf.read(info_name))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"cannot parse Info.plist: {exc}")
            return result
        result["bundle_id"] = info.get("CFBundleIdentifier")
        result["bundle_name"] = info.get("CFBundleName")
        result["display_name"] = info.get("CFBundleDisplayName")
        result["version"] = info.get("CFBundleShortVersionString")
        result["build"] = info.get("CFBundleVersion")
        result["minimum_os"] = info.get("MinimumOSVersion")
        result["platform"] = info.get("DTPlatformName")
        result["sdk"] = info.get("DTSDKName")
        result["xcode"] = info.get("DTXcode")
        result["device_family"] = info.get("UIDeviceFamily")
        result["executable"] = info.get("CFBundleExecutable")

        exe_name = app_dir + "/" + str(info.get("CFBundleExecutable") or "")
        archs: List[str] = []
        if exe_name in names:
            archs = macho_architectures(zf.read(exe_name))
        else:
            errors.append(f"missing executable {exe_name}")
        result["architectures"] = archs
        if not archs:
            errors.append("cannot determine architectures (not a Mach-O binary?)")
        elif "arm64" not in archs:
            errors.append(f"executable is not arm64 (architectures: {archs})")
        if info.get("DTPlatformName") not in (None, "iphoneos"):
            errors.append(f"unexpected platform {info.get('DTPlatformName')!r}")
        if info.get("CFBundlePackageType") not in (None, "APPL"):
            errors.append(f"unexpected package type {info.get('CFBundlePackageType')!r}")

        sig_dir = app_dir + "/_CodeSignature/"
        result["has_code_signature"] = any(n.startswith(sig_dir) for n in names)
        if result["has_code_signature"]:
            result["embedded_provision"] = (app_dir + "/embedded.mobileprovision") in names
            warnings.append("bundle carries a signature; re-signing still applies in Sideloadly")
        else:
            warnings.append("unsigned bundle (no _CodeSignature); Sideloadly must sign it with your Apple ID")

        for required in ("Assets.car", "PkgInfo"):
            if (app_dir + "/" + required) not in names:
                warnings.append(f"missing {required} in app bundle")
        result["ok"] = not errors
    return result


def format_report(rep: Dict[str, object]) -> str:
    lines = [
        f"IPA: {rep.get('path')}",
        f"  sha256 : {rep.get('sha256', '-')}",
        f"  size   : {int(rep.get('bytes') or 0) / 1048576:.2f} MB",
        f"  app    : {rep.get('app_dir', '-')}",
        f"  bundle : {rep.get('bundle_id')}  ({rep.get('display_name')})",
        f"  version: {rep.get('version')} ({rep.get('build')})",
        f"  min iOS: {rep.get('minimum_os')}   platform={rep.get('platform')} sdk={rep.get('sdk')} xcode={rep.get('xcode')}",
        f"  archs  : {', '.join(rep.get('architectures') or []) or '-'}",
        f"  signed : {rep.get('has_code_signature')}",
        f"  result : {'OK' if rep.get('ok') else 'FAIL'}",
    ]
    for e in rep.get("errors") or []:
        lines.append(f"  ERROR: {e}")
    for w in rep.get("warnings") or []:
        lines.append(f"  note : {w}")
    return "\n".join(lines)


def _parse_fat_archs(data: bytes) -> List[int]:
    """Helper used by tests: return raw cputypes from a minimal thin/fat file."""
    if len(data) < 8:
        return []
    magic = struct.unpack_from(">I", data, 0)[0]
    if magic == 0xCAFEBABE:
        n = struct.unpack_from(">I", data, 4)[0]
        return [struct.unpack_from(">I", data, 8 + i * 20)[0] for i in range(n)]
    return []
