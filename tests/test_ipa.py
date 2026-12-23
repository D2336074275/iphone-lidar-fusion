import io
import plistlib
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from lifusion.ipa import inspect_ipa, macho_architectures  # noqa: E402


def _make_ipa(path: Path, cputype: int, bundle_id: str = "com.dafeiyu.lidarfusion") -> None:
    app = "Payload/LiDARFusion.app"
    info = {
        "CFBundleIdentifier": bundle_id,
        "CFBundleExecutable": "LiDARFusion",
        "CFBundleDisplayName": "LiDAR Fusion",
        "CFBundleShortVersionString": "1.0.0",
        "CFBundleVersion": "1",
        "CFBundlePackageType": "APPL",
        "MinimumOSVersion": "17.0",
        "DTPlatformName": "iphoneos",
        "DTSDKName": "iphoneos17.0",
        "UIDeviceFamily": [1, 2],
    }
    macho = struct.pack("<I", 0xFEEDFACF) + struct.pack("<I", cputype) + b"\x00" * 24
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(app + "/Info.plist", plistlib.dumps(info))
        zf.writestr(app + "/LiDARFusion", macho)
        zf.writestr(app + "/Assets.car", b"car")
        zf.writestr(app + "/PkgInfo", b"APPL????")


class IpaTests(unittest.TestCase):
    def test_macho_architectures_thin_and_fat(self):
        thin = struct.pack("<I", 0xFEEDFACF) + struct.pack("<I", 0x0100000C) + b"\x00" * 8
        self.assertEqual(macho_architectures(thin), ["arm64"])
        fat = struct.pack(">II", 0xCAFEBABE, 2)
        fat += struct.pack(">II", 0x01000007, 3) + b"\x00" * 12
        fat += struct.pack(">II", 0x0100000C, 3) + b"\x00" * 12
        self.assertEqual(macho_architectures(fat), ["x86_64", "arm64"])

    def test_inspect_ipa_arm64_ok(self):
        with tempfile.TemporaryDirectory() as td:
            ipa = Path(td) / "t.ipa"
            _make_ipa(ipa, 0x0100000C)
            rep = inspect_ipa(ipa)
            self.assertTrue(rep["ok"], rep)
            self.assertEqual(rep["architectures"], ["arm64"])
            self.assertEqual(rep["bundle_id"], "com.dafeiyu.lidarfusion")
            self.assertFalse(rep["has_code_signature"])
            self.assertEqual(len(rep["sha256"]), 64)

    def test_inspect_ipa_rejects_x86(self):
        with tempfile.TemporaryDirectory() as td:
            ipa = Path(td) / "t.ipa"
            _make_ipa(ipa, 0x01000007)
            rep = inspect_ipa(ipa)
            self.assertFalse(rep["ok"])
            self.assertTrue(any("not arm64" in e for e in rep["errors"]))


if __name__ == "__main__":
    unittest.main()
