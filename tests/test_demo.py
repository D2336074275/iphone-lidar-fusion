"""End-to-end synthetic demo test (LiDAR TSDF + ArUco calibration).

Uses a coarse voxel size to keep the test fast; the photogrammetry branch is
exercised by `lifusion demo --photogrammetry` (slow, ~40 s, optional).
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

try:
    import open3d  # noqa: F401
    import cv2  # noqa: F401
    HAVE_DEPS = True
except Exception:  # noqa: BLE001
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "open3d / opencv not installed")
class DemoTests(unittest.TestCase):
    def test_synthetic_demo_recovers_scale_and_geometry(self):
        from lifusion.demo import run_demo

        tmp = Path(tempfile.mkdtemp(prefix="lifusion_demo_"))
        try:
            rep = run_demo(
                tmp, voxel_size=0.01, n_frames=8, noise_mm=1.0, arkit_scale=0.965,
                board_photos=5, calibrate=True, with_photogrammetry=False, log=lambda s: None,
            )
            calib = rep["calibration"]
            self.assertEqual(calib["method"], "triangulation")
            self.assertAlmostEqual(calib["scale_used"], 0.965, delta=0.01)
            acc = rep["accuracy"]
            self.assertLess(acc["mean_error_mm"], 6.0)
            self.assertLess(acc["p95_error_mm"], 15.0)
            self.assertTrue((Path(tmp) / "reconstruction" / "lidar_mesh.stl").exists())
            self.assertTrue((Path(tmp) / "reconstruction" / "report.json").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
