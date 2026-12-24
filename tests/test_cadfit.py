"""Synthetic test for CAD alignment / scale estimation (needs open3d, trimesh, scipy)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from lifusion.cadfit import align_to_cad  # noqa: E402


def _make_cad():
    import trimesh

    box = trimesh.creation.box(extents=(0.20, 0.10, 0.05))
    cyl = trimesh.creation.cylinder(radius=0.022, height=0.06, sections=32)
    cyl.apply_translation((0.055, 0.0, 0.052))
    bump = trimesh.creation.icosphere(subdivisions=2, radius=0.02)
    bump.apply_translation((-0.06, 0.03, 0.04))
    return trimesh.util.concatenate([box, cyl, bump])


class TestCadFit(unittest.TestCase):
    def test_recovers_scale_and_pose(self):
        import trimesh

        rng = np.random.default_rng(7)
        cad = _make_cad()
        # scan = CAD * 1.03, rotated & translated, noise 0.35 mm, 8% faces dropped (partial coverage)
        th = np.deg2rad([10.0, -14.0, 22.0])
        cx, sx = np.cos(th[0]), np.sin(th[0])
        cy, sy = np.cos(th[1]), np.sin(th[1])
        cz, sz = np.cos(th[2]), np.sin(th[2])
        rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        r = rz @ ry @ rx
        t = np.array([0.30, -0.20, 0.42])
        scale = 1.03

        keep = np.flatnonzero(rng.random(len(cad.faces)) > 0.08)
        part = cad.submesh([keep], append=True)
        v = (part.vertices @ r.T) * scale + t
        v = v + rng.normal(0.0, 0.00035, size=v.shape)
        scan = trimesh.Trimesh(vertices=v, faces=part.faces, process=False)

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cad_path = td / "cad.stl"
            scan_path = td / "scan.ply"
            cad.export(cad_path)
            scan.export(scan_path)
            rep = align_to_cad(
                scan_path, cad_path, td / "out",
                samples=80000, cad_samples=110000, scale_mode="uniform",
                inlier_mm=2.0, preview=False, log=lambda s: None,
                seed=3,
            )

        tr = rep["transform"]
        mt = rep["metrics"]
        self.assertAlmostEqual(tr["scale"], scale, delta=0.02)
        self.assertLess(mt["cad_to_scan"]["median_mm"], 1.0)
        self.assertGreater(mt["cad_to_scan"]["fraction_within_inlier"], 0.85)
        self.assertLess(mt["scan_to_cad"]["median_mm"], 1.0)
        # rotation is rigid (orthonormal)
        rr = np.asarray(tr["rotation"])
        self.assertTrue(np.allclose(rr @ rr.T, np.eye(3), atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.det(rr)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
