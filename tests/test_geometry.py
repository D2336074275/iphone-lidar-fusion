"""Geometry / calibration unit tests (pure numpy, fast)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from lifusion.calibration import _triangulate  # noqa: E402
from lifusion.photogrammetry import umeyama  # noqa: E402
from lifusion.scan import transform_cv_to_world_cv, transform_world_to_camera_cv  # noqa: E402


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class GeometryTests(unittest.TestCase):
    def test_camera_conventions_roundtrip_and_projection(self):
        rng = np.random.default_rng(0)
        # OpenCV camera at (0.3, -0.2, 1.2), identity rotation
        T_wc = np.eye(4)
        T_wc[:3, :3] = _rot_z(0.4)
        T_wc[:3, 3] = [0.3, -0.2, 1.2]
        # ARKit (OpenGL) camera-to-world = R_cv @ diag(1,-1,-1)
        D = np.diag([1.0, -1.0, -1.0])
        T_gl = T_wc.copy()
        T_gl[:3, :3] = T_wc[:3, :3] @ D
        frame = {"transform": [float(v) for v in T_gl.reshape(-1, order="F")], "intrinsics": [500, 500, 320, 240],
                 "imageWidth": 640, "imageHeight": 480}
        T_cv = transform_cv_to_world_cv(frame)
        np.testing.assert_allclose(T_cv, T_wc, atol=1e-9)
        T_cw = transform_world_to_camera_cv(frame)
        # a point 2 m in front of the camera should project to the principal point
        X = T_wc[:3, 3] + T_wc[:3, :3] @ np.array([0.0, 0.0, 2.0])
        cam = T_cw[:3, :3] @ X + T_cw[:3, 3]
        np.testing.assert_allclose(cam, [0, 0, 2.0], atol=1e-9)
        u, v = 500 * cam[0] / cam[2] + 320, 500 * cam[1] / cam[2] + 240
        self.assertAlmostEqual(u, 320.0)
        self.assertAlmostEqual(v, 240.0)
        # a point above the camera (+Z in ARKit world) must project above centre (v < cy)
        X2 = T_wc[:3, 3] + np.array([0.0, 0.0, 0.5])
        cam2 = T_cw[:3, :3] @ X2 + T_cw[:3, 3]
        self.assertLess(500 * cam2[1] / cam2[2] + 240, 240)

    def test_umeyama_recovers_similarity(self):
        rng = np.random.default_rng(1)
        src = rng.normal(size=(12, 3))
        s_true, R_true, t_true = 0.97, _rot_z(0.8), np.array([0.3, -0.2, 1.0])
        dst = s_true * (R_true @ src.T).T + t_true
        s, R, t = umeyama(src, dst, with_scale=True)
        self.assertAlmostEqual(s, s_true, places=9)
        np.testing.assert_allclose(R, R_true, atol=1e-9)
        np.testing.assert_allclose(t, t_true, atol=1e-9)
        s2, R2, t2 = umeyama(src, (R_true @ src.T).T + t_true, with_scale=False)
        self.assertAlmostEqual(s2, 1.0)
        np.testing.assert_allclose(R2, R_true, atol=1e-9)

    def test_triangulation_recovers_3d_point(self):
        rng = np.random.default_rng(2)
        X = np.array([0.32, -0.11, 0.21])
        obs = []
        for k in range(4):
            # camera on a circle looking at the origin-ish
            a = 0.5 * k
            T_wc = np.eye(4)
            T_wc[:3, :3] = _rot_z(a)
            T_wc[:3, 3] = [1.4 * np.cos(a), 1.4 * np.sin(a), 0.5]
            f = np.array([0.0, 0.0, 1.4]) - T_wc[:3, 3]
            z = (T_wc[:3, 3] - np.array([0.0, 0.0, 0.5]))
            z = z / np.linalg.norm(z)
            # build look-at basis
            up = np.array([0.0, 0.0, 1.0])
            x = np.cross(z, up)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            T_wc[:3, 0], T_wc[:3, 1], T_wc[:3, 2] = x, y, z
            K = np.array([[400.0, 0, 320], [0, 400, 240], [0, 0, 1]])
            R_cw = T_wc[:3, :3].T
            t_cw = -R_cw @ T_wc[:3, 3]
            P = K @ np.hstack([R_cw, t_cw.reshape(3, 1)])
            p = P @ np.append(X, 1.0)
            obs.append((P, p[0] / p[2] + rng.normal(0, 0.1), p[1] / p[2] + rng.normal(0, 0.1)))
        Xhat, rms = _triangulate(obs)
        np.testing.assert_allclose(Xhat, X, atol=2e-3)
        self.assertLess(rms, 0.5)


if __name__ == "__main__":
    unittest.main()
