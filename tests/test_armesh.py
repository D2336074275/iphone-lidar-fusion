"""ARKit scene-reconstruction mesh snapshot (mesh.jsonl + binary blobs) tests."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from lifusion.armesh import fuse_armesh, has_armesh, load_armesh  # noqa: E402


class _StubScan:
    """Minimal stand-in for ScanData: only what armesh loading/colouring touches."""

    def __init__(self, path: Path):
        self.path = path
        self.frames = []


def _write_anchor(root: Path, anchor_id: str, verts_local: np.ndarray, tris: np.ndarray, T_rowmajor: np.ndarray):
    mesh_dir = root / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    vfile = f"mesh/{anchor_id}.v.f32"
    ifile = f"mesh/{anchor_id}.i.u32"
    (root / vfile).write_bytes(verts_local.astype("<f4").tobytes())
    (root / ifile).write_bytes(tris.astype("<u4").tobytes())
    rec = {
        "id": anchor_id,
        "transform": [float(x) for x in T_rowmajor.reshape(-1, order="F")],
        "vertexCount": int(len(verts_local)),
        "faceCount": int(len(tris)),
        "vertexFile": vfile,
        "indexFile": ifile,
    }
    with open(root / "mesh.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


class ArmeshTests(unittest.TestCase):
    def test_load_two_anchors_with_transforms(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # anchor A: unit square in local XY plane (1 m edge, 2 triangles) rotated 90 deg about Z, translated
            verts_a = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
            tris_a = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            T_a = np.eye(4)
            T_a[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
            T_a[:3, 3] = [1.0, 2.0, 3.0]
            _write_anchor(root, "AAA", verts_a, tris_a, T_a)
            # anchor B: another square, translated by (5, 0, 0)
            verts_b = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], dtype=np.float64)
            T_b = np.eye(4)
            T_b[:3, 3] = [5.0, 0.0, 0.0]
            _write_anchor(root, "BBB", verts_b, tris_a, T_b)

            self.assertTrue(has_armesh(root))
            scan = _StubScan(root)
            mesh, stats = load_armesh(scan, log=lambda s: None)
            self.assertEqual(stats["anchors"], 2)
            self.assertEqual(stats["raw_vertices"], 8)
            self.assertEqual(stats["raw_triangles"], 4)
            self.assertEqual(stats["vertices"], 8)
            self.assertEqual(stats["triangles"], 4)

            V = np.asarray(mesh.vertices)
            # A local (1,0,0) -> rotated (0,1,0) + (1,2,3) = (1,3,3)
            np.testing.assert_allclose(V[0], [1, 2, 3], atol=1e-6)
            np.testing.assert_allclose(V[1], [1, 3, 3], atol=1e-6)
            np.testing.assert_allclose(V[2], [0, 3, 3], atol=1e-6)
            # B is untouched except translation
            np.testing.assert_allclose(V[5], [7, 0, 0], atol=1e-6)

            out = fuse_armesh(scan, root / "out", save=False, log=lambda s: None)
            st = out["stats"]
            self.assertEqual(st["source"], "arkit_mesh")
            self.assertEqual(st["vertices"], 8)
            self.assertEqual(st["triangles"], 4)
            self.assertAlmostEqual(st["surface_area_m2"], 1.0 + 4.0, places=5)
            np.testing.assert_allclose(st["extent_m"], [7.0, 3.0, 3.0], atol=1e-6)

    def test_scale_and_cluster_filter(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # big square (2 triangles, 4 m^2)
            verts_big = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], dtype=np.float64)
            tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
            _write_anchor(root, "BIG", verts_big, tris, np.eye(4))
            # tiny isolated triangle far away
            verts_small = np.array([[10, 0, 0], [10.1, 0, 0], [10, 0.1, 0]], dtype=np.float64)
            _write_anchor(root, "TINY", verts_small, np.array([[0, 1, 2]], dtype=np.int64), np.eye(4))
            scan = _StubScan(root)
            raw, _ = load_armesh(scan, log=lambda s: None)
            self.assertEqual(len(raw.triangles), 3)
            out = fuse_armesh(scan, root / "o", min_cluster_tris=2, scale=0.5, save=False, log=lambda s: None)
            st = out["stats"]
            self.assertEqual(st["triangles"], 2)
            self.assertEqual(st["cluster_filter"]["clusters_before"], 2)
            self.assertEqual(st["cluster_filter"]["clusters_kept"], 1)
            self.assertAlmostEqual(st["surface_area_m2"], 4.0 * 0.25, places=5)
            np.testing.assert_allclose(st["extent_m"], [1.0, 1.0, 0.0], atol=1e-6)

    def test_missing_mesh(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertFalse(has_armesh(root))
            with self.assertRaises(FileNotFoundError):
                load_armesh(_StubScan(root), log=lambda s: None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
