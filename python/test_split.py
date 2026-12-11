"""Run with python3 python/test_split.py after scripts/build_cuda_split.sh."""

import itertools
import unittest
from pathlib import Path

import numpy as np
from fast_collision import SearchConfig, SplitCollisionDetector

# Same dense capacity fixture as bench/body_caches/checkWidths.
faces = np.arange(72, dtype=np.uint32).reshape(-1, 3)
pos = np.tile(np.array([[0, 0, 0], [0.003, 0, 0], [0, 0.003, 0]], np.float32), (24, 1))
pos[:, 2] = np.repeat(np.arange(24) * 0.0002, 3)
ids = np.repeat(np.arange(24) % 2, 3)


class Validation(unittest.TestCase):
    def test_invalid(self):
        for labels in (ids[:-1], ids - 1, ids.astype(float), np.arange(len(ids))):
            with self.assertRaises(ValueError):
                SplitCollisionDetector(pos, faces, labels, self_contact=SearchConfig())
        for spec in (
            None,
            SearchConfig(k=6),
            SearchConfig(stride=0),
            SearchConfig(query_radius=np.nan),
            SearchConfig(backend="bvh8"),
        ):
            with self.assertRaises(ValueError):
                SplitCollisionDetector(pos, faces, ids, external_contact=spec)


@unittest.skipUnless(
    (Path(__file__).resolve().parents[1] / ".build/cuda-split/libFastCollisionSplitCUDA.so").exists(),
    "build optional CUDA split library first",
)
class Split(unittest.TestCase):
    def test_widths_and_classes(self):
        for a, b, ka, kb in itertools.product(("meshlet", "hash"), ("meshlet", "hash"), (4, 8), (4, 8)):
            with self.subTest(self_backend=a, external=b, widths=(ka, kb)):
                det = SplitCollisionDetector(
                    pos,
                    faces,
                    ids,
                    self_contact=SearchConfig(a, ka, 2),
                    external_contact=SearchConfig(b, kb, 1),
                )
                edge_ids = ids[det.edges[:, 0]]
                peak = np.zeros(2, int)
                for _ in range(32):
                    results = det.detect(pos)
                    for kind, (src, dst) in enumerate(((ids, ids[faces[:, 0]]), (edge_ids, edge_ids))):
                        total = np.zeros(len(src), int)
                        for cross, k in enumerate((ka, kb)):
                            pairs = results[cross][kind]
                            x, y = pairs.T
                            self.assertTrue(np.all((src[x] != dst[y]) == cross))
                            self.assertEqual(len(np.unique(pairs, axis=0)), len(pairs))
                            counts = np.bincount(x, minlength=len(src))
                            self.assertLessEqual(counts.max(), k)
                            total += counts
                        peak[kind] = max(peak[kind], total.max())
                self.assertEqual(list(peak), [ka + kb, ka + kb])
                det.close()

    def test_independent_handles(self):
        for backend in ("hash", "meshlet"):
            spec = SearchConfig(backend, 8)
            a = SplitCollisionDetector(pos, faces, ids, external_contact=spec)
            b = SplitCollisionDetector(pos, faces, ids * 0, external_contact=spec)
            for _ in range(3):
                disabled, external = a.detect(pos)
                self.assertIsNone(disabled)
                self.assertTrue(all(map(len, external)))
                self.assertFalse(any(map(len, b.detect(pos)[1])))
                a.reset()
            a.close()
            b.close()

    def test_large_mesh(self):
        # First and last triangles touch, with labels beyond the old static buffer.
        n = 5500
        points = np.tile(pos[:3], (n, 1))
        points[:, 2] = np.repeat(np.arange(n) * .02, 3)
        points[-3:, 2] = .0003
        labels = np.repeat(np.arange(n), 3)
        triangles = np.arange(len(points)).reshape(-1, 3)
        for backend in ("meshlet", "hash"):
            spec = SearchConfig(backend, meshlet_high_recall=(backend == "meshlet"))
            det = SplitCollisionDetector(points, triangles, labels, external_contact=spec)
            _, (vt, _) = det.detect(points)
            self.assertTrue(len(vt))
            self.assertTrue(np.all(labels[vt[:, 0]] != vt[:, 1]))
            det.close()

    def test_radii(self):
        for backend in ("hash", "meshlet"):
            tiny = SearchConfig(backend, query_radius=0.00005)
            broad = SearchConfig(backend)
            det = SplitCollisionDetector(pos, faces, ids, self_contact=broad, external_contact=tiny)
            a, b = det.detect(pos)
            self.assertTrue(all(map(len, a)))
            self.assertFalse(any(map(len, b)))
            det.close()
            det = SplitCollisionDetector(pos, faces, ids, self_contact=tiny)
            a, b = det.detect(pos)
            self.assertIsNone(b)
            self.assertFalse(any(map(len, a)))
            det.close()


if __name__ == "__main__":
    unittest.main()
