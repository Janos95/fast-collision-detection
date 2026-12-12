"""Exact distance checks on parallel planes with partial BVH8 groups."""
import numpy as np
import pytest
import warp as wp

from bvh8_warp import WarpBVH8CollisionDetector


@pytest.mark.parametrize("k", [4, 8])
@pytest.mark.parametrize("n", [1, 8, 9, 65])
def test_refit_and_top_k(k, n):
    # The origin projects onto every triangle. Each triangle has two
    # edges through that point and a diagonal outside the search radius.
    points = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), (n, 1))
    faces = np.arange(3 * n, dtype=np.int32).reshape(-1, 3)
    points[:, 2] = np.repeat(np.arange(n) * .001, 3)
    detector = WarpBVH8CollisionDetector(points, faces, .1, top_k=k)
    detector.encode(detector.positions)
    wp.synchronize()
    with wp.ScopedCapture() as capture:
        detector.encode(detector.positions)
    # Shuffle targets relative to the fixed tree and then move out of range.
    for step in (.001, .2):
        layers = np.r_[0, np.arange(n - 1, 0, -1)]
        points[:, 2] = np.repeat(layers * step, 3)
        detector.positions.assign(points)
        wp.capture_launch(capture.graph)
        vt, ee = detector.pairs()
        nearest = [i for i in np.argsort(layers) if i and layers[i] * step < .1]
        # Query edge 2 is vertical in XY. The other two sides of its
        # own triangle are excluded, and it touches all three sides in
        # projection. Compare distances to tolerate ties at the cutoff.
        np.testing.assert_array_equal(sorted(vt[vt[:, 0] == 0, 1]), sorted(nearest[:k]))
        targets = ee[ee[:, 0] == 2, 1]
        assert len(targets) == len(np.unique(targets))
        np.testing.assert_array_equal(sorted(layers[targets // 3]), np.repeat(layers[nearest], 3)[:k])
        if step > .1:
            assert not len(vt) and not len(ee)
