"""Exercise both Warp implementations at both widths, including graph reuse."""

import numpy as np
import pytest
import warp as wp

from fast_collision_warp import WarpCollisionDetector
from meshlet_knn_warp import WarpMeshletCollisionDetector


def layers(n=12):
    points = np.tile(np.array([[0, 0, 0], [.003, 0, 0], [0, .003, 0]], np.float32), (n, 1))
    points[:, 2] = np.repeat(np.arange(n) * .0002, 3)
    return points, np.arange(3 * n, dtype=np.int32).reshape(-1, 3)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
def test_invalid_k(detector):
    with pytest.raises(ValueError, match="top_k"):
        detector(*layers(), top_k=6)


@pytest.mark.parametrize("detector", [WarpCollisionDetector, WarpMeshletCollisionDetector])
@pytest.mark.parametrize("k", [4, 8])
def test_cache_width(detector, k):
    d = detector(*layers(), top_k=k)
    d.encode(d.positions)
    wp.synchronize()
    d.reset()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)
    peak = np.zeros(2, int)
    for _ in range(16):
        wp.capture_launch(capture.graph)
        for i, pairs in enumerate(d.pairs()):
            assert len(np.unique(pairs, axis=0)) == len(pairs)
            x, y = pairs.T
            if i:
                assert np.all(x < y)
            else:
                assert np.all(x // 3 != y)
            peak[i] = max(peak[i], np.bincount(x).max(initial=0))
    np.testing.assert_array_equal(peak, [k, k])
