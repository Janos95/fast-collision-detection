import itertools

import numpy as np
import pytest
import warp as wp

from split_collision_warp import SearchConfig, WarpSplitCollisionDetector
from test_warp_widths import layers


@pytest.mark.parametrize("a,b,ka,kb", list(itertools.product(("hash", "meshlet"), ("hash", "meshlet"), (4, 8), (4, 8))))
def test_body_budgets(a, b, ka, kb):
    p, f = layers(24)
    labels = np.repeat(np.arange(24) % 2, 3)
    d = WarpSplitCollisionDetector(p, f, labels, self_contact=SearchConfig(a, ka),
                                   external_contact=SearchConfig(b, kb, 1))
    assert d.self_contacts.faces is d.external_contacts.faces
    d.encode(d.positions)
    wp.synchronize()
    d.reset()
    with wp.ScopedCapture() as capture:
        d.encode(d.positions)
    peak = np.zeros(2, int)
    edges = labels[d.edges[:, 0]]
    for _ in range(16):
        wp.capture_launch(capture.graph)
        results = d.pairs()
        for i, (src, dst) in enumerate(((labels, labels[f[:, 0]]), (edges, edges))):
            total = np.zeros(len(src), int)
            for cross, k in enumerate((ka, kb)):
                pairs = results[cross][i]
                x, y = pairs.T
                assert np.all((src[x] != dst[y]) == cross)
                assert len(np.unique(pairs, axis=0)) == len(pairs)
                counts = np.bincount(x, minlength=len(src))
                assert counts.max() <= k
                total += counts
            peak[i] = max(peak[i], total.max())
    np.testing.assert_array_equal(peak, [ka + kb, ka + kb])
    p[labels == 1, 2] += 1
    d.positions.assign(p)
    wp.capture_launch(capture.graph)
    assert not any(map(len, d.pairs()[1]))


def test_disabled_and_validation():
    p, f = layers()
    labels = np.repeat(np.arange(12), 3)
    spec = SearchConfig("meshlet")
    with pytest.raises(ValueError, match="triangle"):
        WarpSplitCollisionDetector(p, f, np.arange(len(p)), self_contact=spec)
    d = WarpSplitCollisionDetector(p, f, labels, external_contact=spec)
    a, b = d.detect(p)
    assert a is None and all(map(len, b))
    d = WarpSplitCollisionDetector(p, f, labels, self_contact=spec)
    a, b = d.detect(p)
    assert not any(map(len, a)) and b is None
