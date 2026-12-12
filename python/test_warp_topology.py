"""Check the packed-key builder against the original insertion order."""
import numpy as np

from warp_collision_base import build_topology, face_edge_ids


def test_edge_and_overflow_order():
    # Nonmanifold fan, reversed winding, isolated vertex and repeated sides.
    faces = np.array([[0, 1, i] for i in range(2, 21)] + [[2, 1, 0], [3, 3, 4]], np.int32)
    expected = {}
    sides = []
    for face in faces:
        row = []
        for a, b in zip(face, np.roll(face, -1)):
            row.append(expected.setdefault(tuple(sorted((a, b))), len(expected)))
        sides.append(row)
    edges, probes, offsets, overflow = build_topology(22, faces, full=True)
    np.testing.assert_array_equal(edges, list(expected))
    np.testing.assert_array_equal(face_edge_ids(faces, edges), sides)
    rings = [[] for _ in probes]
    for a, b in expected:
        rings[a].append(b)
        rings[b].append(a)
    for v, neighbors in enumerate(rings):
        actual = probes[v][probes[v] >= 0].tolist()
        actual.extend(overflow[offsets[v]:offsets[v + 1]])
        assert actual == neighbors
