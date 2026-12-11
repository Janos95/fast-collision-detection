"""Two approaching cloth triangles. Evaluate Suite v3 Top-4 on their common prefix.

Use the project's warp_oracle bridge unchanged. The optional final substep uses
Newton VBD with the existing closed_loop.SwappedDetector, including its EE remap.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from score import Oracle

R = 0.0075
DT = 1.0 / 600
MARGIN = 0.002
ARMS = {"bvh8": dict(backend="bvh8", bvh_stride=1),
        "hash2": dict(backend="st-knn", hash_stride=2),
        "hash1": dict(backend="st-knn", hash_stride=1),
        "meshlet": dict(backend="meshlet-knn")}
NAMES = ("critical_vt", "critical_ee", "top4_vt", "top4_ee")


def motion(peak=1.02, end=0.24, shift=0.0):
    # Units of radius. Each piece translates rigidly. The slight tilt gives
    # a strict interior edge/triangle crossing instead of coplanar overlap.
    p = np.array([[-.35, 0., 0.], [.35, 0., 0.], [-.35, -.4, 0.],
                  [0., -.35, 0.], [0., .35, 0.], [.4, -.35, 0.]])
    p[3:, 2] = .04 * (p[3:, 1] + .10)
    gap = np.array([.40, .77, peak, end])
    sign = np.array([-1., -1., -1., 1., 1., 1.])
    q = np.repeat(p[None, :, :], len(gap), axis=0)
    q[:, :, 2] += gap[:, None] * sign[None, :] * .5
    v = np.zeros_like(p)
    v[:, 2] = -sign * .12 * R / DT
    faces = np.array([[0, 1, 2], [3, 4, 5]], np.uint32)
    return ((q + shift) * R).astype(np.float32), faces, v.astype(np.float32)


def crossings(p, faces, edges):
    # Solve the segment/triangle intersection in float64. Strict interiors.
    p = p.astype(np.float64)
    hits = []
    for i, (u, v) in enumerate(edges):
        for j, abc in enumerate(faces):
            if u in abc or v in abc:
                continue
            a, b, c = p[abc]
            m = np.column_stack((p[v] - p[u], a - b, a - c))
            if abs(np.linalg.det(m)) < 1.e-22:
                continue
            t, s, r = np.linalg.solve(m, a - p[u])
            if 0 < t < 1 and s > 0 and r > 0 and s + r < 1:
                hits.append([i, j])
    return hits


def validated(pairs, faces, edges, k):
    vt, ee = pairs
    assert np.all(vt[:, 0] < 6) and np.all(vt[:, 1] < len(faces))
    assert np.all(ee < len(edges)) and np.all(ee[:, 0] < ee[:, 1])
    assert all(a not in faces[b] for a, b in vt)
    assert all(not set(edges[a]).intersection(edges[b]) for a, b in ee)
    for a in pairs:
        assert len(a) == len(np.unique(a, axis=0))
        assert np.bincount(a[:, 0]).max(initial=0) <= k
    return [set(map(tuple, a.tolist())) for a in pairs]


def replay(fc, args, arm, q, faces):
    d = fc.CollisionDetector(q[0], faces, query_radius=R, **ARMS[arm])
    edges = d.edges.copy()
    oracle = Oracle(args.oracle, q[0], faces, edges)
    views, scores = [], []
    try:
        for i, x in enumerate(q):
            assert not crossings(x, faces, edges)
            pairs = d.detect(x, R)[:2]
            found = d.found_counts()
            assert found == tuple(map(len, pairs))
            views.append(validated(pairs, faces, edges, args.k))
            oracle.evaluate(x, R)
            scores.append(dict(step=i, vt=sorted(views[-1][0]), ee=sorted(views[-1][1]),
                               found=found, truncated=0,
                               single=dict(zip(NAMES, oracle.score(views[-1:]).tolist())),
                               window=dict(zip(NAMES, oracle.score(views[-3:]).tolist()))))
    finally:
        oracle.close()
        d.close()
    return scores, edges


def vbd(arm, q, faces, velocity, edges, scores):
    import newton
    import warp as wp
    import closed_loop as cl
    wp.config.quiet = True
    cl.ARMS[arm] = ARMS[arm]
    builder = newton.ModelBuilder(gravity=(0., 0., 0.))
    builder.add_cloth_mesh(
        pos=wp.vec3(0.), rot=wp.quat_identity(), scale=1.,
        vertices=[wp.vec3(*map(float, p)) for p in q[0]], indices=faces.ravel().tolist(),
        vel=wp.vec3(0.), density=.2, tri_ke=1e3, tri_ka=1e3, tri_kd=2e-4,
        edge_ke=1e-3, edge_kd=1e-2, particle_radius=.003)
    builder.color()
    model = builder.finalize(device="cuda:0")
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = 1e3, .1, .2
    solver = newton.solvers.SolverVBD(
        model, iterations=4, particle_enable_self_contact=True,
        particle_self_contact_margin=MARGIN, particle_self_contact_gap=R - MARGIN,
        particle_vertex_contact_buffer_size=128, particle_edge_contact_buffer_size=256,
        particle_topological_contact_filter_threshold=2)
    d = cl.SwappedDetector(solver, model, arm, 1)
    np.testing.assert_array_equal(d.det.edges, edges)
    a, b = model.state(), model.state()
    observed = []
    def observe(state, *, reset_reference=True):
        x = state.particle_q.numpy().copy()
        d.detect(state, reset_reference=reset_reference)
        counts = d.counters.numpy().tolist()
        lost = int(cl.dropped_contacts(solver.trimesh_collision_info))
        assert not lost
        # Independent absolute limit here is 6 VT and 9 EE (two disjoint faces).
        assert len(d.vt[0]) >= 6 and len(d.ee[0]) >= 9
        assert counts[0] <= 6 and counts[1] <= 9
        i = len(observed)
        if i < len(q):
            np.testing.assert_array_equal(x, q[i])
            for name, buf, n in zip(("vt", "ee"), (d.vt, d.ee), counts):
                actual = sorted(zip(buf[0].numpy()[:n].tolist(), buf[1].numpy()[:n].tolist()))
                assert actual == scores[i][name], (i, name, actual, scores[i][name])
        observed.append(dict(counts=counts, dropped=lost, crossings=crossings(x, faces, edges), q=x.tolist()))
    solver._collision_detection_penetration_free = observe
    for x in q[:-1]:
        a.particle_q.assign(x)
        observe(a)
    for state in (a, b):
        state.particle_q.assign(q[-1])
        state.particle_qd.assign(velocity)
        state.clear_forces()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(a, contacts)
    solver.step(a, b, model.control(), contacts, DT)
    assert len(observed) == 5
    final = b.particle_q.numpy()
    assert np.isfinite(final).all()
    result = dict(queries=observed, end_q=final.tolist(), end_crossings=crossings(final, faces, edges),
                  capacity=[len(d.vt[0]),len(d.ee[0])], dropped=sum(r["dropped"] for r in observed))
    d.det.close()
    return result


def check_k(fc, k):
    # The two-triangle probe alone cannot distinguish K=4 from K=8.
    # First test a separate dense stack with enough eligible pairs to fill K.
    faces = np.arange(36, dtype=np.uint32).reshape(-1, 3)
    q = np.tile([[0., 0., 0.], [.004, 0., 0.], [0., .004, 0.]], (12, 1)).astype(np.float32)
    q[:, 2] = np.repeat(np.arange(12), 3) * .0003
    for arm in ("bvh8", "hash2", "meshlet"):
        d = fc.CollisionDetector(q, faces, query_radius=R, **ARMS[arm])
        sizes = np.zeros(2, dtype=int)
        for _ in range(5):
            pairs = d.detect(q, R)[:2]
            assert tuple(map(len, pairs)) == d.found_counts()
            sizes = np.maximum(sizes, [np.bincount(a[:, 0]).max(initial=0) for a in pairs])
        d.close()
        assert tuple(sizes) == (k, k), (arm, k, sizes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("repo", "library", "oracle", "out"):
        p.add_argument("--" + s, type=Path, required=True)
    p.add_argument("--tag", default="control")
    p.add_argument("--k", type=int, choices=[4,8], default=4)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--vbd", action="store_true")
    args = p.parse_args()
    sys.path[:0] = [str(args.repo / "python"), str(args.repo / "bench/closed_loop")]
    import fast_collision as fc
    fc._find_library = lambda: args.library.resolve()
    check_k(fc, args.k)
    q, f, vel = motion()
    for block in range(args.repeat):
        for arm in args.arms:
            steps, edges = replay(fc, args, arm, q, f)
            out = dict(block=block, tag=args.tag, arm=arm, k=args.k, scores=steps, edges=edges.tolist())
            if args.vbd:
                out["vbd"] = vbd(arm, q, f, vel, edges, steps)
            with args.out.open("a") as log:
                print(json.dumps(out, allow_nan=False), file=log)
            v = out.get("vbd", {})
            print(args.tag, block, arm, [s["found"] for s in steps],
                  "prediction", [x["crossings"] for x in v.get("queries",[])][4:],
                  "end", v.get("end_crossings"), flush=True)

if __name__ == "__main__":
    main()
