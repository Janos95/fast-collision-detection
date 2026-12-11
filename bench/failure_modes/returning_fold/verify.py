"""Check the recorded traces and recompute crossings using only Python 3."""
import json
from pathlib import Path
from zipfile import ZipFile

ARMS = ("bvh8", "hash1", "hash2", "meshlet")


def sub(a, b):
    return [x-y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def intersections(points, edges):
    # Independently intersect the segment with the plane, then test each side
    # of the triangle. The CUDA trial used a linear system instead.
    hits = []
    for i, (u, v) in enumerate(edges):
        j = int(u < 3)
        a, b, c = points[3*j:3*j+3]
        n = cross(sub(b, a), sub(c, a))
        p, q = points[u], points[v]
        s, t = dot(n, sub(p, a)), dot(n, sub(q, a))
        if s*t >= 0:
            continue
        r = [x+s/(s-t)*(y-x) for x, y in zip(p, q)]
        if all(dot(cross(sub(y, x), sub(r, x)), n) > 0 for x, y in ((a, b), (b, c), (c, a))):
            hits.append([i, j])
    return hits


def check(ok, label):
    if not ok:
        raise ValueError(label)


def verify(row, reference):
    arm = row["arm"]
    missed = arm in ("hash2", "meshlet")
    vbd, steps = row["vbd"], row["scores"]
    queries = vbd["queries"]
    check(len(steps) == 4 and len(queries) == 5, "query count")
    check([q["q"] for q in queries[:4]] == reference, "common input positions")
    check(not vbd["dropped"] and all(not q["dropped"] for q in queries), "solver drops")
    for i, step in enumerate(steps):
        empty = i == 2 or (i == 3 and missed)
        expected = [0, 0] if empty else [6, 9]
        check(not step["truncated"] and step["found"] == queries[i]["counts"] == expected, "output counts")
        check([len(step[k]) for k in ("vt", "ee")] == expected, "pair IDs")
        for key in ("critical_vt", "critical_ee", "top4_vt", "top4_ee"):
            check(step["window"][key] == 1, "three-step recall")
            check(step["single"][key] == int(i != 3 or not missed), "current recall")
    expected = [[1, 1], [3, 0]] if missed else []
    for i, q in enumerate(queries):
        check(all(n <= cap for n, cap in zip(q["counts"], vbd["capacity"])), "capacity")
        hits = intersections(q["q"], row["edges"])
        check(hits == q["crossings"] == (expected if i == 4 else []), "first crossing")
    check(intersections(vbd["end_q"], row["edges"]) == vbd["end_crossings"] == expected, "final crossings")


def main():
    with ZipFile(Path(__file__).with_name("traces.zip")) as z:
        reference = None
        for k in (4, 8):
            rows = [json.loads(line) for line in z.read(f"trials{k}.jsonl").splitlines()]
            check(len(rows) == 20 and all(r["k"] == k for r in rows), "trial count or K")
            if reference is None:
                reference = [q["q"] for q in rows[0]["vbd"]["queries"][:4]]
            for arm in ARMS:
                trials = [r for r in rows if r["arm"] == arm]
                check(sorted(r["block"] for r in trials) == list(range(5)), "repeat IDs")
                for row in trials:
                    verify(row, reference)
                failures = sum(bool(r["vbd"]["end_crossings"]) for r in trials)
                print(f"K={k} {arm}: {failures}/5 crossed")

            controls = [json.loads(line) for line in z.read(f"boundary{k}.jsonl").splitlines()]
            check(len(controls) == 112, "boundary rows")
            counts = {r["name"]: r["counts"][-1] for r in controls if r["arm"] == "hash2"}
            for name in ("peak_1.0", "peak_1.26", "phase_shift"):
                check(counts[name] == [6, 9], name)
            check(counts["peak_1.02"] == [0, 0], "miss at 1.02 radii")


if __name__ == "__main__":
    main()
