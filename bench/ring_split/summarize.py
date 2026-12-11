"""Validate the ablation logs, then write Markdown tables to stdout. Python 3.9+."""

import csv
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SLEEVE = "12K Irregular Sleeve"
SCENES = ["8K Single-Layer Fold", "32K Single-Layer Fold", SLEEVE]
ARMS = ["hash", "meshlet", "meshlet-high"]
POLICIES = ["stock", "split1", "guard2", "split2", "tight2"]
KS = (4, 8)


def check(ok, what):
    if not ok:
        raise ValueError(str(what))


def read(path, keys):
    rows = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row.pop(k) for k in keys)
            check(key not in rows, ("duplicate", path, key))
            values = {k: float(v) if k.endswith("_ms") else int(v) for k, v in row.items()}
            check(all(math.isfinite(v) and v >= 0 for v in values.values()), key)
            rows[key] = values
    return rows


def reference(root):
    orig = read(HERE.parent / "contact_audit/results/capacity.csv", ("scene", "step"))
    cap = read(root / "capacity.csv", ("scene", "step", "k", "policy"))
    mask = read(root / "meshlet_mask.csv", ("scene", "step", "hops", "k"))
    check(len(orig) == 49 and len(cap) == 392 and len(mask) == 196, "reference coverage")
    for (scene, step), c in orig.items():
        base = cap[scene, step, "4", "stock"]
        check(c["kept_min"] <= base["nonstructural"] <= c["kept_max"], ("tie bounds", scene, step))
        check(base["eligible_nonstructural"] == c["eligible"], ("rest classification", scene, step))
        check(base["eligible1"] <= base["tight2"] <= base["eligible2"] <= base["static2"], scene)
        for k in ("4", "8"):
            for h in ("1", "2"):
                m = mask[scene, step, h, k]
                check(m["lost_by_tile_veto"] <= m["nonlocal_vt"], ("VT mask", scene, step))
            sizes = []
            for policy in ("stock", "split1", "split2", "guard2"):
                r = cap[scene, step, k, policy]
                check(
                    all(r[i] == base[i] for i in base if i not in ("slots", "nonstructural", "beyond2")),
                    scene,
                )
                check(max(r["nonstructural"], r["beyond2"]) <= r["slots"] <= int(k) * r["edges"], scene)
                if policy == "split2":
                    check(r["slots"] == r["beyond2"], scene)
                sizes.append(r["beyond2"])
            check(sizes[0] <= sizes[1] <= sizes[2] and sizes[0] <= sizes[3] <= sizes[2], scene)
    return cap, mask


def replay(root, cap):
    by_run = defaultdict(list)
    for k in KS:
        src = read(root / f"replay{k}.csv", ("scene", "step", "k", "arm", "policy"))
        steps = [(s, t) for s, t, b, p in cap if s in SCENES and b == "4" and p == "stock"]
        check(len(src) == len(steps) * len(ARMS) * len(POLICIES), ("replay coverage", k))
        for (s, t), a, p in product(steps, ARMS, POLICIES):
            key = s, t, str(k), a, p
            r = src[key]
            c = cap[s, t, "4", "stock"]
            check(r["original"] == c["slots"] and r["far"] == cap[s, t, "4", "split2"]["slots"], key)
            check(r["local"] == c["eligible2"] and r["direct"] == c["eligible1"], key)
            for field in ("original", "far", "local", "direct"):
                check(r[field + "_hits"] <= min(r[field], r["emitted"]), (key, field))
            check(r["far_hits"] + r["local_hits"] <= r["emitted"], key)
            check(0 < r["min_ms"] <= r["median_ms"] <= r["max_ms"], key)
            if p.startswith("split") or p == "tight2":
                check(r["direct_hits"] == r["direct"], ("one-ring misses", key))
            if p in ("split2", "tight2"):
                check(
                    r["local_hits"] == (r["local"] if p == "split2" else c["tight2"]), ("local misses", key)
                )
            by_run[s, k, a, p].append(r)
    results = {}
    for key, rows in by_run.items():
        check(len({r["median_ms"] for r in rows}) == 1, key)
        point = {"ms": rows[0]["median_ms"], "emitted": sum(r["emitted"] for r in rows)}
        for field in ("far", "original", "local"):
            point[field] = 100 * sum(r[field + "_hits"] for r in rows) / sum(r[field] for r in rows)
        results[key] = point
    return results


def newton(root, followup=False):
    raw = {}
    file = "followup.jsonl" if followup else "newton.jsonl"
    for line in (root / file).read_text().splitlines():
        r = json.loads(line)
        mode = "frame_ms" in r
        key = r["k"], ("hash" if r["arm"] == "st-knn" else r["arm"]), r["policy"], mode, r["trial"]
        check(
            key not in raw
            and r["scene"] == "crumple"
            and r["n"] == 180
            and r["vertices"] == 32400
            and r["size"] == 0.6
            and r["gap"] == 0.0055
            and r["rows"] == 128,
            key,
        )
        if mode:
            check(
                r["start_frame"] == 100
                and r["detections_per_frame"] == 20
                and 0 < r["frame_ms_min"] <= r["frame_ms"] <= r["frame_ms_max"] < math.inf,
                key,
            )
        else:
            counts = r["penetrations"]
            check(
                len(counts) == r["frames"] == 60
                and max(counts) == r["worst"]
                and min(counts) >= 0
                and sum(x > 0 for x in counts) == r["penetrating_frames"]
                and r["final"] == counts[-1]
                and r["dropped_contacts"] >= 0,
                key,
            )
        raw[key] = r
    results = {}
    selected = [
        (8, "hash", "stock"),
        (8, "hash", "split1"),
        (8, "meshlet-high", "stock"),
        (8, "meshlet-high", "split2"),
    ]
    for key in selected if followup else product(KS, ARMS, POLICIES):
        sims = [raw.pop((*key, False, t)) for t in range(10 if followup else 5)]
        timings = [] if followup else [raw.pop((*key, True, t))["frame_ms"] for t in range(3)]
        results[key] = {
            "fail": sum(r["worst"] > 0 for r in sims),
            "peak": max(r["worst"] for r in sims),
            "drops": sum(r["dropped_contacts"] for r in sims),
            "ms": median(timings) if timings else None,
        }
    check(not raw, "unexpected Newton trials")
    return results


def report(root):
    cap, mask = reference(root)
    gpu = replay(root, cap)
    solver = newton(root)
    print("# Ring ablation\n\n## Effect of skipping whole meshlets\n")
    print(
        "Fraction of nonlocal VT Top-4 slots blocked even with optimal tie choices. Each column uses its own distance cutoff in mesh hops.\n"
    )
    print("| Scene | 1 hop | 2 hops |\n|---|---:|---:|")
    for s in dict.fromkeys(k[0] for k in mask):
        row = []
        for h in ("1", "2"):
            obs = [v for (scene, _, hop, k), v in mask.items() if (scene, hop, k) == (s, h, "4")]
            n = sum(v["nonlocal_vt"] for v in obs)
            lost = sum(v["lost_by_tile_veto"] for v in obs)
            row.append(f"{100 * lost / n:.1f}% ({lost:,}/{n:,})" if n else "—")
        print("|", s, "|", row[0], "|", row[1], "|")
    for s in SCENES:
        print(f"\n## {s}\n")
        print(
            "Current-step EE recall (%), total emitted EE pairs over the evaluation steps and median GPU time per step.\n"
        )
        print(
            "| K | Method | Policy | Original | Beyond 2 hops | Local | EE pairs | GPU ms |\n|---:|---|---|---:|---:|---:|---:|---:|"
        )
        for key in product(KS, ARMS, POLICIES):
            r = gpu[(s,) + key]
            print(
                "| {} | {} | {} | {:.1f} | {:.1f} | {:.1f} | {:,} | {:.4f} |".format(
                    *key, r["original"], r["far"], r["local"], r["emitted"], r["ms"]
                )
            )
    print("\n## Newton VBD fine crumple\n")
    print(
        "Runs with crossings, worst peak count, sum of excess row entries sampled at frame ends, and separate frame timing.\n"
    )
    print("| K | Method | Policy | Runs | Peak | Excess | ms/frame |\n|---:|---|---|---:|---:|---:|---:|")
    for key, r in solver.items():
        print(
            "| {} | {} | {} | {}/5 | {} | {} | {:.2f} |".format(
                *key, r["fail"], r["peak"], r["drops"], r["ms"]
            )
        )

    print("\n## Additional K=8 trials\n")
    print("Separate outcomes for two comparisons selected after the first sweep.\n")
    print("| Method | Policy | Runs | Peak | Excess |\n|---|---|---:|---:|---:|")
    for (_, method, policy), r in newton(root, followup=True).items():
        print(f"| {method} | {policy} | {r['fail']}/10 | {r['peak']} | {r['drops']} |")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results")
