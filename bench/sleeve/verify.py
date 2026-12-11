"""Verify raw frames and calculate run-level and matched-input summaries."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median, mean

from run import ARMS, clean


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder, stem, arm):
    audit = stem.startswith("audit-")
    gpu = arm in ARMS[1:]
    rows = list(csv.DictReader((folder / (stem + ".csv")).read_text().splitlines()))
    require(len(rows) == 144, stem + " frame count")
    for i, r in enumerate(rows, start=1):
        for field in r:
            r[field] = float(r[field]) if field in ("ms", "motion_mm", "tail_mm") else int(r[field])
            require(math.isfinite(r[field]), stem + " invalid " + field)
            if field != "tail_mm":
                require(r[field] >= 0, stem + " negative " + field)
        require(i == r["frame"] and (r["ms"] == 0) == audit, stem + " frame or timer")
        require(r["motion_mm"] < 100, stem + " unstable")
        for typ, size in (("vt", 1526), ("ee", 4516)):
            if gpu:
                k = int(arm[-1])
                cap = r["cap_" + typ]
                require(cap == k*size and 0 < r["found_" + typ + "_max"] <= cap, stem + " capacity")
                require(0 < r["max_" + typ + "_k"] <= k, stem + " width")
                require(r[typ] <= 4*r["found_" + typ + "_max"], stem + " count")
            if audit:
                require(r["hit_" + typ] <= min(r["ref_" + typ], r[typ]), stem + " coverage")
            else:
                require(not r["hit_" + typ] and not r["ref_" + typ], stem + " mixed modes")
        require((r["bytes"] > 0) == gpu, stem + " memory")
        if i > 1:
            for key in ("motion_mm", "found_vt_max", "found_ee_max", "bytes", "max_vt_k", "max_ee_k"):
                require(r[key] >= rows[i-2][key], stem + " non-monotone peak")
    require(rows[-1]["tail_mm"] > -25, stem + " stalled sleeve")
    return rows


def crossings(rows):
    hits = [r["cloth_edge"] + r["rigid_edge"] for r in rows]
    frames = [i for i, n in enumerate(hits, start=1) if n]
    return len(frames), max(hits), frames[0] if frames else None


def check_samples(folder, stem):
    data = json.loads((folder / (stem + ".json")).read_text())
    require(len(data) >= 2 and all(clean(s) for s in data), stem + " contention")
    require(data[0]["temp"] <= 70 and data[0]["load"] <= 8, stem + " hot start")
    return data


def verify(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    control = read(folder, "none", "none")
    stats = crossings(control)
    require(stats[0] > 0 and all(not r["vt"] and not r["ee"] for r in control),
            "A detached sleeve must produce visible crossings here")
    print("Response disabled (frames, peak, first)", stats)
    samples = []
    per_run = []
    reference = read(folder, "run-0-native", "native")
    for arm in ARMS:
        runs = []
        for rep in range(5):
            name = f"run-{rep}-{arm}"
            if manifest["monitored"]:
                samples.extend(check_samples(folder, name))
            rows = read(folder, name, arm)
            last = rows[-1]
            require(all(r["ee"] and r["vt"] for r in rows), name + " missing pairs")
            count, peak, first = crossings(rows)
            rec = dict(arm=arm, repeat=rep, crossing_frames=count, peak=peak, first=first,
                       ms=round(mean(r["ms"] for r in rows[12:]), 6),
                       bytes=last["bytes"], max_vt=last["found_vt_max"], cap_vt=last["cap_vt"],
                       max_ee=last["found_ee_max"], cap_ee=last["cap_ee"],
                       tail_mm=last["tail_mm"], motion_mm=last["motion_mm"])
            runs.append(rec)
            per_run.append(rec)
        times = [r["ms"] for r in runs]
        print(arm, "failures", sum(bool(r["crossing_frames"]) for r in runs),
              "ms/frame median [min,max]", round(median(times), 3), [round(v, 3) for v in (min(times), max(times))],
              "bytes", max(r["bytes"] for r in runs))
    if samples:
        print(len(samples), "telemetry samples, max C", max(s["temp"] for s in samples))
    targets = None
    for arm in ARMS[1:]:
        rows = read(folder, "audit-" + arm, arm)
        for r, ref in zip(rows, reference):
            for k in ["cloth_edge", "rigid_edge", "tail_mm", "motion_mm"]:
                require(r[k] == ref[k], "Replay trajectory mismatch")
        counts = [(r["ref_vt"], r["ref_ee"]) for r in rows]
        if targets is not None:
            require(counts == targets, "Different reference sets")
        targets = counts
        for typ in ("vt", "ee"):
            total = sum(r["ref_" + typ] for r in rows)
            hit = sum(r["hit_" + typ] for r in rows)
            print(arm, typ, f"{hit}/{total} ({100*hit/total:.3f}%)")
    return per_run


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    runs = verify(args.folder)
    if args.csv:
        with args.csv.open("w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=runs[0].keys())
            w.writeheader()
            w.writerows(runs)
