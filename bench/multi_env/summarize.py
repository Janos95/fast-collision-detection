"""Validate a full sweep and print its largest-world Markdown table."""
import csv
import math
from pathlib import Path
import sys

MODES = ("hash", "fast", "meshlet", "bvh", "amort", "grid")
SIZES = (2048, 8192)
WORLDS = (1, 4, 16, 64, 256)


def read(path):
    missing = {(m, n, w, s) for m in MODES for n in SIZES
               for w in WORLDS for s in {1, min(w, 8)}}
    rows = {}
    with open(path, newline="") as source:
        for r in csv.DictReader(source):
            key = (r.pop("mode"), int(r.pop("vertices")), int(r.pop("worlds")),
                   int(r.pop("streams")))
            if key not in missing:
                raise ValueError(f"Unexpected or duplicate result {key}")
            missing.remove(key)
            d = {name: float(x) for name, x in r.items()}
            if not all(math.isfinite(x) and x > 0 for x in d.values()):
                raise ValueError(f"Bad measurement for {key}")
            ms, peak, w = d["batch_ms"], d["peak_sampled_mib"], key[2]
            # Allow rounding to the CSV's displayed precision.
            if not (d["min_ms"] <= ms <= d["max_ms"] and d["created_mib"] <= peak
                    and abs(d["ms_per_world"] * w - ms) <= (w + 1) * 5.01e-7
                    and abs(d["mib_per_world"] * w - peak) <= (w + 1) * 5.01e-4
                    and abs(d["world_steps_per_s"] * ms - w * 1000)
                    <= 0.051 * ms + 5.01e-7 * d["world_steps_per_s"]):
                raise ValueError(f"Inconsistent units for {key}")
            rows[key] = d
    if missing:
        raise ValueError(f"Missing {len(missing)} results")
    return rows


if __name__ == "__main__":
    data = read(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("results.csv"))
    print("| Vertices | Mode | 1 stream (ms) | 8 streams (ms) | Speedup | World steps/s | MiB/world |")
    print("|---:|:---|---:|---:|---:|---:|---:|")
    for n in SIZES:
        for mode in MODES:
            one = data[mode, n, 256, 1]["batch_ms"]
            row = data[mode, n, 256, 8]
            ms = row["batch_ms"]
            print(f"| {n:,} | {mode} | {one:.3f} | {ms:.3f} | {one/ms:.2f}× | "
                  f"{row['world_steps_per_s']:,.0f} | {row['mib_per_world']:.2f} |")
