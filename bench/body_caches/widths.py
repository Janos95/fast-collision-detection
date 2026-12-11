"""Validate the optional width sweep independently of the original 4+4 report."""

import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import summarize as study

ROOT = study.HERE / "results/widths"
# The global list has one shared cap. Other lists cannot borrow slots.
LIMITS = {
    "global8": (8, 8, 8),
    "parallel44": (4, 4, 8),
    "parallel48": (4, 8, 12),
    "parallel84": (8, 4, 12),
    "parallel88": (8, 8, 16),
    "serial88": (8, 8, 16),
}
KINDS = ("vt", "ee")


def checked(rows, peaks):
    for row in rows:
        key = study.case(row)
        inner, external, total = (
            int(row["max_" + col]) for col in ("self", "cross", "combined")
        )
        a, b, cap = LIMITS[row["mode"]]
        study.require(0 <= inner <= a and 0 <= external <= b, f"Class capacity {key}")
        study.require(
            max(inner, external)
            <= total
            <= min(inner + external, cap, int(row["emitted"])),
            f"Combined capacity {key}",
        )
        study.require(int(row["self_total"]) <= int(row["all_self_total"]), key)
        study.require(
            int(row["all_self_hit"]) + int(row["all_hit"])
            <= int(row["emitted"]) - int(row["outside"]),
            key,
        )
        k = (*key, row["type"])
        peaks[k] = max(peaks[k], total)
        yield row


def load(root=ROOT):
    peaks = defaultdict(int)
    counts, extra = study.coverage(
        checked(study.read(root, "score"), peaks), LIMITS, (*study.TARGETS, "all_self")
    )
    us, memory = study.timings(
        study.read(root, "time"), LIMITS, 24, ("serial88", "parallel88")
    )
    slip, replay = study.pinch(study.read(root, "grasp"), LIMITS)
    return counts, extra, peaks, us, memory, slip, replay


def summary(root):
    counts, extra, peaks, us, memory, slip, replay = load(root)
    print("# Independent cache widths\n")
    print(
        "The first digit gives the self budget and the second the external budget. Global 8 has eight slots shared between both classes.\n"
    )
    print(
        f"The audit found {extra:,} emitted pairs outside the frozen reference. Peak VT and EE give the largest combined output of a **single query**. Recall columns count all critical pairs of each class, including those beyond rank four. Each row pools three 48-frame runs. Times are median µs per step over 24 warmed runs.\n"
    )
    for scene, order in study.CASES:
        print(f"## {scene}, {'reversed' if order else 'original'} order\n")
        print(
            "|Preset|Mode|Peak VT|Peak EE|Self VT %|Ext. VT %|Self EE %|Ext. EE %|µs|MiB|"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for backend, mode in product(study.BACKENDS, LIMITS):
            key = scene, order, backend, mode
            cells = [str(peaks[key + (kind,)]) for kind in KINDS]
            cells.extend(
                study.pct(counts[key + (kind, target)])
                for kind in KINDS
                for target in ("all_self", "all")
            )
            print(
                f"|{backend}|{mode}|{'|'.join(cells)}|{us[key]:.2f}|{memory[key] / 2**20:.2f}|"
            )
        print()
    print("## Guided pinch\n")
    print(
        "Median peak slip over five closed-loop trials in mm. The last two columns count uncovered projections in the 16-subdivision analytic replay, separated by direction.\n"
    )
    print("|Preset|Mode|10|12|14|16|18|Pad misses|Block misses|")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for b, m in [("analytic", "all"), *product(study.BACKENDS, LIMITS)]:
        values = [f"{slip[n, b, m]:.4f}" for n in study.SIZES]
        for side in ("pad", "block"):
            values.append(
                "—"
                if b == "analytic"
                else str(replay[16, b, m, side][1] - replay[16, b, m, side][0])
            )
        print(f"|{b}|{m}|{'|'.join(values)}|")


if __name__ == "__main__":
    summary(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
