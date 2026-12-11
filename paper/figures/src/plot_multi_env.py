"""Multi-environment CUDA scaling plot (paper §6, bench/multi_env, #151 / #152).

Run from anywhere:
    python3 paper/figures/src/plot_multi_env.py

Reads bench/multi_env/results.csv and writes paper/figures/multi_env.pdf (and .png preview).
Top row:    Linear Batch GPU time (ms) vs. Independent worlds (linear x, 1..256).
Bottom row: Linear Throughput (k world-steps / s) vs. Independent worlds (log2 x, 1..256).
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import figstyle  # noqa: E402

figstyle.apply()
plt = figstyle.plt

CSV_PATH = ROOT / "bench/multi_env/results.csv"
OUT_PDF = ROOT / "paper/figures/multi_env.pdf"
OUT_PNG = ROOT / "paper/figures/multi_env.png"

SERIES = [
    ("meshlet", "STNC-Meshlet (s=6)",    "#007660", "-",  "o"),
    ("fast",    "STNC-Hash (fast, s=6)", "#be4e13", "-",  "s"),
    ("hash",    "STNC-Hash (hash s=2)",  "#be4e13", "--", "^"),
    ("amort",   "BVH8 (amort, s=2)",     "#165aab", "--", "D"),
    ("bvh",     "BVH8 (exact, s=1)",     "#165aab", "-",  "v"),
    ("grid",    "Grid hash (exact)",     "#777777", ":",  "x"),
]

WORLDS = [1, 4, 16, 64, 256]


def load_data():
    rows = {}
    with CSV_PATH.open() as f:
        for r in csv.DictReader(f):
            mode = r["mode"]
            verts = int(r["vertices"])
            worlds = int(r["worlds"])
            streams = int(r["streams"])
            if streams != min(worlds, 8):
                continue
            rows[(mode, verts, worlds)] = (
                float(r["batch_ms"]),
                float(r["world_steps_per_s"]) / 1000.0,  # k world-steps / s
            )
    return rows


def main():
    data = load_data()
    fig, axes = plt.subplots(
        2, 2,
        figsize=(figstyle.TEXT_IN, 4.05),
        gridspec_kw={"hspace": 0.48, "wspace": 0.18},
    )

    verts_list = [(2048, "2,048 vertices / world"), (8192, "8,192 vertices / world")]
    panel_labels = [["(a)", "(b)"], ["(c)", "(d)"]]

    handles = []
    labels = []

    for col, (verts, vtitle) in enumerate(verts_list):
        ax_batch = axes[0, col]
        ax_tput = axes[1, col]

        for mode, label, color, ls, marker in SERIES:
            ys_batch = [data[(mode, verts, w)][0] for w in WORLDS]
            ys_tput = [data[(mode, verts, w)][1] for w in WORLDS]

            h, = ax_batch.plot(
                WORLDS, ys_batch,
                color=color, linestyle=ls, marker=marker,
                markersize=3.6, linewidth=1.2, label=label,
                markerfacecolor="white" if ls != "-" else color,
                markeredgewidth=0.9,
            )
            ax_tput.plot(
                WORLDS, ys_tput,
                color=color, linestyle=ls, marker=marker,
                markersize=3.6, linewidth=1.2,
                markerfacecolor="white" if ls != "-" else color,
                markeredgewidth=0.9,
            )
            if col == 0:
                handles.append(h)
                labels.append(label)

        # Top row: linear x & linear y (batch ms)
        ax_batch.set_title(f"{panel_labels[0][col]}  {vtitle} — Batch time (lower is better)", fontweight="bold", pad=5)
        ax_batch.set_xlim(-6, 310)
        ax_batch.set_xticks([0, 64, 128, 192, 256])
        ax_batch.set_ylim(0, 7.8 if verts == 2048 else 15.2)
        ax_batch.set_xlabel("Independent worlds ($E$, linear)")
        ax_batch.grid(True, which="major", color=figstyle.GRID, linewidth=0.45)

        best_mode = "hash" if verts == 2048 else "meshlet"
        best_col = "#be4e13" if best_mode == "hash" else "#007660"

        batch_offsets = {
            2048: [("grid", 0.0, "#666666", "normal"), ("bvh", 0.15, "#165aab", "normal"), ("hash", -0.22, best_col, "bold")],
            8192: [("grid", 0.0, "#666666", "normal"), ("bvh", 0.25, "#165aab", "normal"), ("meshlet", -0.35, best_col, "bold")],
        }
        for mode, dy, color, fw in batch_offsets[verts]:
            val = data[(mode, verts, 256)][0]
            ax_batch.annotate(
                f"{val:.2f} ms",
                xy=(256, val), xytext=(264, val + dy),
                ha="left", va="center", fontsize=6.3, color=color, fontweight=fw,
            )

        # Bottom row: log2 x & linear y (throughput k world-steps/s)
        ax_tput.set_title(f"{panel_labels[1][col]}  {vtitle} — Throughput (higher is better)", fontweight="bold", pad=5)
        ax_tput.set_xscale("log", base=2)
        ax_tput.set_xlim(0.8, 520)
        ax_tput.set_xticks(WORLDS)
        ax_tput.set_xticklabels([str(w) for w in WORLDS])
        ax_tput.minorticks_off()
        ax_tput.set_ylim(0, 140 if verts == 2048 else 112)
        ax_tput.set_xlabel("Independent worlds ($E$, log$_2$ scale, up to 8 streams)")
        ax_tput.grid(True, which="major", color=figstyle.GRID, linewidth=0.45)

        tput_offsets = {
            2048: [("hash", 3.0, best_col, "bold"), ("bvh", 0.0, "#165aab", "normal"), ("grid", 0.0, "#666666", "normal")],
            8192: [("meshlet", 3.5, best_col, "bold"), ("bvh", 0.0, "#165aab", "normal"), ("grid", 0.0, "#666666", "normal")],
        }
        for mode, dy, color, fw in tput_offsets[verts]:
            val = data[(mode, verts, 256)][1]
            ax_tput.annotate(
                f"{val:.1f}k",
                xy=(256, val), xytext=(285, val + dy),
                ha="left", va="center", fontsize=6.3, color=color, fontweight=fw,
            )

    axes[0, 0].set_ylabel("Batch GPU time (ms)")
    axes[1, 0].set_ylabel("Throughput (k world-steps / s)")

    fig.legend(
        handles, labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        columnspacing=1.4,
        handlelength=2.2,
    )

    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PNG, dpi=240)
    print(f"Wrote {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
