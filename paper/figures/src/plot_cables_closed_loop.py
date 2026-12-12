#!/usr/bin/env python3
"""Closed-loop multi-cable validation figure (paper §6, bench/cables).

Run from anywhere:
    python3 paper/figures/src/plot_cables_closed_loop.py

Reads bench/cables/results/m4_pro/{closed_loop.csv, scaling.csv} and writes:
    paper/figures/cables_closed_loop.pdf
    paper/figures/cables_closed_loop.png
"""

import csv
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True  # keep paper/figures/src free of __pycache__
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import figstyle  # noqa: E402

CLOSED_CSV = ROOT / "bench/cables/results/m4_pro/closed_loop.csv"
SCALING_CSV = ROOT / "bench/cables/results/m4_pro/scaling.csv"
OUT_PDF = ROOT / "paper/figures/cables_closed_loop.pdf"
OUT_PNG = ROOT / "paper/figures/cables_closed_loop.png"


def load_closed():
    out = {}
    with CLOSED_CSV.open() as f:
        for r in csv.DictReader(f):
            out[(r["scenario"], r["backend_id"])] = r
    return out


def load_scaling():
    out = {}
    with SCALING_CSV.open() as f:
        for r in csv.DictReader(f):
            out[(r["scenario"], r["backend_id"])] = r
    return out


def main():
    figstyle.apply()
    plt = figstyle.plt
    import numpy as np

    cl = load_closed()
    sc = load_scaling()

    fig, axes = plt.subplots(
        1, 3,
        figsize=(figstyle.TEXT_IN, 2.32),
        gridspec_kw={"width_ratios": [1.18, 1.00, 1.14], "wspace": 0.34},
    )

    # -------------------------------------------------------------------------
    # Panel (a): 1,000-frame detection GPU time (ms/step) on 16K TB3 & Twist
    # -------------------------------------------------------------------------
    ax = axes[0]
    order_a = [
        ("bvh8_exact",   "BVH8\nexact",  figstyle.BLUE),
        ("bvh8_amort",   "BVH8\namort*", "#7eb0e8"),
        ("st_knn_hash",  "Hash\ns=2",    figstyle.ORANGE),
        ("st_knn_fast",  "Hash\nfast",   "#be4e13"),
        ("meshlet_high", "Mesh.\nhigh",  figstyle.AQUA),
        ("meshlet_fast", "Mesh.\ns=6",   "#007660"),
    ]
    x = np.arange(len(order_a))
    w = 0.36

    tb3_det = [float(cl[("nist_tb3_16k", bid)]["step_det_ms"]) for bid, _, _ in order_a]
    tw_det = [float(cl[("cable_twist_bundle_16k", bid)]["step_det_ms"]) for bid, _, _ in order_a]
    cols = [c for _, _, c in order_a]

    ax.bar(
        x - w / 2, tb3_det, width=w, color=cols, edgecolor=figstyle.INK, linewidth=0.4,
        label="NIST TB3 16K (solid)", zorder=3,
    )
    ax.bar(
        x + w / 2, tw_det, width=w, color=cols, alpha=0.45, edgecolor=figstyle.INK,
        linewidth=0.4, hatch="///", label="Twist Bundle 16K (hatched)", zorder=3,
    )

    bvh_tb3 = tb3_det[0]
    bvh_tw = tw_det[0]
    ax.annotate(
        "3 pen",
        xy=(1 - w / 2, tb3_det[1]), xytext=(1.0, max(tb3_det[1], tw_det[1]) + 0.025),
        ha="center", va="bottom", fontsize=5.6, color="#b91c1c",
        arrowprops=dict(arrowstyle="-", color="#b91c1c", lw=0.45),
    )
    for idx in (3, 5):  # st_knn_fast, meshlet_fast
        bid = order_a[idx][0]
        sp_tb3 = float(cl[("nist_tb3_16k", bid)]["speedup_vs_bvh8_det"])
        sp_tw = float(cl[("cable_twist_bundle_16k", bid)]["speedup_vs_bvh8_det"])
        ax.annotate(
            f"{sp_tb3:.2f}×",
            xy=(idx - w / 2, tb3_det[idx]), xytext=(idx - 0.25, tb3_det[idx] + 0.008),
            ha="center", va="bottom", fontsize=4.9, color=figstyle.INK,
        )
        ax.annotate(
            f"{sp_tw:.2f}×",
            xy=(idx + w / 2, tw_det[idx]), xytext=(idx + w * 0.55, tw_det[idx] + 0.008),
            ha="center", va="bottom", fontsize=4.9, color=figstyle.INK2,
        )

    grid_tb3 = float(cl[("nist_tb3_16k", "grid_hash")]["step_det_ms"])
    grid_tw = float(cl[("cable_twist_bundle_16k", "grid_hash")]["step_det_ms"])
    ax.text(
        0.98, 0.77,
        f"grid-hash (exact): {grid_tb3:.2f} / {grid_tw:.2f} ms",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.4, color=figstyle.INK2,
        bbox=dict(facecolor="white", edgecolor=figstyle.GRID, linewidth=0.4, pad=1.5),
    )

    ax.set_title("(a) 1,000-Frame Detection Time (16K)", pad=5)
    ax.set_ylabel("Detection GPU time (ms / step)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in order_a], fontsize=5.8)
    ax.set_ylim(0.0, 0.45)
    ax.grid(False, axis="x")
    ax.legend(loc="upper right", fontsize=5.4, handlelength=1.1, borderaxespad=0.25)

    # -------------------------------------------------------------------------
    # Panel (b): Closed-loop RMS vertex drift vs exact bvh8 (log scale)
    # -------------------------------------------------------------------------
    ax = axes[1]
    order_b = [
        ("grid_hash",    "Grid\nexact",  figstyle.GRAY),
        ("st_knn_hash",  "Hash\ns=2",    figstyle.ORANGE),
        ("st_knn_fast",  "Hash\nfast",   "#be4e13"),
        ("meshlet_high", "Mesh.\nhigh",  figstyle.AQUA),
        ("meshlet_fast", "Mesh.\ns=6",   "#007660"),
        ("bvh8_amort",   "BVH8\namort*", figstyle.BLUE),
    ]
    xb = np.arange(len(order_b))
    rms_tb3 = [float(cl[("nist_tb3_16k", bid)]["mean_rms_drift_mm"]) for bid, _, _ in order_b]
    rms_tw = [float(cl[("cable_twist_bundle_16k", bid)]["mean_rms_drift_mm"]) for bid, _, _ in order_b]

    ax.axhspan(0.0005, 0.0042, color="#eef6f2", zorder=0)
    ax.text(
        0.03, 0.0038, "atomic-order parity floor (0 pen)",
        fontsize=5.3, color="#006652", va="top", ha="left",
    )

    for i, (bid, _, col) in enumerate(order_b):
        ax.plot([i - 0.12, i - 0.12], [0.0005, rms_tb3[i]], color=col, lw=0.8, alpha=0.5, zorder=2)
        ax.plot([i + 0.12, i + 0.12], [0.0005, rms_tw[i]], color=col, lw=0.8, alpha=0.5, zorder=2)

    ax.scatter(
        xb - 0.12, rms_tb3, s=22, marker="o",
        c=[c for _, _, c in order_b], edgecolors=figstyle.INK, linewidths=0.45,
        label="NIST TB3 16K", zorder=4,
    )
    ax.scatter(
        xb + 0.12, rms_tw, s=24, marker="D",
        c="white", edgecolors=[c for _, _, c in order_b], linewidths=0.9,
        label="Twist Bundle 16K", zorder=4,
    )

    ax.annotate(
        f"{rms_tb3[-1]:.3f} mm\n(3 pen)",
        xy=(5 - 0.12, rms_tb3[-1]), xytext=(4.30, 0.132),
        ha="right", va="center", fontsize=5.5, color="#b91c1c",
        arrowprops=dict(arrowstyle="-", color="#b91c1c", lw=0.5),
    )
    ax.annotate(
        f"{rms_tw[-1]:.3f} mm",
        xy=(5 + 0.12, rms_tw[-1]), xytext=(4.30, 0.044),
        ha="right", va="center", fontsize=5.4, color=figstyle.BLUE,
        arrowprops=dict(arrowstyle="-", color=figstyle.BLUE, lw=0.5),
    )

    ax.set_yscale("log")
    ax.set_ylim(0.0006, 0.60)
    ax.set_yticks([0.001, 0.01, 0.1])
    ax.set_yticklabels(["0.001", "0.01", "0.1"])
    ax.minorticks_off()
    ax.set_title("(b) Closed-Loop Parity vs. Exact BVH8", pad=5)
    ax.set_ylabel("Mean RMS vertex drift (mm, log)")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl, _ in order_b], fontsize=5.8)
    ax.grid(False, axis="x")
    ax.legend(loc="upper left", fontsize=5.4, handletextpad=0.3, borderaxespad=0.25)

    # -------------------------------------------------------------------------
    # Panel (c): NIST TB3 mesh-scale sweep (4K -> 16K -> 32K)
    # -------------------------------------------------------------------------
    ax = axes[2]
    tiers = [
        ("nist_tb3_4k",  4.051),
        ("nist_tb3_16k", 16.221),
        ("nist_tb3_32k", 32.225),
    ]
    xs = [v for _, v in tiers]
    series_c = [
        ("grid_hash",    "Grid hash (exact)",  figstyle.GRAY,   ":",  "x"),
        ("bvh8_exact",   "BVH8 (exact, s=1)",  figstyle.BLUE,   "-",  "s"),
        ("st_knn_hash",  "STNC-Hash (s=2)",    figstyle.ORANGE, "--", "^"),
        ("st_knn_fast",  "STNC-Hash (fast)",   "#be4e13",       "-",  "o"),
        ("meshlet_fast", "STNC-Meshlet (s=6)", "#007660",       "-",  "D"),
    ]
    for bid, label, col, ls, mk in series_c:
        ys = [float(sc[(tname, bid)]["det_gpu_ms"]) for tname, _ in tiers]
        ax.plot(
            xs, ys, color=col, linestyle=ls, marker=mk, markersize=3.5, linewidth=1.15,
            markerfacecolor="white" if ls != "-" else col, markeredgewidth=0.85,
            label=label, zorder=4,
        )

    bvh32 = float(sc[("nist_tb3_32k", "bvh8_exact")]["det_gpu_ms"])
    end_ann = [
        ("grid_hash",    0.00, figstyle.GRAY,   lambda v: f"{v:.2f} ms"),
        ("bvh8_exact",   0.04, figstyle.BLUE,   lambda v: f"{v:.2f} ms"),
        ("st_knn_hash",  0.02, figstyle.ORANGE, lambda v: f"{v:.2f} ms"),
        ("meshlet_fast", -0.06, "#007660",      lambda v: f"{v:.2f} ms ({bvh32/v:.1f}×)"),
    ]
    for bid, dy, col, fmt in end_ann:
        val = float(sc[("nist_tb3_32k", bid)]["det_gpu_ms"])
        ax.annotate(
            fmt(val),
            xy=(32.225, val), xytext=(33.6, val + dy),
            ha="left", va="center", fontsize=5.5, color=col,
        )

    ax.set_title("(c) NIST TB3 Scaling (4K $\\rightarrow$ 32K)", pad=5)
    ax.set_xlabel("Mesh vertices (thousands)")
    ax.set_ylabel("Detection GPU time (ms / step)")
    ax.set_xlim(1.5, 52.5)
    ax.set_xticks([4, 16, 32])
    ax.set_xticklabels(["4K", "16K", "32K"])
    ax.set_ylim(0.0, 2.50)
    ax.grid(True, which="major", color=figstyle.GRID, linewidth=0.4)
    ax.legend(loc="upper left", fontsize=5.4, handlelength=1.5, borderaxespad=0.25)

    fig.savefig(OUT_PDF, metadata={"CreationDate": None})
    fig.savefig(OUT_PNG, dpi=300)
    plt.close(fig)

    pdf_kb = os.path.getsize(OUT_PDF) / 1024.0
    png_kb = os.path.getsize(OUT_PNG) / 1024.0
    print(f"Wrote {OUT_PDF} ({pdf_kb:.1f} KB) and {OUT_PNG} ({png_kb:.1f} KB)")


if __name__ == "__main__":
    main()
