"""Render the CUDA sleeve comparison from bench/ring_split (no GPU required)."""

import sys
from pathlib import Path

import figstyle

OUT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OUT.parents[1] / "bench/ring_split"))
import summarize as sweep

ROWS = [
    (4, "stock", "Standard, K = 4"),
    (8, "stock", "Standard, K = 8"),
    (4, "guard2", "Two-ring filter"),
    (4, "split1", "One-ring split"),
    (4, "tight2", "Tight two-ring split"),
    (4, "split2", "Full two-ring split"),
]
METHODS = [
    ("hash", "Hash", "o", figstyle.BLUE),
    ("meshlet", "Meshlet", "s", "#c35a11"),
    ("meshlet-high", "Meshlet, high recall", "^", "#007d64"),
]


def main():
    path = sweep.HERE / "results"
    cap, _ = sweep.reference(path)
    results = sweep.replay(path, cap)
    figstyle.apply()
    fig, axes = figstyle.plt.subplots(1, 3, figsize=(figstyle.TEXT_IN, 2.36))
    fig.subplots_adjust(left=0.192, right=0.99, top=0.774, bottom=0.12, wspace=0.14)
    for j, (axis, (metric, label)) in enumerate(
        zip(
            axes,
            [
                ("far", "(a)  Distant Top-4 (%)"),
                ("original", "(b)  Original Top-4 (%)"),
                ("ms", "(c)  GPU time (µs/step)"),
            ],
        )
    ):
        axis.set_title(label, pad=6, weight="bold")
        axis.set_ylim(5.54, -0.54)
        axis.set_yticks(range(len(ROWS)), [r[-1] for r in ROWS] if j == 0 else [])
        axis.tick_params(axis="y", length=0, pad=6, labelsize=7.3)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color=figstyle.GRID, linewidth=0.5)
        axis.spines[["left", "top", "right"]].set_visible(False)
        for i in range(1, len(ROWS), 2):
            axis.axhspan(i - 0.49, i + 0.49, color="#f3f5f7", lw=0, zorder=-1)
        axis.axhline(1.5, color="#bbb", lw=0.55)
        if j == 2:
            axis.set_xlim(0, 225)
            axis.set_xticks([0, 50, 100, 150, 200])
        else:
            axis.set_xlim(-3, 103)
            axis.set_xticks([0, 25, 50, 75, 100])
        for idx, (arm, name, symbol, color) in enumerate(METHODS):
            data = [results[sweep.SLEEVE, k, arm, p][metric] for k, p, _ in ROWS]
            scale = 1000 if metric == "ms" else 1
            axis.scatter(
                [x * scale for x in data],
                [y + (idx - 1) * 0.225 for y in range(len(ROWS))],
                marker=symbol,
                label=name,
                s=13,
                color=color,
                lw=0,
                zorder=3,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=8,
        handletextpad=0.2,
        borderaxespad=0.05,
    )
    fig.savefig(OUT / "ring_split.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / "ring_split.png", dpi=225)


if __name__ == "__main__":
    main()
