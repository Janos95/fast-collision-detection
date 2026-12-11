"""Rebuild the sleeve figure from the uninstrumented CUDA run."""
import csv
from pathlib import Path

import figstyle

FIGURES = Path(__file__).resolve().parents[1]
RESULTS = FIGURES.parents[1] / 'bench/contact_audit/results/cuda.csv'
MODES = [('bvh8', 'Exact BVH8'), ('hash', 'Hash, s = 2'),
         ('fast', 'Hash, fast'), ('meshlet', 'Meshlet, s = 6')]


def load():
    with RESULTS.open() as f:
        records = [r for r in csv.DictReader(f)
                   if r['scene'] == '12K Irregular Sleeve' and r['metric'] == 'ee_top4']
    expected = {(str(t), c) for t in (15, 20, 25, 29) for c in ('structural', 'nonstructural', 'mixed')}
    for mode, label in MODES:
        rows = [r for r in records if r['mode'] == mode]
        if len(rows) != len(expected) or {(r['step'], r['class']) for r in rows} != expected:
            raise ValueError(f'Incomplete or duplicate sleeve results for {mode}')
        rates = []
        for subset, n in [(rows, 543216), ([r for r in rows if r['class']=='nonstructural'], 24905)]:
            if sum(int(r['slots']) for r in subset) != n:
                raise ValueError('Slot counts changed. Update the manuscript and verify the input.')
            rates.append(100 * sum(int(r['window']) for r in subset) / n)
        yield label, *rates


def plot():
    figstyle.apply()
    plt = figstyle.plt
    ink, orange, navy = '#182d42', '#ad4314', '#185587'
    fig = plt.figure(figsize=(figstyle.COLUMN_IN, 1.40))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 240), ylim=(0, 101))
    ax.axis('off')

    def x(value):
        return 61 + (value - 50)*2.13

    def text(xp, yp, s, color=ink, align='center', bold=False):
        ax.text(xp, yp, s, ha=align, va='center', color=color, fontsize=7.4,
                fontweight='bold' if bold else 'normal', fontfamily='STIXGeneral')

    text(1, 94, '12K sleeve', align='left', bold=True)
    text(114, 94, 'EE Top-4 recall (%)', bold=True)
    text(191, 94, 'All', navy, bold=True)
    text(224, 94, 'Subset', orange, bold=True)
    ax.hlines(86, 1, 239, color=ink, lw=.5)
    for tick in range(50, 101, 10):
        ax.vlines(x(tick), 13, 86, color='#d8dfe4', lw=.45)
        text(x(tick), 6, str(tick))
    for i, (label, full, subset) in enumerate(load()):
        y = 76 - i*18
        text(1, y, label, align='left')
        ax.plot([x(subset), x(full)], [y, y], lw=1.2, color='#94a7b3')
        ax.plot(x(full), y, marker='o', ms=5, mfc='white', mec=navy, mew=1.1)
        ax.plot(x(subset), y, marker='D', ms=2.9, color=orange, mew=0)
        text(200, y, f'{full:.1f}', navy, 'right')
        text(233, y, f'{subset:.1f}', orange, 'right')
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURES / f'contact_audit.{ext}', dpi=300,
                    metadata={'CreationDate': None} if ext == 'pdf' else {})
    plt.close(fig)


if __name__ == '__main__':
    plot()
