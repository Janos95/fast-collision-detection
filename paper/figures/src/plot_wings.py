"""Vector diagram of temporal slack and the seeded wing frontier (paper §4).

Run python paper/figures/src/plot_wings.py [--png preview.png]. The sheet and the
adjacency trace below are the same example, with a vertical query above the sheet.
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, Polygon
import figstyle

figstyle.apply()
plt = figstyle.plt
ink, grey = figstyle.INK, figstyle.INK2
blue, orange, teal = '#165aab', '#be4e13', '#007660'
light, muted = '#c3cdd7', '#f1f5f9'


def slack(ax):
    # Upper bound on past separation, in units of r.
    j = np.arange(5)
    d = .44 + 2 * .075 * j
    ax.set(xlim=(-4.3, .3), ylim=(0, 1.25), xticks=-j,
           xticklabels=['$t$'] + [f'$t-{i}$' for i in j[1:]],
           yticks=[0, .5, 1], yticklabels=['0', '$r/2$', '$r$'])
    ax.grid(False)
    ax.axhspan(0, .5, color='#fcece4')
    ax.axhspan(.5, 1, color='#e9f2fc')
    ax.axhline(.5, color=orange, ls=':', lw=.8)
    ax.axhline(1, color=blue, ls='--', lw=.8)
    ax.plot(-j, d, color=ink, lw=1)
    ax.plot(-j[1:4], d[1:4], 'o', color=blue, ms=4)
    ax.plot(-4, d[-1], 'o', mfc='white', mec=ink, ms=4)
    ax.plot(0, d[0], 'D', color=orange, ms=4)
    ax.text(-4.1, .17, 'Critical', color=orange)
    ax.text(-.04, .83, 'In range', ha='right', color=blue)
    ax.text(.04, 1.09, r'$d_t+2j\mu$', ha='right', color=ink, fontsize=8)
    ax.tick_params(pad=2, length=2, labelsize=7)


def sheet(ax):
    # Increasing x alternates bottom and top vertices of a triangulated strip.
    v = np.array([(i / 2, 3 * (i % 2)) for i in range(8)])
    edges = [(i, i + 1) for i in range(7)] + [(i, i + 2) for i in range(6)]
    center, radius = np.array([.37, 1.5]), 1.42

    def distance(edge):
        a, b = v[list(edge)]
        u = b - a
        t = np.clip((center - a) @ u / (u @ u), 0, 1)
        return np.linalg.norm(a + t * u - center)

    # Verify the plotted sublevel set and the three successive wing links.
    hits = sorted((e for e in edges if distance(e) <= radius), key=distance)
    assert hits == edges[:4]
    assert all(any(set(a + b) == {i, i + 1, i + 2} for i in range(6))
               for a, b in zip(hits, hits[1:]))
    ax.set_aspect('equal')
    ax.set(xlim=(-.1, 3.6), ylim=(-.12, 3.12))
    ax.axis('off')
    patch = Polygon(v[[0, 6, 7, 1]], closed=True, color=muted, lw=0)
    ax.add_patch(patch)
    disk = Circle(center, radius, fc='#d5e9fc', ec=blue, lw=.8, ls='--')
    ax.add_patch(disk)
    disk.set_clip_path(patch)
    for a, b in edges:
        ax.plot(*v[[a, b]].T, lw=.8, color='#94a2af')
    for i, (a, b) in enumerate(hits):
        color = orange if i == 0 else teal
        ax.plot(*v[[a, b]].T, color=color, lw=1.8, solid_capstyle='round')
        p = .68 * v[a] + .32 * v[b]
        ax.text(*p, f'$g_{i+1}$', ha='center', va='center', color='white', fontsize=8,
                bbox=dict(boxstyle='circle,pad=.16', lw=0, fc=color))
    ax.plot(*center, 'D', ms=4, mec='white', mew=.55, color=ink)
    ax.annotate('$e$', center, (.56, 1.56), fontsize=9,
                arrowprops=dict(arrowstyle='-', lw=.55), va='center')
    ax.annotate(r'$D_\lambda$', (1.77, 1.36), (2.44, 1.21), color=blue, fontsize=9,
                arrowprops=dict(arrowstyle='-', color=blue, lw=.65))
    ax.text(2.76, 2.51, '$S$', fontsize=9, color=grey)


def frontier(ax):
    ax.set(xlim=(-.55, 3.55), ylim=(0, 2.6))
    ax.axis('off')
    for y, cut in [(1.8, False), (.37, True)]:
        ax.text(-.45, y + .46, 'Filtered bridge' if cut else 'All wings admissible',
                fontsize=7.5, color=ink)
        for i in range(3):
            ax.annotate('', (i + .74, y), (i + .26, y),
                        arrowprops=dict(arrowstyle='->', color=light if cut else ink,
                                        lw=.85, shrinkA=0, shrinkB=0))
        for i in range(4):
            color = orange if i == 0 else teal
            hollow = cut and i > 0
            ax.plot(i, y, 'o', ms=14, mfc='white' if hollow else color,
                    mec=light if cut and i == 1 else color, mew=.95)
            ax.text(i, y, f'$g_{i+1}$', fontsize=8.5, ha='center', va='center',
                    color=(grey if i == 1 else teal) if hollow else 'white')
        if cut:
            ax.plot([.83, 1.17], [y - .18, y + .18], lw=1.1, color=ink)
        else:
            for i, word in enumerate(['Seed', '1', '2', '3']):
                ax.text(i, y - .36, word, color=grey, ha='center', va='top', fontsize=7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--png', type=Path)
    args = parser.parse_args()
    fig = plt.figure(figsize=(figstyle.TEXT_IN, 1.85))
    slack(fig.add_axes([.047, .17, .25, .66]))
    sheet(fig.add_axes([.34, .06, .315, .825]))
    frontier(fig.add_axes([.705, .08, .29, .8]))
    for x, title in zip([.015, .34, .705], ['(a)  Temporal slack', '(b)  Distance sublevel set',
                                            '(c)  Best-first expansion']):
        fig.text(x, .925, title, fontsize=8.5, fontfamily='STIXGeneral', fontweight='bold')
    fig.savefig(Path(__file__).resolve().parents[1] / 'wing_frontier.pdf', metadata={'CreationDate': None})
    if args.png:
        fig.savefig(args.png, dpi=240)
