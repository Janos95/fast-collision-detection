"""Build Fig. 1 from the repository root with python3 paper/figures/src/plot_pipeline.py.

The cache values and the two patches of cloth are illustrative.
"""
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon, Rectangle, PathPatch
from matplotlib.path import Path as Curve
import figstyle

figstyle.apply()
plt = figstyle.plt
plt.rcParams["savefig.bbox"] = None
ink, gray = '#172739', '#44586b'
blue, teal, orange = '#175fa7', '#007969', '#bd480e'
rule = '#cbd6df'
width, height = 504, 145


def label(x, y, text, color=ink, size=7.5, align='center', bold=False):
    ax.text(x, y, text, ha=align, va='center', color=color, fontsize=size,
            fontfamily='STIXGeneral', fontweight='bold' if bold else 'normal', zorder=6)


def stroke(p, q, color, lw=.6, ls='-', z=3):
    ax.plot(*zip(p, q), color=color, lw=lw, ls=ls, zorder=z, solid_capstyle='round')


def callout(x, y, text, xy, color):
    ax.annotate(text, xy, xytext=(x, y), ha='center', va='center',
                fontsize=7.5, fontfamily='STIXGeneral', color=color, zorder=7,
                arrowprops=dict(arrowstyle='-', color=color, lw=.7, shrinkB=2))


def sheet(upper):
    # Oblique projection of two independently curved patches.
    def point(i, j):
        x = 8 + 17.2 * i + 4.7 * j
        z = (9 * np.cos(.7 * i + .18 * j) if upper
             else -9 * np.cos(.7 * i + .18 * j + .15))
        return np.array([x, (90 if upper else 40) + j * 6.3 + z])

    edges = '#829ab0' if upper else '#779f99'
    base = np.array(to_rgb('#8ab8e1' if upper else '#7bc6b8'))
    for i in range(8):
        for j in range(3):
            a, b, c, d = point(i, j), point(i+1, j), point(i, j+1), point(i+1, j+1)
            for tri in [(a, c, b), (c, b, d)]:
                shade = .20 + .32 * (1 + np.tanh((tri[2][1] - tri[0][1]) / 7))
                ax.add_patch(Polygon(tri, fc=1 - (1 - base) * shade, ec=edges, lw=.38))

    def highlight(p, q, color):
        stroke(p, q, 'white', 3.6)
        stroke(p, q, color, 2.25)
        ax.plot(*zip(p, q), lw=0, marker='o', color=color, ms=3.8, mec='white', mew=.6, zorder=5)
        return (p + q) / 2

    if upper:
        adj = highlight(point(2, 1), point(3, 1), blue)
        query = highlight(point(3, 1), point(4, 1), ink)
        callout(48, 120, 'Neighbor', adj, blue)
        callout(97, 119, 'Query $q$', query, ink)
        return query
    cached = highlight(point(3, 1), point(4, 1), teal)
    new = highlight(point(4, 1), point(3, 2), orange)
    callout(49, 17, 'Cached $A$', cached, teal)
    callout(112, 21, 'Wing $E$', new, orange)
    return cached


def discovery():
    # Two ways to find new candidates. The grid and the bounds enclose the
    # same stylized points, drawn twice for the two representations.
    for x, name in [(187, 'Face hash'), (268, 'Meshlets')]:
        label(x + 28, 116, name, size=8)
        pts = np.array([(3, 22), (10, 32), (16, 11), (25, 28),
                        (31, 11), (38, 25), (45, 4), (53, 19)]) + [x, 71]
        if name == 'Face hash':
            for i in range(5):
                stroke((x + 14*i, 70), (x + 14*i, 109), rule, z=1)
            for j in range(4):
                stroke((x, 70 + 13*j), (x + 56, 70 + 13*j), rule, z=1)
            ax.add_patch(Rectangle((x + 14, 83), 14, 13, ec=blue, fc='none', lw=.8, zorder=4))
        else:
            for lo, hi, color in [(0, 8, gray), (0, 5, blue), (3, 8, teal)]:
                pad = 4 if hi-lo == 8 else 1.6
                bounds = pts[lo:hi]
                wh = np.ptp(bounds, axis=0) + 2 * pad
                ax.add_patch(Rectangle(bounds.min(axis=0) - pad, *wh, fc='none', ec=color,
                                       lw=.7, ls='--' if hi-lo == 8 else '-'))
        for i in range(6):
            ax.add_patch(Polygon(pts[i:i+3], fc='#d2e8e2' if i != 1 else '#ffcead',
                                 ec=ink, lw=.5, zorder=3))
    label(255, 57, 'Scheduled refresh or CFL trigger', size=8)
    stroke((190, 37), (321, 37), gray)
    for t in range(9):
        x = 193 + 15.5 * t
        trigger = t == 4
        refresh = t in (0, 6)
        ax.plot(x, 37, marker='D' if trigger else 'o', ms=5.5 if trigger or refresh else 4,
                mfc=orange if trigger else blue if refresh else 'white',
                mec=orange if trigger else blue if refresh else gray, mew=.8, zorder=4)
    for i, word, color in [(0, '$t$', blue), (4, 'CFL', orange), (6, '$t+6$', blue)]:
        label(193 + i * 15.5, 23, word, color)


def cache():
    # Left column is previous membership. Right column ranks the same IDs
    # plus E by current distance. D remains in range but is displaced.
    old = 'ABCD'
    distances = {'A': .31, 'B': .68, 'C': .91, 'D': .95, 'E': .42}
    ranked = sorted(distances, key=distances.get)
    assert ranked[:4] == list('AEBC') and max(distances.values()) < 1
    label(367, 116, '$C_{t-1}$', size=8.5)
    label(436, 116, '$C_t$', size=8.5)
    label(477, 116, '$d_t/r$', size=8.5)
    for i, target in enumerate(old + 'E'):
        y1 = 100 - i * 19
        y2 = 100 - ranked.index(target) * 19
        color = orange if target == 'E' else gray if target == 'D' else teal
        path = Curve([(375, y1), (398, y1), (405, y2), (428, y2)],
                     [Curve.MOVETO, Curve.CURVE4, Curve.CURVE4, Curve.CURVE4])
        for c, w in [('white', 4.3), (color, 1.3 if target != 'E' else 2.1)]:
            ax.add_patch(PathPatch(path, lw=w, ec=c, fc='none', ls='--' if target == 'D' else '-'))
        for x, y in [(367, y1), (436, y2)]:
            ax.plot(x, y, 'o', ms=13, mfc='white', mec=color, mew=1)
            label(x, y, f'${target}$', color, 8.5)
        label(477, y2, f'{distances[target]:.2f}', color, 8.5)
    stroke((350, 33.5), (493, 33.5), rule, ls='--')
    label(367, 9, 'Proposed', orange)
    label(436, 9, 'Displaced', gray)


if __name__ == '__main__':
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
    ax.axis('off')
    for x in (172, 339):
        stroke((x, 5), (x, 142), rule, lw=.5)
    for x, title in [(85, '(a)  Reuse and local search'), (255, '(b)  Spatial discovery'),
                     (421, '(c)  Update the nearest four')]:
        label(x, 136, title, size=9, bold=True)
    query, cached = sheet(True), sheet(False)
    stroke(query, cached, teal, 1, '--', z=2)
    discovery()
    cache()
    out = Path(__file__).resolve().parents[1]
    fig.savefig(out / 'st_knn_fig1.pdf', metadata={'CreationDate': None})
    fig.savefig(out / 'st_knn_fig1.png', dpi=240)
