"""Render the fine-crumple comparison and verify Table 8 against the A10 log."""
import json
from pathlib import Path
import statistics

import figstyle

FIGURES = Path(__file__).resolve().parents[1]
LOG = FIGURES.parents[1] / 'bench/closed_loop/results/a10.jsonl'
TEX = FIGURES.parent / 'sections/06_evaluation.tex'
NAMES = {'bvh8': 'Exact BVH8', 'st-knn': 'STNC-Hash', 'meshlet': 'STNC-Meshlet',
         'meshlet-high': 'STNC-Meshlet, high'}
PROFILES = [
    (4, False, '4 slots, 2 searches', 'o', '#b54711'),
    (8, False, '8 slots, 2 searches', 's', '#21569b'),
    (4, True, '4 slots, 5 searches', 'D', '#007965'),
]
# Scene, resolution, size, gap, frames per penetration trial.
SCENES = [('crumple', 180, 1., .0015, 300), ('stack', 80, 1., .0015, 300),
          ('crumple', 180, .6, .0055, 60), ('twist', 180, 1., .0015, 1000)]


def values(records, arm, slots, every):
    # Use the same build for outcomes and timing per row. K=4 control
    # timings from the later builds are deliberately excluded. Meshlet K=8
    # was rerun after the fix for duplicate vertex-triangle pairs.
    rev = None if slots != 8 or arm == 'bvh8' else 'c842bc3' if arm == 'st-knn' else '5d8340f'
    selected = [r for r in records if r['arm'] == arm and r['top_k'] == slots
                and r['per_iteration'] == every and r['rounds'] == 1 and r.get('detectors') == rev]
    cells = []
    for idx, (scene, n, size, gap, frames) in enumerate(SCENES):
        rows = [r for r in selected if (r['scene'], r['n'], r['size'], r['gap']) == (scene, n, size, gap)]
        trials = [r for r in rows if r.get('frames') == frames]
        if any(r['dropped_contacts'] or (r['penetrating_frames'] > 0) != (r['worst'] > 0) for r in trials):
            raise ValueError(f'Overflow or inconsistent result for {arm}, K={slots}, {scene}')
        if trials:
            failures = sum(r['worst'] > 0 for r in trials)
            worst = max(r['worst'] for r in trials)
            cells.append(f'{failures} / {len(trials)}' + (f' ({worst})' if worst and arm != 'none' else ''))
        else:
            cells.append('---')
        if idx == 2:
            if len(trials) != {'newton': 2, 'none': 1}.get(arm, 12):
                raise ValueError(f'Missing trials for {arm}, K={slots}')
            hits = failures
            times = [r for r in rows if 'frame_ms' in r]
            if len(times) != (0 if arm == 'newton' else 2 if rev else 1):
                raise ValueError('Timing provenance changed')
            if any(r['gpu'] != 'NVIDIA A10' or r['start_frame'] != 100 or
                   r['detections_per_frame'] != (0 if arm == 'none' else 50 if every else 20) for r in times):
                raise ValueError('Unexpected timing protocol')
            ms = statistics.median(r['frame_ms'] for r in times) if times else None
    return cells + [f'{ms:.0f}' if ms is not None else '---'], (ms, hits)


def check_table():
    records = [json.loads(line) for line in LOG.read_text().splitlines()]
    table = TEX.read_text().split(r'\label{tab:vbd-closedloop}', 1)[1].split(r'\end{tabular}', 1)[0]
    cells = {}
    for line in table.splitlines():
        if ' & ' not in line or ' / ' not in line or 'textbf' in line:
            continue
        name, *row = (s.strip() for s in line.strip().rstrip('\\').split('&'))
        if name in cells:
            raise ValueError(f'Duplicate row {name}')
        cells[name] = row
    tex_names = {'bvh8': 'BVH8 exact', 'st-knn': r'\STNCHash{}', 'meshlet': r'\STNCMeshlet{}',
                 'meshlet-high': r'\STNCMeshlet{}, high recall'}
    points = {}
    configs = [(a, k, every) for a in NAMES for k, every, *_ in PROFILES]
    for arm, k, every in configs + [('none', None, False), ('newton', None, False), ('bvh8', 12, False), ('bvh8', 16, False)]:
        if arm in ('none', 'newton'):
            name = 'Newton (all pairs)' if arm == 'newton' else 'No self-contact (control)'
        else:
            name = f'{tex_names[arm]} ({k})'
        if every:
            name = r'\emph{Every iteration:} ' + name
        expected, point = values(records, arm, k, every)
        if cells.pop(name, None) != expected:
            raise ValueError(f'Table differs from the log for {name}. Expected {expected}')
        points[arm, k, every] = point
    if cells:
        raise ValueError(f'Unchecked rows {list(cells)}')
    return points


def plot(points):
    figstyle.apply()
    plt = figstyle.plt
    plt.rcParams["font.family"] = "STIXGeneral"
    fig, axes = plt.subplots(1, 4, figsize=(figstyle.TEXT_IN, 1.72), sharey=True)
    fig.subplots_adjust(left=.077, bottom=.25, top=.70, right=.992, wspace=.14)
    ink = '#1b2f44'
    for ax, (arm, name) in zip(axes, NAMES.items()):
        ax.set(xlim=(58, 107), ylim=(-1.4, 13.6), xticks=[60, 70, 80, 90, 100], yticks=[0, 3, 6, 9, 12])
        ax.set_title(name, fontsize=8.3, fontweight='bold', color=ink, pad=4)
        ax.grid(False, axis='x')
        ax.grid(axis='y', color='#ccd6dd', lw=.45)
        ax.set_axisbelow(True)
        for k, every, label, marker, color in PROFILES:
            ms, failures = points[arm, k, every]
            ax.plot(ms, failures, marker=marker, ms=5, mec='white', mew=.6, color=color, ls='none', label=label)
            dx = -5 if k == 8 else 5
            ax.annotate(str(failures), (ms, failures), xytext=(dx, 0), textcoords='offset points',
                        va='center', ha='right' if dx < 0 else 'left', color=color, weight='bold', fontsize=7.5,
                        bbox=dict(facecolor='white', edgecolor='none', pad=.15))
    axes[0].set_ylabel('Runs with penetration\n(out of 12)', fontsize=7.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False,
               borderaxespad=0, handletextpad=.3, fontsize=8)
    fig.text(.535, .005, 'End-to-end frame time (ms)', ha='center', fontsize=8)
    for ext in ('pdf', 'png'):
        fig.savefig(FIGURES / f'vbd_tradeoff.{ext}', dpi=270,
                    metadata={'CreationDate': None} if ext == 'pdf' else {})
    plt.close(fig)


if __name__ == '__main__':
    plot(check_table())
