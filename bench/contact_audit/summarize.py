"""Check the four complete CSVs and report pooled EE Top-4 counts. Standard library only."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

MODES = ('bvh8', 'hash', 'fast', 'meshlet')
METRICS = ('ee_top4', 'ee_crit', 'vt_top4', 'vt_crit')
CLASSES = ('structural', 'nonstructural', 'mixed')


def read(path, key_len):
    with path.open(newline='') as f:
        rows = csv.reader(f)
        header = next(rows)
        data = {}
        for row in rows:
            key = tuple(row[:key_len])
            if key in data or len(row) != len(header):
                raise ValueError(f'{path} duplicate or incomplete row {key}')
            data[key] = tuple(int(x) if x else None for x in row[key_len:])
    return data


def validate(root):
    bounds = read(root/'capacity.csv', 2)
    if len(bounds) != 49 or len({k[0] for k in bounds}) != 13:
        raise ValueError('expected 49 evaluation steps across 13 scenes')
    for key, (excluded, eligible, over, lo, hi, kept_lo, kept_hi) in bounds.items():
        if not (excluded >= 0 and 0 <= over <= eligible and 0 <= lo <= hi and 0 <= kept_lo <= kept_hi
                and over + lo + kept_hi == over + hi + kept_lo == eligible):
            raise ValueError(f'invalid capacity bounds {key}')

    data = {}
    for build in ('metal','cuda','trace'):
        rows = read(root/f'{build}.csv', 5)
        if len(rows) != len(bounds)*len(MODES)*len(METRICS)*len(CLASSES):
            raise ValueError(f'incomplete results for {build}')
        for key, values in rows.items():
            scene, step, mode, metric, cls = key
            n, now, window, extra, offered = values
            traced = build == 'trace' and mode in ('hash','fast') and metric.startswith('ee')
            if not (0 <= now <= window <= n and (extra is None or 0 <= extra <= n-window)
                    and (now <= offered <= n if traced else offered is None)):
                raise ValueError(f'bad counts for {build} {key}')
        for (scene, step), cap in bounds.items():
            # Each build must either have the next frame for every row or none.
            follow = {rows[scene,step,m,metric,cls][3] is not None
                      for m in MODES for metric in METRICS for cls in CLASSES}
            if len(follow) != 1:
                raise ValueError('inconsistent next-frame availability')
            for metric in METRICS:
                for cls in CLASSES:
                    sizes = {rows[scene, step, m, metric, cls][0] for m in MODES}
                    if len(sizes) != 1:
                        raise ValueError('oracle changed across modes')
            for m in MODES:
                for prim in ('ee','vt'):
                    for cls in CLASSES:
                        if rows[scene,step,m,prim+'_crit',cls][0] > rows[scene,step,m,prim+'_top4',cls][0]:
                            raise ValueError('critical slots exceed Top-4')
            # The CUDA trace must use the same reference as its uninstrumented control.
            # Host math may differ across compilers, especially on radius boundaries.
            if build == 'trace':
                for m in MODES:
                    for metric in METRICS:
                        for cls in CLASSES:
                            k = (scene,step,m,metric,cls)
                            if rows[k][0] != data['cuda'][k][0]:
                                raise ValueError(f'CUDA reference mismatch {k}')
            if build == 'metal':
                n = rows[scene,step,'hash','ee_top4','nonstructural'][0]
                mixed = rows[scene,step,'hash','ee_top4','mixed'][0]
                if not n <= cap[-2] <= cap[-1] <= n+mixed:
                    raise ValueError('inconsistent mixed tie bounds')
        data[build] = rows
    return bounds, data


def report(data):
    sums = defaultdict(lambda: [0]*7)
    for build, rows in data.items():
        for (scene, _, mode, metric, cls), (n, now, window, extra, offered) in rows.items():
            if metric != 'ee_top4' or cls != 'nonstructural':
                continue
            total = sums[scene,mode,build]
            for i, x in enumerate((n,now,window,extra or 0,n-window if extra is not None else 0,
                                   n-offered if offered is not None else 0,
                                   offered-now if offered is not None else 0)):
                total[i] += x
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['scene','mode','build','slots','current','window','additional_next',
                  'misses_with_followup','not_offered','offered_not_emitted'])
    for k, row in sorted(sums.items()):
        if k[2] != 'trace' or k[1] not in ('hash','fast'):
            row[-2:] = ['', '']
        out.writerow([*k,*row])


if __name__ == '__main__':
    _, data = validate(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name('results'))
    report(data)
