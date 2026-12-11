"""Collect CPU predictions, CUDA counts and guided pinch trajectories in a fresh directory."""
import argparse
import csv
from pathlib import Path
import subprocess
import statistics
import json
import math

from time_grasp import ARMS, MODES, check_block, clean

from summarize_budget import check, summarize


def compare(root):
    summaries = []
    for n in (12,24):
        for rev in (0,1):
            with (root/f'sphere-{n}-{rev}.csv').open() as stream:
                cpu = {(r['frame'],r['kind'],r['policy']):r for r in csv.DictReader(stream)
                       if r['owner']=='canonical'}
            with (root/f'gpu-{n}-{rev}.csv').open() as stream:
                gpu = list(csv.DictReader(stream))
            check(len(gpu)==48*6, 'incomplete GPU capture')
            for row in gpu:
                ref = cpu[row['frame'],row['kind'],row['policy']]
                check(row['excluded']=='0', ('oracle exclusion',row))
                for key in row.keys()-{'excluded'}:
                    check(ref[key]==row[key], ('GPU vs oracle',key,ref,row))
            for kind in ('vt','ee'):
                for policy in ('global4','global8','critical4'):
                    selected=[r for r in gpu if r['kind']==kind and r['policy']==policy]
                    check(sorted(int(r['frame']) for r in selected)==list(range(48)), 'missing frame')
                    totals={k:sum(int(r[k]) for r in selected) for k in
                            ('global_hit','global_slots','cross_hit','cross_slots',
                             'all_hit','all_slots','emitted','excluded')}
                    summaries.append(dict(n=n,reversed=rev,kind=kind,policy=policy,**totals))
    with (root/'gpu-summary.csv').open('w',newline='') as dst:
        writer=csv.DictWriter(dst,fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print('All 1,152 per-frame CUDA count comparisons matched')


def check_pinch(root):
    ends = {}
    frames = [0,200,240,*range(300,1200,100),1199]
    names = ['closed-10','closed-12','closed-14','closed-16','closed-18',
             'pad-16','block-16','replay-16']
    for name in names:
        with (root/(name+'.csv')).open() as stream:
            rows = list(csv.reader(stream))
        audit = name in ('closed-16','replay-16')
        check(len(rows)==4+int(audit)*6*len(frames),name)
        end = {r[1]:r for r in rows if r[0]=='summary'}
        ends[name] = end
        check(set(end)=={'all',*ARMS},name)
        for policy, row in end.items():
            check(len(row) in (14,15) and int(row[3])==1200 and
                  all(math.isfinite(float(x)) for x in row[4:]), name)
            for i in (10,12):
                check(0 <= int(row[i]) <= int(row[i+1]), name)
                if policy=='all':
                    check(row[i]==row[i+1], 'reference coverage')
                if name=='replay-16':
                    check(row[i+1]==end['all'][i+1], 'replay contact count')
                if name=='pad-16' and i==12 or name=='block-16' and i==10:
                    check(row[i+1]=='0', 'inactive direction contributed')
            print(name,policy,'peak slip (mm)',row[5],'pad hit/total and block hit/total',*row[10:14])
            if not audit or policy=='all':
                continue
            for kind in ('vt','ee'):
                data=[r for r in rows if r[0]=='score' and r[2:4]==[policy,kind]]
                check([int(r[1]) for r in data]==frames, 'checkpoint mismatch')
                for r in data:
                    check(int(r[5])==0, 'oracle exclusion')
                    check(all(0<=int(r[i])<=int(r[i+1]) for i in (6,8,10)), 'score range')
                print(kind,'global, cross and all critical hits and slots',
                      *[sum(int(r[i]) for r in data) for i in range(6,12)])
                if name=='replay-16':
                    base=[r for r in rows if r[0]=='score' and r[2:4]==['global4',kind]]
                    check([r[7::2] for r in data]==[r[7::2] for r in base],'replay oracle changed')
    check(ends['replay-16']['all'][4:14]==ends['closed-16']['all'][4:14],'reference drift')
    return ends


def check_times(root,ends,blocks=6):
    data = {(mode,arm):[] for mode in set(MODES) for arm in ARMS}
    sensors = []
    for block,mode in enumerate(MODES[:blocks]):
        path = root/'timing'/f'{block}-{mode}'
        samples = json.loads(path.with_suffix('.json').read_text())
        check(len(samples)>=6 and all(clean(x) for x in samples),'contested or incomplete block')
        check(samples[0]['temperature']<=70 and samples[0]['utilization']<=8, 'GPU not idle')
        if 'cpu_busy' in samples[0]:
            check(samples[0]['cpu_busy']<=20 and
                  statistics.median(s['cpu_busy'] for s in samples)<=25, 'host load above limit')
        sensors.extend(samples)
        with path.with_suffix('.csv').open() as stream:
            rows = list(csv.reader(stream))
        check_block(rows)
        for _,arm,rep,ms,final,peak in rows:
            check([final,peak]==ends[mode+'-16'][arm][4:6], 'timing trajectory differs from audit')
            if int(rep)>=0:
                data[mode,arm].append(float(ms))
    for key,values in data.items():
        check(len(values)==6*MODES[:blocks].count(key[0]),'missing repeats')
        if not values:
            continue
        print(*key,'ms per step (min, median, max)',min(values),statistics.median(values),max(values))
    for mode in sorted(set(MODES[:blocks])):
        for arm in ('global4','global8'):
            paired = [100*(a/b-1) for a,b in zip(data[mode,'critical4'],data[mode,arm])]
            print(mode, 'critical4 vs', arm, 'median paired change (%)', round(statistics.median(paired),2))
    print('telemetry samples',len(sensors),'peak temperature',max(r['temperature'] for r in sensors))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('phase',choices=['cpu','sphere','pinch','verify'])
    args=parser.parse_args()
    root=args.root.resolve()

    def run(name,output,*options):
        print('Running',output,flush=True)
        with (root/output).open('x') as dst:
            subprocess.run([str(root/(name+'.exe')),*map(str,options)],stdout=dst,check=True,cwd=root)

    if args.phase in ('cpu','sphere'):
        for n in (12,24):
            for rev in (0,1):
                if args.phase=='cpu':
                    run('budget',f'sphere-{n}-{rev}.csv',n,rev)
                else:
                    run('sphere',f'gpu-{n}-{rev}.csv',n,rev)
    if args.phase=='pinch':
        for n in (10,12,14,16,18):
            run('grasp',f'closed-{n}.csv',0 if n==16 else -1,n)
        for direction in ('pad','block'):
            run('grasp',direction+'-16.csv',-1,16,direction)
        run('grasp','replay-16.csv',0,16,'both','replay')
        check_pinch(root)
    if args.phase in ('cpu','verify'):
        summarize(root)
    if args.phase in ('sphere','verify'):
        compare(root)
    if args.phase=='verify':
        end = check_pinch(root)
        check_times(root,end)
        if (root/'confirmation'/'timing').is_dir():
            count = len(list((root/'confirmation'/'timing').glob('[0-9]*.csv')))
            check(0 < count <= len(MODES), 'invalid confirmation count')
            print('Supplementary host-monitored blocks',count,'of',len(MODES))
            check_times(root/'confirmation',end,count)


if __name__=='__main__':
    main()
