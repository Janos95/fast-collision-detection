"""Validate and aggregate the rolling-sphere budget sweep. All counts are per frame."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

METRICS = ('global','global_top','cross','cross_top','all','same')
RULES = ['global4','global8'] + [f'{p}{i}' for p in ('reserve','critical') for i in range(1,5)]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(root):
    groups = defaultdict(list)
    frames = {}
    for n in (12,24):
        for rev in (0,1):
            with (root/f'sphere-{n}-{rev}.csv').open() as src:
                for row in csv.DictReader(src):
                    kind,owner,rule = [row.pop(k) for k in ('kind','owner','policy')]
                    r = {k:int(v) for k,v in row.items()}
                    t = r['frame']
                    key = (n,rev,t,kind,owner,rule)
                    check(key not in frames and (r['n'],r['reversed']) == (n,rev), key)
                    check(r['k']==(8 if rule=='global8' else 4),key)
                    check(all(0 <= r[m+'_hit'] <= r[m+'_slots'] for m in METRICS),key)
                    frames[key] = r
                    groups[n,rev,kind,owner,rule].append(r)
    check(len(frames)==4*48*4*len(RULES),'incomplete sweep')
    for (n,rev,t,kind,owner,rule),r in frames.items():
        ref = frames[n,rev,t,kind,'canonical','global4']
        check(all(r[m+'_slots']==ref[m+'_slots'] for m in METRICS),'moving target')
        canonical = 'soft' if not rev else 'rigid'
        if kind=='ee' and owner==canonical:
            check(r==frames[n,rev,t,kind,'canonical',rule],'owner mismatch')
        if rule!='global8':
            check(r['emitted']==frames[n,rev,t,kind,owner,'global4']['emitted'],'budget mismatch')
        if rule.startswith('critical'):
            both = frames[n,rev,t,kind,owner,'reserve'+rule[-1]]
            check(r['all_hit']==both['all_hit'] and r['same_hit']>=both['same_hit'],'gating')
        check(r['all_slots']==frames[n,1-rev,t,kind,'canonical','global4']['all_slots'],'different physical target')
    output=[]
    for (n,rev,kind,owner,rule),rows in sorted(groups.items()):
        check(sorted(r['frame'] for r in rows)==list(range(48)),'missing frame')
        row = dict(n=n,reversed=rev,kind=kind,owner=owner,policy=rule,k=rows[0]['k'],
                   emitted=sum(r['emitted'] for r in rows))
        for metric in METRICS:
            hits,slots = [sum(r[metric+'_'+k] for r in rows) for k in ('hit','slots')]
            row[metric+'_hit'],row[metric+'_slots'] = hits,slots
            row[metric+'_pct'] = round(100*hits/slots,6) if slots else None
        output.append(row)
    with (root/'summary.csv').open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    for row in output:
        if row['n']==24 and row['policy'] in ('global4','global8','critical1','critical2','critical3','critical4','reserve4'):
            if row['kind']=='vt' and row['reversed']: continue
            if row['owner']!='canonical' and row['policy'] not in ('global4','global8','critical4'):continue
            print(*(row[k] for k in ('reversed','kind','owner','policy','cross_pct','all_pct','global_pct','same_hit','cross_hit','cross_slots','all_hit','all_slots')))


if __name__=='__main__':
    summarize(Path(sys.argv[1]))
