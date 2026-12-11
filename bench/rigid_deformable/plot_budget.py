"""Plot the two-sided grasp results from the archived CSVs with Matplotlib."""
import csv
import io
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt

results = Path(__file__).parent / 'results'
arms = [('global4', 'Global K=4', '#265582', 'o'),
        ('global8', 'Global K=8', '#008875', 's'),
        ('critical4', 'Critical-first K=4', '#bf4b17', '^')]
ns = [10, 12, 14, 16, 18]
ink = '#172d42'

with zipfile.ZipFile(results/'budget-3080ti.zip') as archive:
    scores = list(csv.reader(io.StringIO(archive.read('replay-16.csv').decode())))
    slip = {n:{r[1]:float(r[5]) for r in csv.reader(io.StringIO(archive.read(f'closed-{n}.csv').decode()))
               if r[0]=='summary'} for n in ns}

fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.95))
fig.subplots_adjust(left=.06, right=.975, bottom=.22, top=.77, wspace=.30)
for ax in (left,right):
    ax.tick_params(length=0, pad=6, colors=ink, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)

left.set_title('Critical VT recall at 16 subdivisions', loc='left', color=ink, weight='bold', fontsize=11)
left.grid(axis='y',color='#dde5ee',lw=.7)
left.set_ylim(0,118)
left.set_yticks([0,25,50,75,100], ['0','25','50','75','100%'])
left.set_xticks([0,1], ['Global Top-4','Cross-body Top-4'])
left.set_xlabel('Identical states, 13 checkpoints',color='#495d71',fontsize=9,labelpad=10)
right.set_title('Peak slip in the two-sided grasp', loc='left', color=ink, weight='bold', fontsize=11)
right.set_yscale('log')
right.set_ylim(.33,240)
right.set_xlim(9,19)
right.set_yticks([.5,1,3,10,30,100], ['0.5','1','3','10','30','100 mm'])
right.minorticks_off()
right.grid(axis='y',color='#dde5ee',lw=.7)
right.set_xticks(ns)
right.set_xlabel('Pad subdivisions per side',color='#495d71',fontsize=9,labelpad=10)
for i,(arm,label,color,marker) in enumerate(arms):
    rows = [r for r in scores if r[0]=='score' and r[2:4]==[arm,'vt']]
    for j,k in enumerate([6,8]):
        pct = 100*sum(int(r[k]) for r in rows)/sum(int(r[k+1]) for r in rows)
        x = j+.25*(i-1)
        left.bar(x,pct,width=.21,color=color)
        left.text(x,pct+3,f'{pct:.1f}'.removesuffix('.0'),ha='center',color=ink,fontsize=9)
    right.scatter([n+.31*(i-1) for n in ns],[slip[n][arm] for n in ns],
                  marker=marker,s=44,color=color,label=label,zorder=4)
right.plot(ns,[slip[n]['all'] for n in ns],ls='--',lw=1.5,color='#67778a',label='Analytic reference')
right.annotate('Drop',xy=(15.69,slip[16]['global4']),xytext=(10,-1),textcoords='offset points',color=ink,fontsize=9)
fig.legend(*right.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.99),
           ncol=4,frameon=False,labelcolor=ink,fontsize=10,columnspacing=2)
fig.savefig(results/'budget-3080ti.png',dpi=160,facecolor='white')
