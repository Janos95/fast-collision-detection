"""Check translation, leave/return threshold, fresh hash and reset controls."""
import json
import sys
from pathlib import Path

import numpy as np
from returning_fold import motion, R, ARMS, validated

root, library, output, tag, k = sys.argv[1:]
sys.path.insert(0, str(Path(root)/'python'))
import fast_collision as fc
fc._find_library=lambda: Path(library).resolve()

for arm in ('hash2','hash1','bvh8','meshlet'):
    q, f, _ = motion()
    d=fc.CollisionDetector(q[0], f, query_radius=R, **ARMS[arm])
    def trial(q, name):
        d.reset()
        emitted=[]
        for x in q:
            pairs=d.detect(x,R)[:2]
            assert d.found_counts()==tuple(map(len,pairs))
            validated(pairs,f,d.edges,int(k))
            emitted.append(list(map(len,pairs)))
        result=dict(tag=tag,arm=arm,name=name,k=int(k),counts=emitted)
        with Path(output).open("a") as log:
            print(json.dumps(result),file=log)
        return emitted
    for peak in (.80,.95,.99,1.,1.005,1.01,1.015,1.02,1.08,1.16,1.22,1.26,1.30):
        q,f,_=motion(peak)
        x=trial(q,"peak_"+str(peak))
        if arm=="bvh8":
            assert x[-1]==[6,9]
        if peak>=1.015:
            assert x[-2]==[0,0]
    for shift in (0.,.1,.25,.5,.75,1.,2.,4.,8.,16.):
        q,f,_=motion(shift=shift)
        trial(q,"offset_"+str(shift))
    q,f,_=motion()
    trial(q[1:],"phase_shift")
    trial(q[[0,1,2,2,2,3]],"long_gap")
    trial(q,"prime")
    assert trial(q[[2,2,2,2]],"after_reset_outside")==[[0,0]]*4
    trial(q[[0,1,2,2]],"remain_outside")
    d.close()
