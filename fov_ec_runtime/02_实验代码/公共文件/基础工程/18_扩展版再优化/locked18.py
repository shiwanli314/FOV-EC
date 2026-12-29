"""Paired R18 policies and unchanged classification thresholds, locked before reordering."""
from panel18 import *
MAIN18='m2r3'
COST18='prior'
COMPARE18=('prior',MAIN18,'spare0','m2r1')
LATE18='weighted_late'
def predicted18(o,net,rank=True):
    feats=prepare_gate(o,net)
    return apply_gate(o,feats,dict(also=.30,growing=.25),dict(persistent=.35,at_risk=.30) if rank else {})
def variants18(b,o,policy):
    early=predicted18(o,o['neural'])
    both=attach(early,o,b.end18)
    if policy==COST18:
        raw=predicted18(o,o['neural'],False)
        np.testing.assert_array_equal(early>=o['cut'],raw>=o['cut'])
        return dict(v16=o['p'],v17=o['v17'],wide=o['wide'],prefix18=early,exit18=attach(o['v17'],o,b.end18),
                    no_rank18=attach(raw,o,b.end18),same91=both)
    final=b.finish(o,both,LATE18)
    if policy==MAIN18:
        return dict(v18=final,previous_first=b.finish(o,o['v17'],LATE18),
                    old_forecast=b.finish(o,both,'v17'),single=b.finish(o,both,'late'),
                    mixture=b.finish(o,both,'weighted'),direct=b.finish(o,both,'direct'))
    return {policy:final}
def freeze():
    files=[HOME/(p+'.py') for p in ('sim18','locked18','neural18','gate18','panel18','smooth18','later18','search18','acq18')]
    files+=sorted(WEIGHT.glob('*.npz'))+[HOME/'终点'/f for f in ['end18.py','stable18.py','scores_s.npz']]
    t=pd.DataFrame([dict(path=str(f.relative_to(HOME)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files])
    target=OUTPUT/'复核前指纹.csv'
    if not target.exists():write18(t,target.name)
    pd.testing.assert_frame_equal(t,pd.read_csv(target))
def run():
    freeze()
    b=Study18()
    for tag,reps in BATCHES18:
        simulate18(b.pack,COMPARE18,reps,tag)
if __name__=='__main__':run()