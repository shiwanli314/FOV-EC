"""Prespecified evaluation. Separate sequential and offline protocols."""
from point19 import *
ARM19=(MAIN18,ONLINE,'m2r1','spare0')
OFF19=(BATCH,'queue64_5_size','queue64_5_linear','queue64_6_breadth','queue64_5_mass')
LIMIT19=.20
def arms(b,o,label):
    p=o['v18'];out=b.predict(o,LIMIT19)
    if label==ONLINE:
        return dict(v19=out,dispatch=p,early=b.predict(o,LIMIT19,late=False),
           late=b.predict(o,0,0),context_only=b.predict(o,LIMIT19,0),signal_only=b.predict(o,0,.25),
           active=b.predict(o,.3))
    if label==MAIN18:return dict(v18=p,fixed_stops=out)
    if label==BATCH:return dict(batch19=p,batch_joint=out)
    if label=='spare0':return dict(spare0=p,spare_joint=out)
    return {label:p}
def fingerprint():
    files=[HERE19/(p+'.py') for p in ('velocity19','risk19','pilot19','point19','replay19','locked19','调度/policy19','长窗/alternate19b','长窗/duration19','长窗/cohort19','长窗/geo19')]
    files+=[HERE19/'复核前设定.md',CACHE19/'risk.npz',HERE19/'长窗/long19b.npz']
    files+=sorted(WEIGHT19.glob('*.npz'))
    for pref in ['duration','cohort']:files+=sorted((HERE19/'长窗').glob(pref+'_?.npz'))
    table=pd.DataFrame([dict(path=str(f.relative_to(HERE19)),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files])
    path=OUT19/'复核前指纹.csv'
    if not path.exists():write19(table,path.name)
    pd.testing.assert_frame_equal(table,pd.read_csv(path))
def run():
    fingerprint()
    b=Project19()
    for tag,reps in [('offline',(-1,)),('dev',PILOT),*BATCHES19]:
        labels=OFF19 if tag=='offline' else ARM19
        data=simulate19(b.pack,labels,reps,tag)
        if tag=='dev':
            for label,d in data.items():
                old=candidate(label)
                for k,v in d.items():np.testing.assert_allclose(v,old[k],atol=1.e-10,rtol=0)
        if tag=='offline':
            with np.load(CACHE19/'batch_original.npz') as f:
                for key,v in data[BATCH].items():np.testing.assert_allclose(v,f[key],atol=1.e-10,rtol=0)
        del data
if __name__=='__main__':run()