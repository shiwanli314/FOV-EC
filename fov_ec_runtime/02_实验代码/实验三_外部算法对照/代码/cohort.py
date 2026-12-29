"""Reconstruct the eligible training prefixes and the paired, observed test windows."""
from pathlib import Path
import hashlib,sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'公共文件'))
from 项目路径 import P, ROOT, REPORT
OUT=P/'结果'/'外部对照'
BOARS=('balder','berthrand','emperador','heimdall','loki')
WINDOWS=(31,46,61,76,91,106)
SEED=31061
METHODS={'lr':'Logistic regression','svm':'SVM (RBF)','et':'Extra Trees',
         'xgb':'XGBoost','cat':'CatBoost','lstm':'LSTM','inception':'InceptionTime',
         'mini':'MiniROCKET','hydra':'HYDRA','mrh':'MultiROCKET–HYDRA'}
PROPOSED='sensitivity'
def cohort():
    r=pd.read_csv(REPORT/'原序逐轨.csv.gz',float_precision='round_trip')
    b=pd.read_csv(REPORT/'原序预算.csv').query("policy=='guard21'").copy()
    assert len(r)==20121 and r.row.is_unique and len(b)==275 and b.n.sum()==len(r)
    assert set(r.ID1)==set(BOARS)
    assert r.valid.sum()==19991 and r.main.sum()==6054 and (r.valid&r.y).sum()==2046
    assert (r.main&r.y).sum()==898 and (r.valid|~r.main).all()
    assert (r.new_seen<=r.length).all() and (r.new_seen==np.where(r.new_lost,r.length,r.new_stop)).all()
    assert (r.new_stop+15*r.new_lost.astype(int)).sum()==b.reserved.sum()
    assert (b[['field_credit','track_credit']]>=0).all().all()
    assert (b.groupby('boar').field.mean()<=61).all()
    assert (b.groupby('boar').reserved.sum()<=61*b.groupby('boar').n.sum()).all()
    return r,b

def norm(z):return np.sqrt(np.square(z).sum(-1))
def describe(x):
    # Raw pixels. All windows and smoothers operate on the passed prefix only.
    n,t,_=x.shape
    delta=np.diff(x,axis=1)
    step=norm(delta)
    turn=(delta[:,1:]*delta[:,:-1]).sum(2)/np.maximum(step[:,1:]*step[:,:-1],1e-9)
    radius=norm(x-x[:,:1])
    sm=np.lib.stride_tricks.sliding_window_view(x,10,axis=1).mean(-1)
    motion=np.diff(sm[:,2:],axis=1)
    smstep=norm(motion)
    spread=norm(sm[:,3:]-sm[:,3:4]).max(1)
    dev=norm(x[:,5:t-4]-sm)
    s=step.mean(1); path=step.sum(1).clip(min=1e-9)
    # Include both ordinary and source-informed lateral-motion proxies (see check_linkage.py).
    lat=2*norm(np.diff(x[:,11:,0:1],axis=1)+motion).mean(1)
    arc=smstep.mean(1)
    vec=[s,arc,radius[:,-1]/path,radius.max(1)/path,arc/s.clip(min=1e-9),
         spread/len(motion[0]),spread/(s*len(motion[0])).clip(min=1e-9),
         lat,dev.mean(1),dev.max(1),radius.max(1),radius[:,-1],radius.std(1),
         step.std(1),step.max(1),smstep.std(1),step[:,:10].mean(1),step[:,-10:].mean(1),
         norm(x[:,-1]-x[:,-11]),turn.mean(1),turn.std(1),(turn<0).mean(1),
         norm(delta[:,1:]-delta[:,:-1]).mean(1),np.mean(step==0,1),
         np.mean(delta[:,:,0]**2,1),np.mean(delta[:,:,1]**2,1)]
    for gap in (3,7,15):
        dist=norm(x[:,gap:]-x[:,:-gap])
        vec.extend([dist.mean(1)/gap,dist.std(1)/gap])
    # At the same 64 relative times, use six movement channels. No post-stop padding.
    def align(z):
        k=np.linspace(0,z.shape[1]-1,64)
        a=k.astype(int);w=k-a
        return z[:,a]*(1-w)+z[:,np.minimum(a+1,z.shape[1]-1)]*w
    signals=np.stack([align(a) for a in [delta[:,:,0],delta[:,:,1],step,turn,radius,dev]],1)
    return np.column_stack(vec).astype('f'),signals.astype('f')

def prepare(file):
    all_rows,_=cohort()
    r=all_rows[all_rows.valid].reset_index(drop=True)
    path=ROOT/'02_原始数据/Saul_traj.txt'
    with path.open('rb') as h: assert hashlib.file_digest(h,'sha256').hexdigest()=='1f9dc1dd1c46caaf5eaf2da871d366bf45124791b29ef04a82af9bf39d5fd33a'
    tab=pd.read_csv(ROOT/'03_实验结果/明细/linkage/linkage.csv')
    assert np.array_equal(tab.source_row,np.arange(1,len(tab)+1))
    pos=all_rows.row.to_numpy()-1
    for key,other in [('n','length'),('valid','valid'),('main','main'),('ID1','ID1'),('ID2','ID2')]:
        assert np.array_equal(tab[key].to_numpy()[pos],all_rows[other])
    raw=pd.read_csv(path,header=None,usecols=[5,6],dtype='int32').to_numpy()
    assert len(raw)==tab.n.sum()
    start=(tab.n.cumsum()-tab.n).values[pos]
    # Context available on entry, including all pilot tracks, without labels or future membership.
    pilot,_=describe(raw[start[:,None]+np.arange(31)].astype(float))
    a=pd.DataFrame(pilot[:,[0,2,4,7,8,19]])
    context=a.groupby([all_rows.ID1,all_rows.ID2]).transform('mean').to_numpy()[all_rows.valid]
    start=start[all_rows.valid]
    lengths=r.length.to_numpy()
    # One state per completed checkpoint, plus a separately flagged failed continuation.
    owner,seen,lost=[],[],[]
    for w in WINDOWS:
        ids=np.flatnonzero(lengths>=w)
        owner.extend(ids);seen.extend([w]*len(ids));lost.extend([False]*len(ids))
    ids=np.flatnonzero(lengths<106)
    owner.extend(ids);seen.extend(lengths[ids]);lost.extend([True]*len(ids))
    owner=np.asarray(owner);seen=np.asarray(seen);lost=np.asarray(lost)
    assert len(owner)==87061 and (seen<=lengths[owner]).all()
    # Neither the observed test stop nor a model probability enters this training bank.
    X=np.empty((len(owner),32),np.float32)
    series=np.empty((len(owner),6,64),np.float32)
    for w in np.unique(seen):
        ix=np.flatnonzero(seen==w)
        for batch in np.array_split(ix,(len(ix)+1023)//1024):
            x=raw[start[owner[batch],None]+np.arange(w)].astype(float)
            X[batch],series[batch]=describe(x)
    X=np.column_stack((X,context[owner],seen,lost)).astype('f')
    assert np.isfinite(X).all() and np.isfinite(series).all()
    paid=(seen==r.new_seen.to_numpy()[owner])&(lost==r.new_lost.to_numpy()[owner])
    test=np.flatnonzero(paid)
    test=test[np.argsort(owner[test])]
    assert np.array_equal(owner[test],np.arange(len(r)))
    pilot61=np.flatnonzero((seen==61)&~lost&r.main.to_numpy()[owner])
    assert len(pilot61)==6054
    pig=np.array([BOARS.index(k) for k in r.ID1])
    np.savez(file,X=X,series=series,owner=owner,seen=seen,lost=lost,pig=pig,
             y=r.y.to_numpy(),test=test,pilot61=pilot61,row=r.row.to_numpy())
    print('Prefix bank',X.shape,series.shape,'paired tests',len(test),flush=True)
if __name__=='__main__':prepare(Path(sys.argv[1]))
