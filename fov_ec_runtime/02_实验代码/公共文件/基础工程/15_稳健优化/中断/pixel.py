"""Pixel-level motion features from one member's purchased coordinates."""
import sys,os
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
P15=Path(__file__).resolve().parent
LEG=P15.parents[1]/'14_深度优化'/'短程'
sys.path.insert(0,str(LEG))
from features14 import *
def pixel(x):
    assert np.isfinite(x).all()
    n,w=x.shape[:2];z=x[:,:,0].astype(float)+1j*x[:,:,1].astype(float)
    d=np.diff(z,axis=1);u=(z[:,12:]-z[:,2:-10])/10
    b=d[:,11:].real*(1+1j)+u
    avg=lambda s:np.mean(s,1)
    fl=[]
    # Isolated reversals, quantized increments and competing interpretations of axis jitter.
    for v in [d.real,d.imag,d[:,11:].real]:
        a=v[:,1:-1];l=v[:,:-2];r=v[:,2:]
        fl.extend([avg((a==0)&(l==0)),avg((a==0)&(r==0)&(l==0)),avg((abs(a)==1)&(a==r)),
                   avg((abs(a)==1)&(a==l)&(a==r)),avg((r*a<0)&(l*a<0)),avg((r*a<0)&(a+l==0)),
                   avg((a==0)&(l*r<0)),avg((a==0)&(abs(l+r)>=3)),avg((a==0)&(l==r)&(l!=0)),
                   avg((a*(l+r)<0)&(abs(a)==1)),avg(abs(a-(l+r)/2)),avg(abs(a+(l+r)/2)),
                   avg(np.sign(r)*np.sign(l)),avg((abs(a)==1)&(l*r==0)),avg(abs(v)**2)])
    # Compare several local smoothers with the original displacement magnitude.
    for v in [d,d.real,b,u]:
        mag=abs(v)
        fl.extend([avg(mag<.8),avg(mag<1.25),avg(mag>2.5),avg(mag**2),avg(np.sqrt(mag+.1)),
               avg(abs(mag[:,1:]-mag[:,:-1])),avg((mag[:,1:]<=1)&(mag[:,:-1]<=1))])
        for j in [1,2,3]:
            v1=v[:,j:];v0=v[:,:-j]
            fl.extend([avg(abs(v1+v0))*.5-avg(mag),avg(abs(v1-v0)),avg(abs(v1)*abs(v0)),avg((np.real(v1*v0.conj())<0))])
        a=v[:,1:-1];l=v[:,:-2];r=v[:,2:]
        fl.extend([avg(abs(.8*a+.1*(l+r)))-avg(abs(a)),avg(abs(1.2*a-.1*(l+r)))-avg(abs(a))])
    # The empirical VCL includes a missing leading position, so early and terminal changes can matter.
    for v in [abs(d),abs(d.real),abs(b),abs(u)]:
        fl.extend([v[:,0],avg(v[:,:3]),avg(v[:,-3:]),v[:,-1],avg(v[:,:8])-avg(v)])
    c=np.cumsum(u[:,1:],1);rad=abs(c);peak=rad.max(1);j=rad.argmax(1)
    fl.extend([peak/(w-12),peak-abs(c[:,-1]),(j==0),j/(w-12),avg(rad>=peak[:,None]-.4),
               avg((peak[:,None]-rad).clip(0.,1.)),(peak-abs(c[:,-1])<.1)])
    return np.column_stack(fl).astype('f')
def fit_pixel(q,px,target,mode='wide'):
    x=np.column_stack([q,px]) if mode=='wide' else q
    mean=x.mean(0,dtype=float);sd=x.std(0,dtype=float).clip(.001)
    a=np.column_stack([np.ones(len(q)),np.clip((x-mean)/sd,-6,6)])
    target=target-q[:,:3]
    ridge=np.r_[.001,np.full(q.shape[1],16.),np.full(x.shape[1]-q.shape[1],16.)]
    weight=np.linalg.solve(a.T@a+np.diag(ridge),a.T@target)
    return dict(mu=mean,sd=sd,weight=weight)
def apply_pixel(q,px,c):
    x=np.column_stack([q,px]) if len(c['mu'])>q.shape[1] else q
    y=q[:,:3]+np.clip((x-c['mu'])/c['sd'],-6,6)@c['weight'][1:]+c['weight'][0]
    return y
def make():
    import pandas as pd
    from frozen import roster,BOARS
    r=roster();a=np.load(LEG/'training.npz')
    np.testing.assert_array_equal(a['row'],r.row)
    ids=a['idx'];w=a['w'];t=a['truth'];ei=a['ei'];q=a['eq']
    tab=pd.read_csv(P15.parents[1]/'03_实验结果'/'明细'/'linkage'/'linkage.csv')
    start=(tab.n.cumsum().values-tab.n.values)[r.row.values-1]
    co=pd.read_csv(P15.parents[1]/'02_原始数据'/'Saul_traj.txt',header=None,usecols=[5,6],dtype='int32').to_numpy()
    current=None;ends=None
    for width in range(31,120):
        wh=np.flatnonzero(w==width)
        hold=np.flatnonzero(r.length.values[ei]==width)
        both=np.r_[ids[wh],ei[hold]]
        if not len(both):continue
        x=np.vstack([pixel(co[start[rows,None]+np.arange(width)]) for rows in np.array_split(both,1+len(both)//768)])
        if current is None:
            current=np.empty((len(ids),x.shape[1]),'f');ends=np.empty((len(ei),x.shape[1]),'f')
        current[wh]=x[:len(wh)];ends[hold]=x[len(wh):]
    np.savez(P15/'pixel.npz',px=current,ends=ends)
    logs=[]
    for style in ['wide','basic']:
        pred=np.zeros_like(t[ei,:3])
        for boar in BOARS:
            tr=r.ID1.values[ei]!=boar;sel=np.flatnonzero(tr)
            c=fit_pixel(q[sel],ends[sel],t[ei[sel],:3],mode=style)
            pred[~tr]=apply_pixel(q[~tr],ends[~tr],c)
        for group in ['short','all']:
            mask=r.length.values[ei]<61 if group=='short' else np.ones(len(ei),bool)
            err=np.mean(np.abs(pred-t[ei,:3])[mask],0)
            logs.append(dict(mode=style,subset=group,VCL=err[0],ALH=err[1],VAP=err[2]))
    df=pd.DataFrame(logs);print(df.to_string(index=False),flush=True)
    df.to_csv(P15/'量化核验.csv',encoding='utf-8-sig',index=False)
if __name__=='__main__':make()