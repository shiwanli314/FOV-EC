"""The raw replay is driven by packet requests, not by access to stored lengths."""
from panel18 import *
from neural18 import Forecaster
from live17 import Proposed17
from run import data,reader
def raw106():
    seen91,r=data(HOME.parent/'02_原始数据')
    tab=pd.read_csv(HOME.parent/'03_实验结果'/'明细'/'linkage'/'linkage.csv')
    raw=pd.read_csv(HOME.parent/'02_原始数据'/'Saul_traj.txt',header=None,usecols=[5,6],dtype='int32').to_numpy()
    offset=(tab.n.cumsum()-tab.n).values[r.row.values-1]
    n=r.length.to_numpy()
    xy=raw[offset[:,None]+np.minimum(n[:,None]-1,np.arange(106))].astype(float)
    xy[np.arange(106)[None,:]>=n[:,None]]=np.nan
    np.testing.assert_array_equal(xy[:,:91],seen91)
    np.testing.assert_array_equal(xy,coordinates(r))
    return xy,r
def packets(x):
    have=np.isfinite(x[:,:,0])
    return [{int(i):x[i,k] for i in np.flatnonzero(have[:,k])} for k in range(106)]
def additional(session,record,read,policy):
    # The earlier acquisition has just charged 91 or fewer points. Only tracks still
    # active at position 91 are eligible. Settle the extra bill before calling read.
    idx=np.flatnonzero(record['stop']==91)
    selected=idx[take_next(session,record['visible'][idx,1],policy)]
    n=len(record['ids']);extend=np.zeros(n,bool)
    seen=record['seen'].copy();lost=record['lost'].copy()
    f=record['field'];paid=record['reserved']
    tail=np.full((len(selected),106,2),np.nan)
    if len(selected):
        assert record['frames']==f==91
        extend[selected]=True;bill_extra(session,selected)
        f=106;paid+=len(selected)*15
        active=np.arange(len(selected))
        tail[:,:91]=record['xy'][selected,:91]
        keys=record['ids'][selected]
        for w in range(91,106):
            pkt=read() or {}
            ok=np.array([keys[i] in pkt for i in active],bool)
            lost[selected[active[~ok]]]=True
            active=active[ok]
            if not len(active):break
            tail[active,w]=np.array([pkt[keys[i]] for i in active])
            seen[selected[active]]+=1
        np.testing.assert_array_equal(buffer_size(tail),seen[selected])
    complete=np.where(extend&~lost,106,record['stop'])
    assert paid==complete.sum()+15*lost.sum()
    assert (seen>=complete).all() and (seen<complete+15).all()
    return dict(extra=selected,extend=extend,seen=seen,lost=lost,stop=complete,field=f,reserved=paid,tail=tail)
