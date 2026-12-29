"""One instance per held-out animal. Call process(read) sequentially, in a single thread."""
from locked21 import *
from stream21 import Candidate21
from live20 import Capture,raw106,reader,packets
from exit21 import adjust21
from copy import deepcopy
class SpatialCopy:
    def __init__(self,model):
        self.model=model;self.last={}
    def from_prefix(self,x,*args):
        p=self.model.from_prefix(x,*args)
        self.last[x.shape[1]]=p
        return p

class Proposed21(Candidate21):
    def __init__(self,fold):
        super().__init__(fold,POLICY)
        self.new.model=Capture(self.new.model)
        self.net18=Capture(self.net18)
        self.spatial=SpatialCopy(self.spatial)
    def acquire(self,read):
        rec=super().acquire(read)
        self.received=rec['received']
        self.st=rec['stop'].copy()
        return rec
    def initial_scores(self,rec):
        o=super().initial_scores(rec)
        self.early=o['extra']
        return o
    def process(self,read):
        captures=[self.new.model.last,self.net18.last,self.spatial.last]
        for cache in captures:cache.clear()
        out=super().process(read)
        base=out['scores']
        u=base.copy();v=base.copy()
        h=out['lost']&(out['seen']>=61)&(out['seen']<91)
        if np.any(h):
            u[h]=adjust21(self.conv,self.received[h],out['seen'][h],base[h])
            v[h]=u[h]
        for w,risk in self.new.model.last.items():
            idx=np.flatnonzero((self.st==w)&~out['lost']&~out['extend'])
            assert len(idx)==len(risk)
            k=np.searchsorted(np.flatnonzero(self.st==w),idx)
            u[idx],v[idx]=revise(base[idx],self.st[idx],risk.astype(float),self.net18.last[w][k].astype(float),
                                   self.early[idx].astype(float),self.spatial.last[w])
        for cache in captures:cache.clear()
        del self.received,self.st,self.early
        out['schedule_only']=base
        out['scores']=u;out['classes']=u>=self.cut
        out['sensitivity']=v
        return out

def verify():
    fingerprint()
    xy,r=raw106()
    table=pd.read_csv(OUTPUT/'原序逐轨.csv.gz')
    np.testing.assert_array_equal(table.row,r.row)
    book=pd.read_csv(OUTPUT/'原序预算.csv')
    rng=np.random.default_rng(713507)
    rows=[];sens=np.full(len(r),np.nan);score=np.full(len(r),np.nan)
    for i,boar in enumerate(BOARS):
        model=Proposed21(i)
        ledger=book[(book.policy==POLICY)&(book.boar==boar)].reset_index(drop=True)
        chosen=set(ledger.groupby('field').n.idxmax().values)
        used=np.zeros(2,int);arrivals=0
        for pos,t in ledger.iterrows():
            ix=table.index[(table.ID1==boar)&(table.ID2==t.video)].to_numpy()
            ref=table.iloc[ix];x=xy[ix]
            assert len(ix)==t.n
            if pos in chosen:before=deepcopy(model.session)
            stream=reader(packets(x));calls=0
            def read():
                nonlocal calls
                calls+=1
                assert calls<=106
                return stream()
            out=model.process(read)
            assert calls<=out['field']==t.field and t.reserved==out['reserved']
            paid=np.array([out['field'],out['reserved']])
            used+=paid;arrivals+=len(ix)
            rem=61*np.array([pos+1,arrivals])-used
            np.testing.assert_array_equal(rem,15*model.session.bank)
            assert (rem>=0).all()
            np.testing.assert_array_equal(out['ids'],np.arange(len(ix)))
            for key in ['stop','extend','lost','seen']:np.testing.assert_array_equal(out[key],ref['new_'+key])
            np.testing.assert_allclose(out['schedule_only'],ref.schedule_only,atol=2.e-6,rtol=0)
            score[ix]=out['scores'];sens[ix]=out['sensitivity']
            np.testing.assert_allclose(sens[ix],ref.sensitivity,rtol=0,atol=2.e-6)
            np.testing.assert_array_equal(sens[ix]>=ref.cut.values,ref.sensitivity>=ref.cut)
            np.testing.assert_allclose(score[ix],ref.v21,rtol=0,atol=2.e-6)
            np.testing.assert_array_equal(out['classes'],ref.v21>=ref.cut)
            perturb=0;delta=0.
            if pos in chosen:
                after=model.session
                model.session=before
                change=x.copy()
                mask=(np.arange(106)[None,:]>=out['seen'][:,None])&(~out['lost'][:,None])&np.isfinite(change[:,:,0])
                perturb=int(mask.sum())
                change[mask]=rng.integers(-2500,2500,(perturb,2))
                alt=model.process(reader(packets(change)))
                for key in ['stop','extend','lost','seen','classes','field','reserved']:np.testing.assert_array_equal(alt[key],out[key])
                np.testing.assert_array_equal(after.bank,model.session.bank)
                delta=max(np.max(abs(alt[key]-out[key])) for key in ('scores','sensitivity'))
                assert delta<1.e-12
                model.session=after
            rows.append(dict(boar=boar,video=t.video,n=len(ix),field=t.field,reserved=t.reserved,calls=calls,
                max_abs_error=np.max(abs(score[ix]-ref.v21)),changes=int((out['classes']!=(ref.v21>=ref.cut)).sum()),
                check=int(pos in chosen),perturbed=perturb,delta=delta))
        print(boar,len(rows),flush=True)
    assert len(rows)==275 and np.isfinite(score).all()
    save21(pd.DataFrame(rows),'逐包与扰动.csv')
    save21(pd.DataFrame(dict(row=table.row,v21_stream=score,sensitivity=sens)),'原序逐包分数.csv.gz')
    print('max error',np.max(abs(score-table.v21)), 'perturbed',sum(x['perturbed'] for x in rows))
if __name__=='__main__': verify()
