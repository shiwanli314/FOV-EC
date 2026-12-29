# Process fields in order for each boar. Schedule on one thread.
from frozen20 import *
import live19
from live19 import Proposed19,packets,reader,raw106,field31
from life20 import Life
from copy import deepcopy

class Capture:
    def __init__(self,model):
        self.model=model;self.last={}
    def predict(self,x,peer,local):
        y=self.model.predict(x,peer,local)
        self.last[x.shape[1]]=y
        return y

class Proposed20(Proposed19):
    def reset(self):
        with bind20():super().reset()
    def __init__(self,fold):
        super().__init__(fold,POLICY20)
        self.new=Capture(self.new)
        self.spatial=Life(fold,True)
        self.individual=Life(fold,False)
    def acquire(self,read):
        rec=super().acquire(read)
        self.x=rec['xy']
        return rec
    def process(self,read):
        self.new.last.clear()
        with bind20():out=super().process(read)
        first=self.x[:,:31]
        peer=field31(first)
        s=out['scores'].copy()
        for w,prob in self.new.last.items():
            ids=np.flatnonzero((out['stop']==w)&~out['lost']&~out['extend'])
            assert len(ids)==len(prob)
            args=(self.x[ids,:w],first,ids,peer[ids])
            a=self.spatial.from_prefix(*args)
            b=self.individual.from_prefix(*args)
            s[ids]=adjust(s[ids],prob,a,b)
        del self.x
        self.new.last.clear()
        out['schedule_only']=out['scores']
        out['scores']=s;out['classes']=s>=self.cut
        return out

def verify():
    fingerprint()
    xy,r=raw106()
    table=pd.read_csv(OUT/'原序逐轨.csv.gz')
    np.testing.assert_array_equal(table.row,r.row)
    book=pd.read_csv(OUT/'原序预算.csv')
    rng=np.random.default_rng(613507)
    rows=[];score=np.full(len(r),np.nan)
    for i,boar in enumerate(BOARS):
        model=Proposed20(i)
        ledger=book[(book.policy==POLICY20)&(book.boar==boar)].reset_index(drop=True)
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
            score[ix]=out['scores']
            np.testing.assert_allclose(score[ix],ref.v20,rtol=0,atol=2.e-6)
            np.testing.assert_array_equal(out['classes'],ref.v20>=ref.cut)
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
                delta=np.max(abs(alt['scores']-out['scores']))
                assert delta<1.e-12
                model.session=after
            rows.append(dict(boar=boar,video=t.video,n=len(ix),field=t.field,reserved=t.reserved,calls=calls,
                max_abs_error=np.max(abs(score[ix]-ref.v20)),changes=int((out['classes']!=(ref.v20>=ref.cut)).sum()),
                check=int(pos in chosen),perturbed=perturb,delta=delta))
        print(boar,len(rows),flush=True)
    assert len(rows)==275 and np.isfinite(score).all()
    save(pd.DataFrame(rows),'逐包与扰动.csv')
    save(pd.DataFrame(dict(row=table.row,v20_stream=score)),'原序逐包分数.csv.gz')
    print('max error',np.max(abs(score-table.v20)), 'perturbed',sum(x['perturbed'] for x in rows))
if __name__=='__main__': verify()
