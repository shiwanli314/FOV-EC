"""Read the original coordinates, check decision, cost and score of every enrolled track."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / '公共文件'))
from 主模型 import Proposed,BOARS
from live21 import raw106,packets,reader
from 项目路径 import P, REPORT
import argparse
import numpy as np
import pandas as pd
def run(check_only=False):
    xy,r=raw106()
    ref=pd.read_csv(REPORT/'原序逐轨.csv.gz',float_precision='round_trip')
    np.testing.assert_array_equal(ref.row,r.row)
    book=pd.read_csv(REPORT/'原序预算.csv')
    book=book[book.policy=='guard21']
    log=[];scores=np.zeros(len(r));prediction=np.zeros(len(r),bool)
    for fold,name in enumerate(BOARS):
        model=Proposed(fold);cost=np.zeros(2,int);count=0
        for j,info in enumerate(book[book.boar==name].itertuples()):
            g=ref[(ref.ID1==name)&(ref.ID2==info.video)]
            ids=g.index.values
            assert len(ids)==info.n
            np.testing.assert_allclose(g.cut,model.cut,atol=1.e-12,rtol=0)
            out=model.process(reader(packets(xy[ids])))
            np.testing.assert_array_equal(out['ids'],np.arange(len(ids)))
            for key in ('stop','seen','lost','extend'):np.testing.assert_array_equal(out[key],g['new_'+key])
            np.testing.assert_allclose(out['scores'],g.sensitivity,atol=2e-6,rtol=0)
            np.testing.assert_array_equal(out['classes'],g.sensitivity>=g.cut)
            np.testing.assert_array_equal(out['classes'],out['scores']>=model.cut)
            assert out['field']==info.field and out['reserved']==info.reserved
            cost+=np.array([info.field,info.reserved]);count+=len(ids)
            balance=61*np.array([j+1,count])-cost
            assert min(balance)>=0
            np.testing.assert_array_equal(balance,15*model.session.bank)
            scores[ids]=out['scores'];prediction[ids]=out['classes']
            log.append(dict(boar=name,video=info.video,n=len(ids),field=info.field,reserved=info.reserved,
                 max_error=np.abs(scores[ids]-g.sensitivity).max(),class_changes=(prediction[ids]!=(g.sensitivity>=g.cut)).sum()))
        print(name,len(log),flush=True)
    assert len(log)==275 and sum(t['n'] for t in log)==20121
    np.testing.assert_array_equal(prediction,ref.sensitivity>=ref.cut)
    out=P/'结果'
    fields=pd.DataFrame(log)
    tracks=pd.DataFrame(dict(row=r.row,Proposed=scores,positive=prediction,cut=ref.cut))
    if check_only:
        # Only the acquisition ledger is common to both heads. Verify the new
        # scores against the readout reference, not old floating-point errors.
        ledger = ['boar','video','n','field','reserved']
        saved = pd.read_csv(out/'正式入口逐场复核.csv',usecols=ledger)
        pd.testing.assert_frame_equal(fields[ledger],saved[ledger])
        previous = pd.read_csv(out/'正式入口逐轨分数.csv.gz',float_precision='round_trip')
        pd.testing.assert_frame_equal(tracks,previous,atol=2e-6,rtol=0)
        np.testing.assert_allclose(previous.cut,ref.cut,atol=1.e-12,rtol=0)
        print('Matched acquisition ledger and readout scores',len(fields),len(tracks),flush=True)
    else:
        fields.to_csv(out/'正式入口逐场复核.csv',index=False,encoding='utf-8-sig')
        tracks.to_csv(out/'正式入口逐轨分数.csv.gz',index=False)
    print('Proposed',len(scores),np.max(abs(scores-ref.sensitivity)))
if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Compare with the paper results without writing files.')
    run(check_only=parser.parse_args().check_only)
