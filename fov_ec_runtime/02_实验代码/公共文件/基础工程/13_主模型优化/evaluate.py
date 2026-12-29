"""Pair all schedules by held animal, input order and outcome cohort."""
from output import *
from sklearn.metrics import f1_score
from scipy.special import expit

def matched(a,b,y,c):
    # Diagnostic PR points only. Use the highest threshold retaining the original number of true positives.
    tp=int((y&(a>=c)).sum())
    def needed(v):
        if not tp:return 0
        cut=np.sort(v[y])[-tp]
        return int(np.sum((v>=cut)&~y))
    return tp,needed(a),needed(b)

def assess():
    r,z,scale,forecast,duration=data_pack();ev=Evaluation(r)
    rows=[];folds=[];checks=[];costs=[];matched_rows=[];cohorts=('main','valid','short')
    for tag,reps in [('dev',DEV),('hold',NEW)]:
        d=read(POLICY,tag);orig=read('Delayed',tag)
        for g in (d,orig):
            np.testing.assert_array_equal(g['rep'],reps)
            np.testing.assert_array_equal(g['row'],r.row)
        budgets=pd.read_csv(OUT/(tag+'_预算账本.csv.gz'))
        budgets=budgets[budgets.policy.isin(['Delayed',POLICY])]
        assert len(budgets)==len(reps)*275*2
        assert (budgets.groupby(['rep','boar','pos']).video.nunique()==1).all()
        for col,n in [('field','field_credit'),('reserved','track_credit')]:
            balance=61*(1 if col=='field' else budgets.n)-budgets[col]
            balances=balance.groupby([budgets.policy,budgets.rep,budgets.boar],sort=False).cumsum()
            np.testing.assert_array_equal(balances,15*budgets[n])
            assert (balances>=0).all()
        for j,rep in enumerate(reps):
            group='original' if rep==-1 else 'reverse' if rep==-2 else 'dev24' if tag=='dev' else 'new96'
            def result(d,policy):
                obs=extract(r,z,d,j,forecast);st=obs['st']
                a=duration[np.searchsorted(W,st),np.arange(len(st))]
                score1=terminal(obs,scale,a)
                pre=score(obs,scale,a,(CONFIG[0],CONFIG[1],0.,'off'))
                np.testing.assert_array_equal(score1>=r.cut,pre>=r.cut)
                assert np.isfinite(score1).all()
                assert not (obs['lost']&r.main).any()
                for i,anim in enumerate(BOARS):
                    mask=r.ID1==anim;n=int(mask.sum());num=r.ID2[mask].nunique()
                    cap=d['field'][j,i];reserved=d['reserved'][j,i]
                    assert reserved==np.sum(st[mask])+15*obs['lost'][mask].sum()
                    assert cap<=num*61 and reserved<=n*61
                    costs.append(dict(group=group,rep=rep,policy=policy,boar=anim,n=n,videos=num,
                            Field=cap/num,Reserved=reserved/n,Lost=obs['lost'][mask].sum()))
                return obs['p'],pre,score1
            o,_,only=result(orig,'Delayed')
            base,pre,p=result(d,POLICY)
            for variant,g,s in [('original',orig,o),('score_only',orig,only),('schedule_only',d,base),
                             ('no_rank_adjust',d,pre),('candidate',d,p)]:
                for cohort in cohorts:
                    info=dict(group=group,rep=rep,variant=variant,cohort=cohort)
                    v=ev.evaluate(s,g['stop'][j],cohort,info,folds)
                    count=sum(g['lost'][j,ev.groups[cohort,i][0]].sum() for i in range(5))
                    rows.append(dict(**info,**v,**budget(g,j),Lost=count))
                    if variant=='candidate':
                        for i,anim in enumerate(BOARS):
                            ix,_,_,y,_=ev.groups[cohort,i]
                            tp,old,new=matched(o[ix],s[ix],y,r.cut.values[ix])
                            matched_rows.append(dict(group=group,rep=rep,boar=anim,cohort=cohort,
                                         target_TP=tp,old_min_FP=old,candidate_min_FP=new))
                    if rep in (-1,-2,5000,5095):
                        for i,anim in enumerate(BOARS):
                            ix,_,_,y,_=ev.groups[cohort,i]
                            assert abs(average_precision_score(y,s[ix])-folds[-5+i]['AP'])<1e-12
                            assert abs(f1_score(y,s[ix]>=r.cut.values[ix])-folds[-5+i]['F1'])<1e-12
    df=pd.DataFrame(rows);details=pd.DataFrame(folds)
    write(df,'逐顺序结果.csv')
    write(details,'逐猪逐顺序.csv.gz');write(pd.DataFrame(costs),'逐猪观察成本.csv')
    write(pd.DataFrame(matched_rows),'同召回排序诊断.csv.gz')
    write(details[(details.rep==-1)&details.variant.isin(['original','candidate'])],'原序逐猪.csv')
    val=['AP','F1','FP','FN','Brier','MAE','Field','Reserved','Scored','Lost']
    sub=df.groupby(['group','cohort','variant'],sort=False,as_index=False)[val].mean()
    write(sub,'分项比较.csv')
    summary=sub[sub.variant.isin(['original','candidate'])]
    write(summary,'主模型比较.csv')
    print(summary[summary.group.isin(['original','new96'])].round(6).to_string(index=False))
    for (group,cohort),block in df.groupby(['group','cohort']):
        a=block[block.variant=='original'].set_index('rep')
        b=block[block.variant=='candidate'].set_index('rep')
        for k in val:
            v=(b[k]-a[k]).values
            sign=1 if k in ('AP','F1') else -1
            checks.append(dict(group=group,cohort=cohort,metric=k,reps=len(v),candidate_minus_old=v.mean(),
                        lower=np.min(v),upper=np.max(v),better=(v*sign>1e-12).sum(),
                        ties=(np.abs(v)<=1e-12).sum(),worse=(v*sign< -1e-12).sum()))
    cnt=pd.DataFrame(checks);write(cnt,'配对变化.csv')
    print(cnt[cnt.group=='new96'].round(6).to_string(index=False))
if __name__=='__main__':
    assess()