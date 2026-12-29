"""Paired scoring, counterfactuals and sensitivity to individual animals and trajectories."""
from locked15 import *
from evaluate import matched
def batch(label,tag):
    return saved(label,'finaldev' if tag=='dev' and label!=MAIN else tag)
def check_books():
    a=pd.read_csv(D15/'dev_预算.csv.gz');a=a[a.policy==MAIN]
    data=pd.concat([a,pd.read_csv(D15/'finaldev_预算.csv.gz'),
           *[pd.read_csv(D15/f'{tag}_预算.csv.gz') for tag,reps in BATCHES]],ignore_index=True)
    assert set(data.rep)==set(PILOT+RANDOM15+BLOCKS)
    assert len(data)==len(PILOT+RANDOM15+BLOCKS)*275*3
    assert not data.duplicated(['policy','boar','rep','video']).any()
    assert not data.duplicated(['policy','boar','rep','pos']).any()
    assert (data.groupby(['boar','rep','pos']).video.nunique()==1).all()
    for k in ['field','track']:
        bal=61*(1 if k=='field' else data.n)-data['field' if k=='field' else 'reserved']
        cost=bal.groupby([data.policy,data.rep,data.boar]).cumsum()
        assert (cost>=0).all()
        np.testing.assert_array_equal(15*data[k+'_credit'],cost)
    # The three earlier permutation sets remain off limits for new validation.
    bags=[data[data.policy==MAIN]]
    for path in [OUT/'hold_预算账本.csv.gz',*[R14/f'test{i}_预算.csv.gz' for i in range(4)]]:
        past=pd.read_csv(path);bags.append(past[past.policy=='Delayed'][['boar','rep','pos','video']])
    all_orders=pd.concat(bags,ignore_index=True)
    for animal,q in all_orders.groupby('boar'):
        history=q.sort_values('pos').groupby('rep').video.agg(tuple)
        assert history.is_unique and len(history)==len(PILOT+NEW+FRESH+RANDOM15+BLOCKS)
    print('validated field and track budget checks',len(data),flush=True)
    return data
def scores(pack,ids,sh,new,d,j):
    obs,aux,v14,sig=bank_signals(pack,d,j,ids,sh)
    new_lost=interrupt(obs,aux,v14,pack[2],new)
    updated=revise(new_lost,obs,sig,OPT)
    no_rank=revise(interrupt(obs,aux,v14,pack[2],new,False),obs,sig,dict(taper=OPT['taper']))
    np.testing.assert_array_equal(updated>=obs['cut'],no_rank>=obs['cut'])
    np.testing.assert_array_equal(updated[obs['lost']],new_lost[obs['lost']])
    assert np.isfinite(updated).all()
    return v14,new_lost,updated,no_rank
def tags(tab):
    return tab[['group','rep','cohort','variant']]
def run():
    data=check_books()
    pack,ids,sh,ev=load15();r=pack[0];snew=extra15(r)
    index=r[['ID1','ID2','row','main','valid','length','y']]
    rows=[];parts=[];pr=[];moves=[];counts={};separate={}
    cohorts={'main':r.main.values,'valid':r.valid.values,'short':(r.valid&(r.length<61)).values}
    y=ev.y
    for tag,reps in [('dev',PILOT),*BATCHES]:
        a,b,c=[batch(n,tag) for n in (MAIN,LIMIT,WIDE)]
        for k,v in zip([MAIN,LIMIT,WIDE],[a,b,c]):
            np.testing.assert_array_equal(r.row,v['row'])
            np.testing.assert_array_equal(reps,v['rep'])
            assert (v['stop']<=r.length.values).all() and not v['lost'][:,r.main.values].any()
            np.testing.assert_array_equal(v['stop'].sum(1)+15*v['lost'].sum(1),v['reserved'].sum(1))
            bills=data[data.policy==k].groupby(['rep','boar'])[['field','reserved']].sum()
            for col in ('field','reserved'):
                np.testing.assert_array_equal(bills[col].unstack().loc[list(reps),list(BOARS)],v[col])
        for j,rep in enumerate(reps):
            group=order_group(rep)
            base,lost_only,fixed,_=scores(pack,ids,sh,snew,a,j)
            acquisition,extra,p,off=scores(pack,ids,sh,snew,b,j)
            wide=scores(pack,ids,sh,snew,c,j)[2]
            methods=[('v14',base,a),('lost_only',lost_only,a),('score_only',fixed,a),('policy_only',acquisition,b),
                     ('policy_lost',extra,b),('no_ranking',off,b),('v15',p,b),('wide',wide,c)]
            for name,s,d in methods:
                for cohort,mask in cohorts.items():
                    info=dict(group=group,rep=rep,cohort=cohort,variant=name)
                    v=ev.evaluate(s,d['stop'][j],cohort,info,parts)
                    rows.append(dict(**info,**v,Lost=d['lost'][j,mask].sum(),**budget(d,j)))
                    if rep in (-1,25000,25191,26063):
                        for i in range(5):
                            ix,_,_,truth,_=ev.groups[cohort,i]
                            assert abs(average_precision_score(truth,s[ix])-parts[i-5]['AP'])<1e-12
                            assert abs(f1_score(truth,s[ix]>=ev.c[ix])-parts[i-5]['F1'])<1e-12
            for variant,v in [('v15',p),('wide',wide)]:
                old=base>=ev.c;pred=v>=ev.c
                if (variant,group) not in counts:counts[variant,group]=np.zeros((len(y),2),int)
                counts[variant,group][:,0]+=(old!=y)&(pred==y)
                counts[variant,group][:,1]+=(old==y)&(pred!=y)
                for cohort,mask in cohorts.items():
                    prefix=dict(group=group,rep=rep,variant=variant,cohort=cohort)
                    moves.append(dict(**prefix,fn_fixed=(mask&y&~old&pred).sum(),fn_new=(mask&y&old&~pred).sum(),
                                  fp_fixed=(mask&~y&old&~pred).sum(),fp_new=(mask&~y&~old&pred).sum()))
                    for i,animal in enumerate(BOARS):
                        ix,_,_,target,_=ev.groups[cohort,i]
                        tp,before,after=matched(base[ix],v[ix],target,ev.c[ix])
                        pr.append(dict(**prefix,boar=animal,tp=tp,old_min_fp=before,new_min_fp=after))
        print(tag,len(rows),flush=True)
    raw=pd.DataFrame(rows);folds=pd.DataFrame(parts)
    put(raw,'逐顺序结果.csv.gz');put(folds,'逐猪逐顺序.csv.gz')
    put(pd.DataFrame(pr),'同召回率诊断.csv.gz');put(pd.DataFrame(moves),'错判转移.csv')
    cols=['AP','F1','FP','FN','Brier','MAE','Field','Reserved','Scored','Lost']
    avg=raw.groupby(['group','cohort','variant'],as_index=False,sort=False)[cols].mean()
    put(avg,'分项实验.csv')
    report=avg[avg.variant.isin(['v14','v15','wide'])]
    put(report,'主结果.csv')
    paired=[];differences=[];omit=[];impact=[]
    mean=folds.groupby(['group','cohort','variant','boar'],sort=False,as_index=False)[cols[:6]].mean()
    put(mean,'逐猪结果.csv')
    for (grp,cohort),block in raw.groupby(['group','cohort']):
        old=block[block.variant=='v14'].set_index('rep')
        individual=mean[(mean.group==grp)&(mean.cohort==cohort)]
        for variant in ('v15','wide','score_only','policy_only'):
            cand=block[block.variant==variant].set_index('rep')
            pig=individual[individual.variant==variant].set_index('boar')
            prior=individual[individual.variant=='v14'].set_index('boar')
            for col in cols:
                diff=(cand[col]-old[col]).values
                sign=1 if col in ('AP','F1') else -1
                paired.append(dict(group=grp,cohort=cohort,variant=variant,metric=col,n=len(diff),
                       difference=diff.mean(),minimum=diff.min(),maximum=diff.max(),better=(sign*diff>1e-10).sum(),
                       same=(np.abs(diff)<=1e-10).sum(),worse=(sign*diff< -1e-10).sum()))
                if col in ('AP','F1'):
                    delta=pig[col]-prior[col]
                    for animal in BOARS:
                        omit.append(dict(group=grp,cohort=cohort,variant=variant,metric=col,
                               animal=animal,change=delta[animal],excluding=delta.drop(animal).mean()))
            if variant in ('v15','wide'):
                fix,fail=counts[variant,grp].T
                mask=cohorts[cohort]&y&((fix+fail)>0)
                total=(fix[mask]-fail[mask]).sum()
                for t in np.flatnonzero(mask):
                    impact.append(dict(group=grp,variant=variant,cohort=cohort,row=r.row.values[t],animal=r.ID1.values[t],
                        net=fix[t]-fail[t],FN_diff=-total/len(old),without_row=(fix[t]-fail[t]-total)/len(old)))
    for (name,g),val in counts.items():
        m=r.valid.values&(val.sum(1)>0)
        tab=index.loc[m].copy();tab['variant']=name;tab['group']=g
        tab['fixed']=val[m,0];tab['introduced']=val[m,1];tab['net']=val[m,0]-val[m,1]
        differences.append(tab)
    put(pd.concat(differences),'逐轨错判.csv.gz');put(pd.DataFrame(omit),'逐猪剔除.csv')
    put(pd.DataFrame(impact).sort_values('net',ascending=False),'单条漏检影响.csv')
    put(pd.DataFrame(paired),'配对结果.csv')
    print(report[report.group.isin(['original','random192'])].round(6).to_string(index=False))
if __name__=='__main__':run()