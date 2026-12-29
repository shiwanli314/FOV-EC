"""在 LatentTree 五窗分数上适配 CALIMERA 的决策部分。只读研究包。
文献：Bilski & Jastrzębska (2023), doi:10.1016/j.ipm.2023.103465
参考作者仓库 JakubBilski/CALIMERA 的 calimera.py，blob 3f499b29b858ccd168e8638bdba91256b3a54255。
本脚本为独立实现。仅借鉴校准误差、等待惩罚和逆序核岭回归，未复现原论文端到端分类器。
依赖 numpy scipy pandas scikit-learn threadpoolctl。不要用 python -O。
"""
import argparse
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from sklearn.metrics import average_precision_score, f1_score
from threadpoolctl import threadpool_limits

bundle = Path(__file__).resolve().parent/'cache/offline.zip'
ws = np.array([31, 46, 61, 76, 91])
delays = np.r_[0., np.logspace(-6, 1, 85)]
budget = 61
assert (np.diff(ws)==15).all() and (budget-ws[0])%15==0

def rbf(x,z):
    a = np.subtract.outer(x,z)
    np.square(a,out=a)
    np.negative(a,out=a)
    return np.exp(a,out=a)

def learn_rules(train_logits, threshold):
    # 每次调用仅有外层训练猪的分数与该折原阈值。两种成本共享核分解。
    p = expit(train_logits)
    cost0 = np.minimum(p,1-p)
    cost1 = np.minimum((1-threshold)*p,threshold*(1-p))
    loss = np.stack([cost0,cost1],axis=2)
    def total(t):
        return (loss[t,:,:,None]+ws[t]/ws[-1]*delays).reshape(len(p[t]),-1)
    next_cost = total(len(ws)-1)
    coeffs = {}
    train_steps = np.full(next_cost.shape,len(ws)-1,dtype=int)
    for t in reversed(range(len(ws)-1)):
        z = train_logits[t]
        current_cost = total(t)
        diff = next_cost-current_cost
        # 1 维 logit 的高斯核。KRR 默认正则强度为 1，无截距。
        K = rbf(z,z)
        K.flat[::len(z)+1] += 1.0
        fac = cho_factor(K.T,lower=True,overwrite_a=True,check_finite=False)
        alpha = cho_solve(fac,diff,check_finite=False)
        del fac,K
        # (K+I)alpha=diff，因此训练样本的拟合值为 diff-alpha。
        fitted = diff-alpha
        assert np.allclose(rbf(z[:20],z)@alpha,fitted[:20],rtol=1e-7,atol=1e-8)
        coeffs[t] = alpha
        wait = fitted<0
        next_cost = np.where(wait,next_cost,current_cost)
        train_steps[~wait] = t
    avg = ws[train_steps].mean(axis=0).reshape(2,-1)
    # 对每种错误代价，按训练侧最接近每轨61点选择等待惩罚。不按测试成绩选参。
    chosen = np.argmin(np.abs(avg-budget),axis=1)
    return coeffs,avg,chosen

def follow(test_z,train_z,coeffs,j,force):
    n = test_z.shape[1]
    active = np.arange(n)
    lengths = np.zeros(n,int)
    remaining = n*((budget-ws[0])//15)
    for t in range(len(ws)-1):
        if not len(active):
            break
        value = rbf(test_z[t,active],train_z[t])@coeffs[t][:,j]
        if not force:
            active = active[value<0]
        else:
            # 仅本研究的同预算适配。保证目前保留者能刚好花完余下延长次数。
            # 每条保留轨迹本次消耗一次，至多还能消耗 R 次（含本次）。
            R = len(ws)-1-t
            lo = (remaining+R-1)//R
            hi = min(remaining,len(active))
            assert lo<=hi
            k = int(np.clip(np.sum(value<0),lo,hi))
            active = active[np.argsort(value,kind='stable')[:k]]
            remaining -= k
        lengths[active]=t+1
    if force:
        assert remaining==0 and ws[lengths].sum()==budget*n
    return lengths

def main():
    if not __debug__:
        raise RuntimeError("请启用断言")
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('offline'))
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)

    details,grid,output = [], [], {}
    def init_method(name):
        output[name+'_分数'] = np.full(len(y),np.nan)
        output[name+'_停止点'] = np.zeros(len(y),int)

    with ZipFile(bundle) as zf, threadpool_limits(limits=4):
        def load(path):
            return np.load(BytesIO(zf.read('Boar_LOBO_Study/'+path)), allow_pickle=False)
        sample=load('common.npz')
        y,g,animals,video=[sample[k] for k in ['y','g','animals','video']]
        assert len(y)==6054 and y.sum()==898 and len(animals)==5
        output.update(源行=sample['row'],猪=animals[g],视频=video,规则阳性=y)

        def metrics(label,idx,p,lens,cut,i,penalty=None,train_avg=None):
            true = y[idx]
            decision = p>=cut
            video_cost = pd.Series(lens).groupby(video[idx]).max()
            assert np.isfinite(p).all() and np.isin(lens,ws).all()
            row = dict(方法=label,留出猪=animals[i],轨迹数=int(idx.sum()),阳性数=int(true.sum()),
                       阈值=cut,训练侧等待惩罚=penalty,训练侧自由停止平均点数=train_avg,平均轨迹点数=lens.mean(),
                       总轨迹点数=lens.sum(),视频数=len(video_cost),各视频最长点数之和=int(video_cost.sum()),
                       AP=average_precision_score(true,p),F1=f1_score(true,decision),
                       误报=int((decision&(true==0)).sum()),漏检=int((~decision&(true==1)).sum()))
            details.append(row)
            output[label+'_分数'][idx]=p
            output[label+'_停止点'][idx]=lens

        fixed=load('v4/tables/all/predictions.npz')
        raw1=np.array([load(f'v4/latent/L4Mix_{w}.npy')[:5] for w in ws],dtype=float)
        raw2=np.array([load(f'v3/core/NaturalHGB_{w}.npy')[:5] for w in ws],dtype=float)
        score=np.stack([fixed[f'LatentTree_fixed{w}'][0] for w in ws])
        for key in ['fixed61','fixed91','PathFlat_raw','PathFlat','Simple31']:
            init_method(key)
        modes = ['对称代价','q10代价']
        for mode in modes:
            for budget_mode in ['自由停止','等预算']:
                init_method('CALIMERA适配_'+mode+'_'+budget_mode)
        for i,animal in enumerate(animals):
            test = g==i
            train = ~test
            params=load(f'v4/predictor/LatentTree_{i}.npz')
            assert list(params['terms'])==['L4Mix','NaturalHGB']
            co=np.stack([params['head'+str(w)] for w in ws])
            z=co[:,0,None]*raw1[:,i]+co[:,1,None]*raw2[:,i]+co[:,2,None]
            cut=float(params['cut'].item())
            assert np.allclose(expit(z[:,test]),score[:,test],rtol=0,atol=1e-10)
            assert np.isclose(np.quantile(expit(z[2,train&(y==1)]),.1),cut,atol=1e-9,rtol=0)
            # 先冻结惩罚和等待回归，再对留出轨迹做逐窗决定。
            coeffs,avg,selected=learn_rules(z[:,train],cut)
            for k,mode in enumerate(modes):
                j=selected[k]
                for index,rate in enumerate(delays):
                    grid.append(dict(留出猪=animal,代价=mode,等待惩罚=rate,训练侧平均点数=avg[k,index],采用=index==j))
                for force in [False,True]:
                    seq=follow(z[:,test],z[:,train],coeffs,k*len(delays)+j,force)
                    prob=expit(z[:,test][seq,np.arange(test.sum())])
                    label='CALIMERA适配_'+mode+('_等预算' if force else '_自由停止')
                    metrics(label,test,prob,ws[seq],cut,i,delays[j],avg[k,j])
            for key in ['fixed61','fixed91','PathFlat_raw','PathFlat']:
                prob,lens=fixed['LatentTree_'+key][:,test]
                assert lens.sum()==(91 if key=='fixed91' else budget)*test.sum()
                if key=='PathFlat_raw':
                    assert np.allclose(prob,score[:,test][(lens.astype(int)-31)//15,np.arange(test.sum())])
                metrics(key,test,prob,lens.astype(int),cut,i)
            order=np.argsort(-score[0,test],kind='stable')
            seq=np.zeros(len(order),dtype=int)
            seq[order[:len(order)//2]]=4
            if len(order)%2:
                seq[order[len(order)//2]]=2
            metrics('Simple31',test,score[:,test][seq,np.arange(test.sum())],ws[seq],cut,i)
            print('完成',animal,flush=True)
    fold=pd.DataFrame(details)
    summary=fold.groupby('方法',sort=False).agg(逐猪AP=('AP','mean'),逐猪F1=('F1','mean'),总误报=('误报','sum'),总漏检=('漏检','sum'),
                                          轨迹总点数=('总轨迹点数','sum'),轨迹数=('轨迹数','sum'),视频点数合计=('各视频最长点数之和','sum'),
                                          视频数=('视频数','sum'))
    summary['合并每轨点数']=summary.轨迹总点数/summary.轨迹数
    summary['每视频最长点数均值']=summary.视频点数合计/summary.视频数
    for label in summary.index:
        assert np.isfinite(output[label+'_分数']).all()
        if '自由停止' not in label and label!='fixed91':
            assert summary.loc[label,'轨迹总点数']==369294
    for label,val in [('fixed61',.84940440),('PathFlat',.92365265),('PathFlat_raw',.92345415),('Simple31',.91833435)]:
        assert abs(summary.loc[label,'逐猪AP']-val)<1e-7
    print(summary.round(6).to_string())
    for name,df in [('停看策略汇总',summary.reset_index()),('逐猪结果',fold),('训练侧等待成本',pd.DataFrame(grid))]:
        df.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.10g')
    pd.DataFrame(output).to_csv(out/'逐轨评分.csv.gz',index=False,encoding='utf-8-sig',compression='gzip',float_format='%.16g')


if __name__=='__main__':
    main()
