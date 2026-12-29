from pilot19 import *
def options():
    ret={'old':{}}
    for n in ['close','bound','uncertain','early','short','down','early_stop','confirm','context']:
        for m in [.15,.3,.6]:ret[f'{n}_{m}']={n:m}
    for n in ['close','uncertain','bound','early','short','down','context']:
        for m in [.15,.3,.5]:
            for s in ['passing','hold','support','early_stop']:
                ret[f'{n}_{m}_{s}']={n:m,s:.30}
    return ret
def candidate(name):
    if name in [MAIN18,'spare0','m2r1']:return load18(name)
    with np.load(HERE19/'调度'/f'dev_{name}.npz') as f:return dict(f)
def screening(b,name):
    d=candidate(name);rows=[]
    for j in [0,1,2,3,4,5]:
        o=b.features(d,j);f=signals19(o)
        g={'context':.55,'core':.35,'trend':.15}
        for k,mod in options().items():
            s=refine(o,f,mod,g if k!='old' else None)
            rows.append(dict(rep=int(d['rep'][j]),name=k,**check(b,o,s)))
    out=pd.DataFrame(rows);write19(out,f'{name}_校准开发.csv')
    h=out[out.rep==-1].set_index('name');u=out[out.rep>=0].groupby('name').mean()
    tab=h.join(u,rsuffix='_r')
    print(name,tab[(tab.valid_FN<=107)&(tab.valid_FN_r<=116)].nlargest(6,'valid_F1')[['main_AP','main_F1','main_FP','main_FN','valid_AP','valid_F1','valid_FP','valid_FN','valid_AP_r','valid_F1_r','valid_FP_r','valid_FN_r']].round(5).to_string(),flush=True)
if __name__=='__main__':
    b=Research()
    for name in sys.argv[1:]:screening(b,name)