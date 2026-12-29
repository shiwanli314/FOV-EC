"""Local R17 research. Prior runs and publication files are immutable."""
import os,sys,hashlib
from pathlib import Path
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
HERE17=Path(__file__).resolve().parent
ROOT17=HERE17.parent;SRC16=ROOT17/'16_进阶优化'
PAPER17=ROOT17/'00_论文正式版'
RES=HERE17/'结果';CACHE17=HERE17/'缓存';WGT=HERE17/'权重'
for f in (RES,CACHE17,WGT):f.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(PAPER17/'代码'),str(SRC16)]
import pandas as pd
import numpy as np
from time import perf_counter
def export17(df,name):df.to_csv(RES/name,index=False,encoding='utf-8-sig',float_format='%.15g')
def snapshot17():
    out=[]
    for p in sorted(ROOT17.rglob('*')):
        if not p.is_file() or HERE17 in p.parents or '__pycache__' in p.parts or p.name.startswith('~$'):continue
        with p.open('rb') as r:hash0=hashlib.file_digest(r,'sha256').hexdigest()
        out.append(dict(path=str(p.relative_to(ROOT17)),size=p.stat().st_size,sha256=hash0))
    table=pd.DataFrame(out)
    target=RES/'上游文件校验.csv'
    if not target.exists():export17(table,target.name)
    pd.testing.assert_frame_equal(pd.read_csv(target),table)
    print('unchanged',len(table),flush=True)
def errors():
    x=pd.read_csv(PAPER17/'结果'/'逐轨判读.csv.gz');x=x[x.valid].copy()
    y=pd.read_csv(ROOT17/'03_实验结果'/'明细'/'linkage'/'linkage.csv').iloc[x.row.values-1]
    x['FP']=x.classes&~x.y;x['FN']=~x.classes&x.y
    for k,v in zip(['VCL','ALH','LIN','WOB'],[y.VCL<=97,y.ALH<=3.5,y.LIN>=.32,y.WOB>=.71]):x[k]=v.values&x.FP
    names=['y','FP','FN','VCL','ALH','LIN','WOB']
    z=x.groupby(['lost','stop'])
    export17(z[names].sum().assign(N=z.size()).reset_index(),'基线错误分布.csv')
if __name__=='__main__':snapshot17();errors()
