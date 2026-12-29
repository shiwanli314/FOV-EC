"""Round 19 research directory. All previous files remain immutable."""
import sys,os,hashlib
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
HERE19=Path(__file__).resolve().parent
P18=HERE19.parent/'18_扩展版再优化'
OUT19=HERE19/'结果';CACHE19=HERE19/'缓存';WEIGHT19=HERE19/'权重'
for d in [OUT19,CACHE19,WEIGHT19]:d.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(P18))
import numpy as np,pandas as pd
def write19(table,path):table.to_csv(OUT19/path,index=False,encoding='utf-8-sig',float_format='%.15g')
def snapshot19():
    p=OUT19/'上游文件校验.csv';rows=[]
    for f in sorted(HERE19.parent.rglob('*')):
        if not f.is_file() or HERE19 in f.parents or '__pycache__' in f.parts or f.name.startswith('~$'):continue
        with f.open('rb') as g:h=hashlib.file_digest(g,'sha256').hexdigest()
        rows.append((str(f.relative_to(HERE19.parent)),f.stat().st_size,h))
    df=pd.DataFrame(rows,columns=['path','size','sha256'])
    if not p.exists():write19(df,p.name)
    pd.testing.assert_frame_equal(pd.read_csv(p),df)
    print('verified',len(df),'previous files',flush=True)
if __name__=='__main__':snapshot19()
