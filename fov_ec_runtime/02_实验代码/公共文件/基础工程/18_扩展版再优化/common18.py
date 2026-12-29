"""Round 18 research directory. All previous files remain immutable."""
import sys,os,hashlib
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
HOME=Path(__file__).resolve().parent
P17=HOME.parent/'17_扩展版深度优化'
OUTPUT=HOME/'结果';CACHE18=HOME/'缓存';WEIGHT=HOME/'权重'
for d in [OUTPUT,CACHE18,WEIGHT]:d.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(P17))
import numpy as np,pandas as pd
def write18(table,path):table.to_csv(OUTPUT/path,index=False,encoding='utf-8-sig',float_format='%.15g')
def snapshot():
    p=OUTPUT/'上游文件校验.csv';rows=[]
    for f in sorted(HOME.parent.rglob('*')):
        if not f.is_file() or HOME in f.parents or '__pycache__' in f.parts or f.name.startswith('~$'):continue
        with f.open('rb') as g:h=hashlib.file_digest(g,'sha256').hexdigest()
        rows.append((str(f.relative_to(HOME.parent)),f.stat().st_size,h))
    df=pd.DataFrame(rows,columns=['path','size','sha256'])
    if not p.exists():write18(df,p.name)
    pd.testing.assert_frame_equal(pd.read_csv(p),df)
    print('verified',len(df),'previous files',flush=True)
if __name__=='__main__':snapshot()
