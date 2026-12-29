import sys,os
from pathlib import Path
for name in ['MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[name]='1'
HERE=Path(__file__).resolve().parent
R19=HERE.parent;ROOT=R19.parent;R20=R19/'20_顺序优化';OUTPUT=HERE/'结果';WEIGHT=HERE/'权重'
sys.path.insert(0,str(R20))
import numpy as np,pandas as pd
def save21(df,filename):df.to_csv(OUTPUT/filename,encoding='utf-8-sig',index=False,float_format='%.15g')
def orig21():return pd.read_csv(R20/'结果/原序逐轨.csv.gz')
def dev20():
    with np.load(R20/'调度/check_gate_demand6.npz') as f:return dict(f)
