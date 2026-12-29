from pathlib import Path
import os,sys
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
P=Path(__file__).resolve().parent
R19=P.parent
ROOT=R19.parent
OUT=P/'结果'
WEIGHTS=P/'权重'
sys.path.insert(0,str(R19))
import numpy as np,pandas as pd
def save(t,name):t.to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.15g')
def original():return pd.read_csv(R19/'结果/v19_原序逐轨.csv.gz')
