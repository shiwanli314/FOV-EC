"""Version 16: keep earlier studies read-only. Model development and evaluation live here."""
from pathlib import Path
import os,sys
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'15_稳健优化'))
from locked15 import *
from live15 import System15
from assess15 import scores as version15
from run import packet_source,reader
from pixel import pixel,apply_pixel,fit_pixel
from scipy.special import ndtr
D16=BASE/'结果';C16=BASE/'缓存';M16=BASE/'权重'
for t in (D16,C16,M16):t.mkdir(exist_ok=True,parents=True)
def export(x,name):x.to_csv(D16/name,index=False,encoding='utf-8-sig',float_format='%.14g')
def manifest():
    paths=sorted(f for f in BASE.parent.rglob('*') if f.is_file() and BASE not in f.parents and '__pycache__' not in f.parts and not f.name.startswith('~$'))
    files=[]
    for f in paths:
        with f.open('rb') as h:digest=hashlib.file_digest(h,'sha256').hexdigest()
        files.append(dict(path=str(f.relative_to(BASE.parent)),bytes=f.stat().st_size,sha256=digest))
    cur=pd.DataFrame(files);path=D16/'上游文件校验.csv'
    if not path.is_file():export(cur,path.name)
    pd.testing.assert_frame_equal(cur,pd.read_csv(path))
    print('verified',len(cur),'upstream files',flush=True)
def pack16():
    pack,ids,sh,ev=load15()
    return pack,ids,sh,ev,extra15(pack[0])
def base_results(bank,d,j):
    pack,ids,sh,ev,short=bank
    o,a,v14,sig=bank_signals(pack,d,j,ids,sh)
    p=revise(interrupt(o,a,v14,pack[2],short),o,sig,OPT)
    return o,a,p
def v15data():return saved(LIMIT,'finaldev')
if __name__=='__main__':manifest()