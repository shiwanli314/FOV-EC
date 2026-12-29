"""Regenerate the paired external classifier results from the raw study files."""
from pathlib import Path
import subprocess,sys,tempfile,os

def run():
    base=Path(__file__).resolve().parent
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='3',PYTHONUTF8='1')
    def call(name,*args):
        subprocess.run([sys.executable,'-B','-X','utf8',str(base/name),*map(str,args)],check=True,env=env,cwd=base)
    with tempfile.TemporaryDirectory(prefix='paired_t3_') as work:
        env['NUMBA_CACHE_DIR']=str(Path(work)/'numba')
        call('cohort.py',Path(work)/'all.npz')
        for key in ('lr','svm','et','xgb','cat','mini','hydra','mrh','lstm','inception'):
            jobs=3 if key in ('mini','hydra','mrh','svm') else 4 if key in ('lstm','inception') else 5
            call('benchmark.py',key,'--work',work,'--jobs',jobs)
    call('table3.py')
    call('table3.py','--check')
if __name__=='__main__':run()
