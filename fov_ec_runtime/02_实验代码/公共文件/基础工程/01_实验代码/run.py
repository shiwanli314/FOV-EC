"""Study-fold replay from the two source files. Run via 复现.py."""
from pathlib import Path
import os, sys, argparse, json, hashlib

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
def data(raw):
    # Rebuild enrollment from both unmodified source tables. Verify checksums before grouping.
    p=raw/'Saul_traj.txt';m=raw/'Saul_Motility_Results.txt'
    for f,h in [(p,'1f9dc1dd1c46caaf5eaf2da871d366bf45124791b29ef04a82af9bf39d5fd33a'),(m,'4b8a4b02a83049099f06f331c4e836aa584473edb2ff414fe5c508018858bbeb')]:
        if hashlib.sha256(f.read_bytes()).hexdigest()!=h:raise ValueError('Source mismatch: '+str(f))
    M=pd.read_csv(m);K=['ID1','ID2','ID3','ID4','track'];P=pd.read_csv(p,header=None,names=K+['x','y'])
    S=np.flatnonzero(P[K].ne(P[K].shift()).any(axis=1));L=np.diff(np.r_[S,len(P)])
    keys=P.iloc[S][K].reset_index(drop=True)
    assert keys[K[:-1]].equals(M[K[:-1]]) and not keys.duplicated().any()
    co=np.ascontiguousarray(P[['x','y']].values,dtype='<f8')
    hashes=pd.Series([hashlib.sha256(co[s:s+n].tobytes()).hexdigest() for s,n in zip(S,L)])
    aux=M[['ALH','VCL','LIN','WOB']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
    keep=(np.isfinite(aux).all(1)&(aux[:,2:]>=0).all(1)&(aux[:,2:]<=1).all(1)&~hashes.duplicated(keep=False).values)
    use=L>=31
    xy=np.full((use.sum(),91,2),np.nan)
    for j,(s,n) in enumerate(zip(S[use],L[use])):xy[j,:min(n,91)]=co[s:s+min(n,91)]
    al,v,l,w=aux[use].T
    df=M.loc[use,K[:-1]].copy()
    df['row']=np.flatnonzero(use)+1
    df['valid']=keep[use]
    df['main']=keep[use]&(L[use]==119)
    df['y']=(al>3.5)&(v>97)&(l<.32)&(w<.71)
    df['length']=L[use]
    assert (len(df),df.valid.sum(),df.main.sum())==(20121,19991,6054)
    return xy,df.reset_index(drop=True)
def packet_source(x):
    # Build the tracker output in advance. The controller only obtains a frame when requested.
    have=np.isfinite(x[:,:,0])
    return [{int(i):x[i,t] for i in np.flatnonzero(have[:,t])} for t in range(91)]
def reader(packets):
    it=iter(packets);return lambda:next(it,None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=['demo','replay','benchmark'])
    parser.add_argument('--raw',type=Path)
    parser.add_argument('--out',type=Path,default=Path('outputs'))
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if not __debug__ or args.repeats<1:
        parser.error('Retain assertions and set a positive repeat count.')
    from enhanced.pipeline import full_run, verify_weights
    folder=Path(__file__).resolve().parent
    for name,digest in json.loads((folder/'engine_hashes.json').read_text()).items():
        if hashlib.sha256((folder/'engine'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Engine checksum mismatch: '+name)
    if args.task=='demo':
        from enhanced.delayed import demo
        verify_weights()
        demo()
    else:
        if args.raw is None:
            parser.error('Provide --raw.')
        full_run(args.raw,args.out,args.repeats,timing=args.task=='benchmark')


if __name__=='__main__':
    sys.modules.setdefault('run',sys.modules[__name__])
    main()
