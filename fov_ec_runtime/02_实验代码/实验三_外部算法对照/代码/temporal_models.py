"""Time-series classifiers with the same 40 visible descriptors as the tabular models.

The fixed HYDRA transform is pointwise. MiniROCKET biases are fitted anew
using only the fitting pigs in each split. Neither algorithm uses a label
or a post-stop position as a channel.
"""
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from cohort import SEED

def setup(key,series,work,jobs):
    if key=='mini':return series
    import torch
    from hydra_features import DIM,transform
    torch.set_num_threads(jobs)
    dst=np.lib.format.open_memmap(work/'hydra.npy',mode='w+',shape=(len(series),DIM),dtype='float32')
    for j in range(0,len(series),1024):
        dst[j:j+1024]=transform(series[j:j+1024])
    dst.flush()
    print('HYDRA features',dst.shape,flush=True)
    return dst

def predict(key,series,x,train,test,y,w,jobs):
    base=StandardScaler().fit(x[train],sample_weight=w)
    if key=='mini':
        from aeon.transformations.collection.convolution_based import MiniRocket
        m=MiniRocket(n_kernels=1008,n_jobs=jobs,random_state=SEED)
        m.fit(series[train])
        def extract(idx):
            return np.asarray(m.transform(series[idx]),dtype=np.float32)
        def standardize(t):
            return scaler.transform(t)
    else:
        from hydra_features import fit_scale,apply_scale
        def extract(idx):return series[idx]
        def standardize(t):return apply_scale(t,scaler)
    z=extract(train)
    assert z.shape==(len(train),1008 if key=='mini' else 1152)
    if key=='mini':scaler=StandardScaler().fit(z)
    else:scaler=fit_scale(z)
    # Solve a weighted binary ridge classifier on {-1,1} in blocks, with a free intercept.
    def matrix(a,idx):
        return np.column_stack((np.ones(len(a)),base.transform(x[idx]),standardize(a)))
    n=1+x.shape[1]+z.shape[1]
    gram=np.eye(n)*100.
    gram[0,0]=0.
    rhs=np.zeros(n)
    with threadpool_limits(limits=jobs,user_api='blas'):
        for j in range(0,len(train),2048):
            s=slice(j,j+2048)
            r=np.sqrt(w[s])
            part=matrix(z[s],train[s])*r[:,None]
            gram+=part.T@part
            rhs+=part.T@((2*y[s]-1)*r)
        coef=np.linalg.solve(gram,rhs)
        return np.concatenate([matrix(extract(idx),idx)@coef for idx in np.array_split(test,max(1,(len(test)+2047)//2048))])
