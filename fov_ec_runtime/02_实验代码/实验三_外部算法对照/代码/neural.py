"""Prespecified prefix classifiers. No held-out data for scaling or epoch selection.

LSTM: Hochreiter & Schmidhuber (1997), doi:10.1162/neco.1997.9.8.1735.
InceptionTime: Fawaz et al. (2020), doi:10.1007/s10618-020-00710-y.
Input adaptation: 6 motion channels x 64 relative positions, plus the
same standardized 40 visible descriptors as the other classifiers.
"""
import os,time,math,hashlib
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from cohort import SEED

class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn=nn.LSTM(6,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32*3+40,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1))
    def forward(self,z,x):
        t,_=self.rnn(z.transpose(1,2).contiguous())
        return self.head(torch.cat([t[:,-1],t.mean(1),t.amax(1),x],dim=1)).ravel()

def setup(key,series,work,jobs):
    torch.set_num_threads(jobs)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    with np.load(work/'all.npz') as z:owner=z['owner']
    device='cuda' if key=='inception' and torch.cuda.is_available() else 'cpu'
    print('Training',key,device,torch.__version__,jobs,flush=True)
    return series,owner,device,work

def cycle_indices(owner,train,rng,epochs):
    # At every epoch each training trajectory is represented once.
    # Randomly permute its admissible prefixes, then traverse them cyclically.
    ids=owner[train]
    order=np.lexsort((rng.random(len(ids)),ids))
    counts=np.unique(ids,return_counts=True)[1]
    offsets=np.cumsum(counts)-counts
    assert np.max(counts)<=6 and epochs>=6
    for epoch in range(epochs):
        loc=order[offsets+(epoch%counts)]
        yield rng.permutation(loc)

def arrays(series,x,train,test,w,device):
    # Visible values and statistics from the fitting partition only.
    ss=StandardScaler().fit(x[train],sample_weight=w)
    a=series[train]
    m=np.average(a.mean(2,dtype='d'),axis=0,weights=w)
    var=np.average(np.square(a).mean(2,dtype='d'),axis=0,weights=w)-m*m
    mu=m.astype('f')[None,:,None];std=np.sqrt(var.clip(min=1e-8)).astype('f')[None,:,None]
    def tx(raw,idx):
        return (torch.as_tensor((raw-mu)/std,device=device),
                torch.as_tensor(ss.transform(x[idx]).astype('f'),device=device))
    return tx(a,train),tx(series[test],test)

def train_cuda(model,dataset,target,plan,batch,rate,bf16,member,epochs):
    """Capture the fixed-size step only. Partial batches keep their actual size."""
    lr=torch.tensor(rate,dtype=torch.float32,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4,fused=True,capturable=True)
    model.train()
    current=torch.empty(batch,device='cuda',dtype=torch.long)
    graph=None
    use_graph=os.environ.get('BOAR_CAPTURE','1')=='1'
    def step(ids):
        opt.zero_grad(set_to_none=False)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16,cache_enabled=False):
            logits=model(dataset[0].index_select(0,ids),dataset[1].index_select(0,ids))
            loss=F.binary_cross_entropy_with_logits(logits,target.index_select(0,ids))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.)
        opt.step()
        return loss.detach()
    begin=time.perf_counter()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for epoch,loc in enumerate(plan):
            lr.fill_(rate*(.05+.475*(1+math.cos(math.pi*epoch/epochs))))
            order=torch.as_tensor(loc,device='cuda',dtype=torch.long)
            for ids in order.split(batch):
                if not use_graph or epoch==0 or len(ids)!=batch:
                    loss=step(ids)
                    continue
                current.copy_(ids)
                if graph is None:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):
                        captured=step(current)
                graph.replay()
                loss=captured
            if epoch in (0,epochs-1):
                assert torch.isfinite(loss).item()
                print('inception',member+1,'epoch',epoch+1,'elapsed',round(time.perf_counter()-begin,1),flush=True)
    torch.cuda.current_stream().wait_stream(stream)

def predict(key,cache,x,train,test,y,w,jobs):
    series,owner,device,work=cache
    dataset,query=arrays(series,x,train,test,w,device)
    target=torch.as_tensor(y,dtype=torch.float32,device=device)
    probs=[]
    if key=='lstm':
        constructor,epochs,batch,rate,members=Recurrent,24,256,.003,1
    else:
        from inception_net import InceptionTime, CONFIG
        constructor=InceptionTime
        epochs,batch,rate,members=CONFIG
        # Keep completed members on scratch disk so a long run can resume.
        h=hashlib.sha256((device+torch.__version__+str(SEED)).encode())
        for path in [Path(__file__),Path(__file__).with_name('inception_net.py')]:
            h.update(path.read_bytes())
        for part in (train,test,owner[train],x[train],x[test],series[train],series[test],y,w):
            h.update(np.ascontiguousarray(part))
        run=h.hexdigest()
    for member in range(members):
        if members>1:
            dest=work/f'inception_{run}_{member}.npy'
            if dest.exists():
                p=np.load(dest,allow_pickle=False)
                assert p.shape==(len(test),) and np.isfinite(p).all()
                probs.append(p)
                continue
        torch.manual_seed(SEED+member)
        rng=np.random.default_rng(SEED+member)
        model=constructor().to(device)
        bf16=device=='cuda' and torch.cuda.is_bf16_supported()
        if device=='cuda':
            model.to(memory_format=torch.channels_last)
            train_cuda(model,dataset,target,cycle_indices(owner,train,rng,epochs),batch,rate,bf16,member,epochs)
            model.eval()
            with torch.inference_mode():
                z,v=query
                pred=torch.cat([model(z[i:i+batch],v[i:i+batch]).sigmoid() for i in range(0,len(v),batch)])
                probs.append(pred.cpu().numpy().astype(float))
            np.save(dest,probs[-1])
            del model
            continue
        opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=1e-4)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=rate*.05)
        begin=time.perf_counter()
        for epoch,loc in enumerate(cycle_indices(owner,train,rng,epochs),1):
            model.train()
            ids=torch.as_tensor(loc,device=device,dtype=torch.long)
            for sub in ids.split(batch):
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device,dtype=torch.bfloat16,enabled=bf16):
                    score=model(dataset[0].index_select(0,sub),dataset[1].index_select(0,sub))
                    loss=F.binary_cross_entropy_with_logits(score,target.index_select(0,sub))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.)
                opt.step()
            schedule.step()
            if epoch in (1,epochs):
                assert torch.isfinite(loss).item()
                print(key,member+1,'epoch',epoch,'elapsed',round(time.perf_counter()-begin,1),flush=True)
        model.eval()
        with torch.inference_mode():
            z,v=query
            pred=torch.cat([model(z[i:i+batch],v[i:i+batch]).sigmoid() for i in range(0,len(v),batch)])
            probs.append(pred.cpu().numpy().astype(float))
        del model,opt,schedule
        if members>1:np.save(dest,probs[-1])
    if members>1:return np.stack(probs,axis=1)
    return probs[0]
