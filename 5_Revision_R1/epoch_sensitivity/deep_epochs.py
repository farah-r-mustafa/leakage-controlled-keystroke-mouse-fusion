"""Epoch-budget sensitivity for the UEBA CNN+BiLSTM (re-implementation of Stage 3C).
Training part only; validation and test are never used for fitting or stopping.
Test scores are recorded at fixed epochs (8, 15, 30) only to report sensitivity."""
import numpy as np, torch, torch.nn as nn, sys, json, time
from sklearn.metrics import roc_curve
torch.set_num_threads(2)
# Usage: python deep_epochs.py <cohort: keyboard|multimodal_any> <seed> <path/to/stage2c/sequences/>
coh=sys.argv[1]; seed=int(sys.argv[2]) if len(sys.argv)>2 else 31082026
D=sys.argv[3] if len(sys.argv)>3 else 'sequences/'
if not D.endswith('/'): D+='/'
EPOCHS=30; SNAP=[8,15,30]
def load(s):
    d=np.load(D+f'{coh}_{s}.npz')
    if coh=='keyboard': return dict(kx=d['X'],km=d['mask'].astype(np.float32)),d['y_user']
    return dict(kx=d['keyboard_X'],km=d['keyboard_mask'].astype(np.float32),mx=d['mouse_X'],mm=d['mouse_mask'].astype(np.float32),mod=d['modality_mask'].astype(np.float32)),d['y_user']
Xtr,ytr=load('train'); Xte,yte=load('test')
class Branch(nn.Module):
    def __init__(s,f):
        super().__init__(); s.c=nn.Sequential(nn.Conv1d(f,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,32,3,padding=1),nn.ReLU()); s.l=nn.LSTM(32,24,batch_first=True,bidirectional=True)
    def forward(s,x,m):
        h=s.c(x.transpose(1,2)).transpose(1,2); o,_=s.l(h); m=m.unsqueeze(-1)
        mean=(o*m).sum(1)/m.sum(1).clamp(min=1); mx=(o.masked_fill(m==0,-1e9)).max(1).values; mx=torch.where(m.sum(1)>0,mx,torch.zeros_like(mx))
        return torch.cat([mean,mx],1)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.k=Branch(14); d=96
        if coh!='keyboard': s.m=Branch(25); d=96+96+2
        s.h=nn.Sequential(nn.Linear(d,32),nn.ReLU(),nn.Dropout(0.15),nn.Linear(32,1))
    def forward(s,b):
        z=s.k(b['kx'],b['km'])
        if coh!='keyboard': z=torch.cat([z*b['mod'][:,:1],s.m(b['mx'],b['mm'])*b['mod'][:,1:],b['mod']],1)
        return s.h(z).squeeze(1)
def T(X,idx): return {k:torch.from_numpy(v[idx]) for k,v in X.items()}
def score(m,X):
    m.eval(); out=[]
    with torch.no_grad():
        n=len(next(iter(X.values())))
        for i in range(0,n,1024): out.append(m(T(X,np.arange(i,min(n,i+1024)))).numpy())
    m.train(); return np.concatenate(out)
def eer(y,s):
    f,t,_=roc_curve(y,s); fn=1-t; i=np.nanargmin(np.abs(fn-f)); return (f[i]+fn[i])/2
users=np.unique(ytr); res={e:[] for e in SNAP}; losses={e:[] for e in range(1,EPOCHS+1)}
t0=time.time()
for u in users:
    rng=np.random.default_rng(seed+int(u)); torch.manual_seed(seed+int(u))
    g=np.where(ytr==u)[0]; others=[o for o in users if o!=u]; pool=[rng.permutation(np.where(ytr==o)[0]) for o in others]
    sel=[]; i=0
    while len(sel)<len(g) and any(i<len(p) for p in pool):
        for p in pool:
            if i<len(p) and len(sel)<len(g): sel.append(p[i])
        i+=1
    idx=np.r_[g,np.array(sel)]; y=np.r_[np.ones(len(g)),np.zeros(len(sel))].astype(np.float32)
    m=Net(); opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=1e-4); lf=nn.BCEWithLogitsLoss()
    for ep in range(1,EPOCHS+1):
        perm=rng.permutation(len(idx)); tot=0
        for b in range(0,len(perm),128):
            j=perm[b:b+128]; bt=T(Xtr,idx[j]); yt=torch.from_numpy(y[j])
            opt.zero_grad(); l=lf(m(bt),yt); l.backward(); nn.utils.clip_grad_norm_(m.parameters(),5.0); opt.step(); tot+=l.item()*len(j)
        losses[ep].append(tot/len(idx))
        if ep in SNAP:
            yt=(yte==u).astype(int)
            res[ep].append(eer(yt,score(m,Xte)))
    print(coh,'user',u,'done',round(time.time()-t0),'s',{e:round(100*res[e][-1],1) for e in SNAP},flush=True)
out={'cohort':coh,'seed':seed,'macro_test_eer':{e:round(100*float(np.mean(res[e])),2) for e in SNAP},
     'per_user_eer':{e:[round(100*x,2) for x in res[e]] for e in SNAP},'mean_train_loss':{e:round(float(np.mean(losses[e])),4) for e in losses}}
json.dump(out,open(f'epochs_{coh}_{seed}.json','w'),indent=1); print(json.dumps(out['macro_test_eer']),out['mean_train_loss'][8],out['mean_train_loss'][30])
