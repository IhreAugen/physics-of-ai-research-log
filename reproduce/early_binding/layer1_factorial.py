import json
import numpy as np
from binding import dataset,Model,long_from_same,KEYS
def run(seed,n=512,T=12,S=40):
    m=Model(np.random.default_rng(seed))
    with np.load(f'weights_{seed}.npz',allow_pickle=False) as f:
        m.p={k:f[k].astype(float) for k in f.files}
    r=np.random.default_rng(1000+seed)
    x,y,c,prior=dataset(r,n,T,'test')
    q=S-T
    cues=np.where((x==KEYS)|(x==KEYS+1),np.arange(T),0)
    cues=np.sort(cues,axis=-1)[:,-2:]
    def ev(x,hook=None):
        out=[];prev=[]
        for i in range(0,n,32):
            rows=x[i:i+32]
            logits,cache=m.forward(rows,patch_a=None if hook is None else hook(i))
            out.append(logits);prev.append(cache[4])
        return np.concatenate(out),np.concatenate(prev)
    sl,A=ev(x)
    long_from_same(x,24,r)   # consume first comparison as in prior run
    long=long_from_same(x,S,r)
    pref=np.concatenate([long[:,T-1:-1],x],axis=-1)
    suff,_=ev(long)
    pl,P=ev(pref)
    fl=(sl.argmax(1)==y)&(suff.argmax(1)==y)&(y!=prior)&(pl.argmax(1)==prior)
    count=int(fl.sum())
    # At each label position, choose both heads. Match preceding-key
    # probability exactly to short, while retaining other learned weights
    # relative to each other. Alternatively remove prefix from other weights.
    def f(arm):
        def hook(i):
            def edit(a):
                a=a.copy();B=a.shape[0]
                p=cues[i:i+B,None,:]
                g=np.arange(B)[:,None,None];h=np.arange(a.shape[1])[None,:,None]
                d=p+q
                w=a[g,h,d,:].copy()
                orig=w[g,h,np.arange(2)[None,None,:],d-1].copy()
                target=A[i+g,h,p,p-1].copy()
                incoming=w[:,:,:,:q].sum(-1)
                prev=target if arm in ('mass','both') else orig
                if arm in ('replace','both'):
                    w[:,:,:,:q]=0
                g4=(g,h,np.arange(2)[None,None,:],d-1)
                w[g4]=0
                w*=(1-prev)[...,None]/w.sum(-1,keepdims=True)
                w[g4]=prev
                a[g,h,d,:]=w
                assert np.max(np.abs(w.sum(-1)-1))<1e-12
                if arm=='both':
                    assert np.max(abs(w[:,:,:,q:]-A[i+g,h,p,:]))<1e-12
                return a
            return edit
        return hook
    res={}
    for arm in ('mass','replace','both'):
        l,_=ev(pref,f(arm))
        mar=l[np.arange(n),y]-l[np.arange(n),1-y]
        res[arm]=[int((mar[fl]>0).sum()),float(np.median(mar[fl]))]
    return {'N':count,**res}
if __name__=='__main__':
    out={i:run(i) for i in (131,132,133)}
    with open('layer1_factorial.json','w') as f:json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2))
