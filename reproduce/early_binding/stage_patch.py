import json
import numpy as np
from binding import Model,dataset,long_from_same,KEYS

def run(seed,n=512,T=12):
    m=Model(np.random.default_rng(seed))
    with np.load(f'weights_{seed}.npz',allow_pickle=False) as f:
        m.p={k:f[k] for k in f.files}
    r=np.random.default_rng(1000+seed)
    x,y,c,prior=dataset(r,n,T,'test')
    other=np.where((x==KEYS)|(x==KEYS+1),np.arange(T),0)
    cue_idx=np.sort(other,axis=1)[:,-2:]
    assert (cue_idx==c[:,None]).any(-1).all()
    filler_idx=np.repeat([[T-3,T-2]],n,axis=0)
    swapped=np.where((x==KEYS)|(x==KEYS+1),2*KEYS+1-x,x)
    def batch(X,D=None,p=0,patchkind='',positions=cue_idx,override_query=False):
        all_log=[];all_prev=[];all_second=[]
        for i in range(0,len(X),32):
            data=X[i:i+32]
            def func(h1,q,k,v):
                # isolate second-layer channels without changing the query
                _,cache=m.forward(D[i:i+32])
                _,_,_,_,_,_,hs,qs,ks,vs,*_=cache
                g=np.arange(len(data))[:,None,None]
                hh=np.arange(k.shape[1])[None,:,None]
                sidx=positions[i:i+32,None,:]
                dst=p+sidx
                if 'K' in patchkind:
                    k=k.copy();k[g,hh,dst]=ks[g,hh,sidx]
                if 'V' in patchkind:
                    v=v.copy();v[g,hh,dst]=vs[g,hh,sidx]
                if override_query:
                    h1=h1.copy();h1[:,-1:]=hs[:,-1:];q=qs.copy()
                return h1,q,k,v
            out,cache=m.forward(data,patch=func if D is not None else None)
            a=cache[4]
            g=np.arange(len(data))[:,None,None]
            hh=np.arange(a.shape[1])[None,:,None]
            z=p+cue_idx[i:i+32,None,:]
            all_prev.append(a[g,hh,z,z-1])
            all_second.append(cache[10][:,:,0,:])
            all_log.append(out)
        return tuple(np.concatenate(t) for t in (all_log,all_prev,all_second))
    sl,sbias,_=batch(x)
    sgood=(sl.argmax(1)==y)
    def margin(logits):return logits[np.arange(n),y]-logits[np.arange(n),1-y]
    out={}
    for L in (24,40,80):
        gap=L-T
        xx=long_from_same(x,L,r)
        pr=np.concatenate([xx[:,T-1:-1],x],axis=-1)
        ll,_,_=batch(xx)
        pp,ab,_=batch(pr,p=gap)
        elig=sgood&(y!=prior)&(ll.argmax(1)==y)
        fail=elig&(pp.argmax(1)==prior)
        ss={'eligible':int(elig.sum()),'prefix_reversions':int(fail.sum())}
        if fail.any():
            for nm,D,k,idx,Q in [('K',x,'K',cue_idx,False),('V',x,'V',cue_idx,False),('KV',x,'KV',cue_idx,False),
                ('filler_KV',x,'KV',filler_idx,False),('query',x,'',cue_idx,True),('wrong_KV',swapped,'KV',cue_idx,False)]:
                zz,*_=batch(pr,D,gap,k,idx,Q)
                mm=margin(zz)[fail]
                ss[nm]=[int((mm>0).sum()),float(np.median(mm))]
            ss['median_prev_token_attention_by_head_short_prefix']=[np.median(t[fail],axis=(0,2)).tolist() for t in (sbias,ab)]
            ss['original_prefix_median_margin']=float(np.median(margin(pp)[fail]))
        out[str(L)]=ss
    return out
if __name__=='__main__':
    results={i:run(i) for i in (131,132,133)}
    with open('stage_patch.json','w') as f:json.dump(results,f,indent=2)
    print(json.dumps(results,indent=2))
