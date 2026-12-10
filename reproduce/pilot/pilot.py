import numpy as np, json, sys, time, hashlib

# Single causal attention block evaluated only at final query (equivalent for last-token loss).
# No positional signal: prepending distractors cannot move the cue/query in embedding space.
K=32; V=8; F=16; D=32; H=2; E=D//H
VOC=K+K*V+F
def moments(a):
    return np.sqrt(np.mean(a*a,axis=-1,keepdims=True)+1e-5)
def sm(z):
    a=np.exp(z-z.max(-1,keepdims=True));return a/a.sum(-1,keepdims=True)
def fit(seed,steps):
    rng=np.random.default_rng(seed)
    prior=rng.integers(V,size=K)
    def rnd(a,b): return rng.normal(0,.12,(a,b))
    P=dict(emb=rnd(VOC,D),Wq=rnd(D,D),Wk=rnd(D,D),Wv=rnd(D,D),Wo=rnd(D,D),W1=rnd(D,2*D),W2=rnd(2*D,D),U=rnd(D,V))
    M={k:np.zeros_like(v) for k,v in P.items()}; S={k:np.zeros_like(v) for k,v in P.items()}
    def forward(ids, patch=None, fixed=None):
        B,T=ids.shape
        x=P['emb'][ids]; a=x[:,-1,:]
        q=(a@P['Wq']).reshape(B,H,E)
        k=(x@P['Wk']).reshape(B,T,H,E).transpose(0,2,1,3)
        v=(x@P['Wv']).reshape(B,T,H,E).transpose(0,2,1,3)
        att=sm((q[:,:,None,:]*k).sum(-1)/np.sqrt(E))
        att0=att
        if patch is not None:
            hd,pos,target=patch
            att=att.copy()
            pp=att[:,hd,pos].copy()
            att[:,hd,:]*=((1-target)/(1-pp))[:,None]
            att[:,hd,pos]=target
        o=(att[:,:,:,None]*v).sum(2).reshape(B,D)
        r=a+o@P['Wo']
        if fixed is not None: r=r+fixed
        pre=r@P['W1']; h=np.tanh(pre); rf=r+h@P['W2']; scale=moments(rf)
        z=(rf/scale)@P['U']
        return z,att,r,rf,(x,a,q,k,v,o,att0,pre,h,scale)
    if "--cached" in sys.argv:
        raw=np.load(f"weights_{seed}_{steps}.npz")
        assert np.all(raw["prior"]==prior)
        for name in P: P[name]=raw[name]
        return P,prior,forward
    for step in range(1,steps+1):
        B=96
        T=int(rng.choice([4,5,8,12,24,40],p=[.24,.39,.18,.12,.05,.02]))
        key=rng.integers(K,size=B); val=(prior[key]+rng.integers(1,V,size=B))%V
        labels=prior[key].copy(); ids=rng.integers(K+K*V,VOC,size=(B,T))
        if T>=5:
            j=int(rng.integers(T-1)); wrong=(key+rng.integers(1,K,size=B))%K
            ids[:,j]=K+wrong*V+rng.integers(V,size=B)
            present=rng.random(B)<(.72 if T<12 else .25)
        else: present=rng.random(B)<.72
        pos=int(rng.integers(T-1))
        ids[present,pos]=K+key[present]*V+val[present]
        labels[present]=val[present]; ids[:,-1]=key
        z,att,r,rf,(x,a,q,k,v,o,_,pre,h,scale)=forward(ids)
        dz=sm(z); dz[np.arange(B),labels]-=1; dz/=B
        G={}; G['U']=(rf/scale).T@dz
        drf=(dz@P['U'].T);drf=drf/scale-rf*np.mean(drf*rf,-1,keepdims=True)/scale**3
        G['W2']=h.T@drf
        dpre=(drf@P['W2'].T)*(1-h*h)
        G['W1']=r.T@dpre
        dr=drf+dpre@P['W1'].T
        G['Wo']=o.T@dr
        do=(dr@P['Wo'].T).reshape(B,H,E)
        datt=(do[:,:,None,:]*v).sum(-1)
        ds=att*(datt-(att*datt).sum(-1,keepdims=True))/np.sqrt(E)
        dk=(ds[:,:,:,None]*q[:,:,None,:]).transpose(0,2,1,3).reshape(B,T,D)
        dq=(ds[:,:,:,None]*k).sum(2).reshape(B,D)
        dv=(att[:,:,:,None]*do[:,:,None,:]).transpose(0,2,1,3).reshape(B,T,D)
        ff=x.reshape(-1,D)
        G['Wq']=a.T@dq;G['Wk']=ff.T@dk.reshape(-1,D);G['Wv']=ff.T@dv.reshape(-1,D)
        de=dk@P['Wk'].T+dv@P['Wv'].T
        de[:,-1]+=dr+dq@P['Wq'].T
        G['emb']=np.zeros_like(P['emb'])
        np.add.at(G['emb'],ids,de)
        for p,g in G.items():
            M[p]=.9*M[p]+.1*g; S[p]=.999*S[p]+.001*g*g
            P[p]-=.002*M[p]/(1-.9**step)/(np.sqrt(S[p]/(1-.999**step))+1e-8)
    return P,prior,forward

def eval_one(seed,steps,length):
    P,prior,fw=fit(seed,steps)
    rng=np.random.default_rng(8881)
    keys=np.repeat(np.arange(K),V-1); B=len(keys); ix=np.arange(B)
    old=prior[keys]; new=(old+np.tile(np.arange(1,V),K))%V
    # Freeze the same filler suffix and query. Long = extra random filler prefix only.
    shortfill=rng.integers(K+K*V,VOC,size=(B,3))
    cue=K+keys*V+new
    short=np.column_stack((shortfill,cue,keys))
    long=np.column_stack((rng.integers(K+K*V,VOC,size=(B,length-5)),short))
    null=long.copy()
    wrong=(keys+1+rng.integers(K-1,size=B))%K
    null[:,-2]=K+wrong*V+new
    prior_only=long.copy();prior_only[:,-2]=shortfill[:,0]
    ls,as_,_,_,_=fw(short);ll,al,rl,rfl,_=fw(long);ln,an,rn,rfn,_=fw(null);lp,*_=fw(prior_only)
    gap=lambda logits:logits[ix,new]-logits[ix,old]
    cal=keys<16; test=~cal
    eligible=(lp.argmax(-1)==old)&(ls.argmax(-1)==new)&(ll.argmax(-1)==old)
    def patches(hd):
        p=al[:,hd,-2]; q=as_[:,hd,-2]; ok=eligible&(q>p)&(q<1-1e-10)&(p<1-1e-10)
        safe=np.where(ok,q,p)
        # Remaining cases unchanged; avoid 0/0 if softmax hits 1.
        safe=np.minimum(safe,1-1e-12)
        lf,_,r,r1,_=fw(long,patch=(hd,-2,safe))
        delta=r-rl
        refl,_,_,rr,_=fw(long,fixed=delta)
        assert np.max(np.abs(refl-lf))<1e-8
        neutral,_,_,nr,_=fw(null,fixed=delta)
        proj=P['U'][:,new].T-P['U'][:,old].T
        D0=np.sum(proj*delta,-1)
        # Compare in pre-norm numerator; norm cannot change the sign here.
        direct=np.sum(proj*(rfl+delta),-1)/moments(rfl+delta).ravel()
        rc=np.sum(proj*(r1-rfl-delta),-1)
        rn_=np.sum(proj*(nr-rfn-delta),-1)
        shpot=al[:,hd,-3]
        sham_target=np.minimum(shpot+(safe-p),1-1e-12)
        matchsh=(shpot+safe-p<1-1e-12)
        sham,*_=fw(long,patch=(hd,-3,np.minimum(sham_target,1-1e-12)))
        return ok,lf,direct,rc,rn_,sham,matchsh,p,q
    allp=[patches(i) for i in range(H)]
    scores=[np.sum((m[0] & cal)*(gap(m[1])-gap(ll))) for m in allp]
    hd=int(np.argmax(scores)); ok,lf,direct,rc,rn_,sham,matchsh,p,q=allp[hd]; mask=ok&test
    av=lambda v:float(np.mean(v[mask])) if mask.any() else None
    reverse,*_=fw(short,patch=(hd,-2,np.where(ok,p,q)))
    direct_int = direct>0
    details=[dict(key=int(keys[i]), prior=int(old[i]), cue=int(new[i]), p=float(p[i]),q=float(q[i]),
                  native=float(gap(ll)[i]),direct=float(direct[i]),full=float(gap(lf)[i]),
                  reverse=float(gap(reverse)[i]),rc=float(rc[i]),rn=float(rn_[i]))
                  for i in np.flatnonzero(mask)]
    result=dict(seed=seed,steps=steps,length=length,heldout=int(sum(test)),prior=int(sum((lp.argmax(-1)==old)&test)),short=int(sum((ls.argmax(-1)==new)&test)),eligible=int(sum(eligible&test)),edits=int(sum(mask)),head=hd,cal_edits=int(sum(ok&cal)),cal_scores=[float(z) for z in scores],
       p=av(p),q=av(q),native=av(gap(ll)),direct=av(direct),full=av(gap(lf)),
       top1=int(sum(mask&(lf.argmax(-1)==new))),pair=int(sum(mask&(gap(lf)>0)),),
       sham_eligible=int(sum(mask&matchsh)),sham_top1=int(sum(mask&matchsh&(sham.argmax(-1)==new))),
       downstream=av(rc),neutral_downstream=av(rn_),same_vector_interaction=av(rc-rn_),
       reverse_old=int(sum(mask&(reverse.argmax(-1)==old))), direct_pair=int(sum(mask&direct_int)), route_cue_over_half=int(sum(mask&(p>.5))),
       full_only=int(sum(mask&(~direct_int)&(gap(lf)>0))), direct_only=int(sum(mask&direct_int&(gap(lf)<=0))),
       case_details=details,prior_values=prior.tolist())
    np.savez_compressed(f'weights_{seed}_{steps}.npz',prior=prior,**P)
    return result

if __name__=='__main__':
    seed=int(sys.argv[1]);steps=int(sys.argv[2]);length=int(sys.argv[3])
    start=time.monotonic();result=eval_one(seed,steps,length)
    result['elapsed_seconds']=round(time.monotonic()-start,2)
    print(json.dumps(result))
