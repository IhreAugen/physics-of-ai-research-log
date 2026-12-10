import argparse, json
import numpy as np
D=24; H=2; U=D//H; KEYS=8; FILL0=10; VOC=18
SCALE=U**-.5

def dataset(r,n,T,mode='train'):
    # Four cue tokens in a contiguous field at a randomized base position.
    # Record order and the two labels are independent fair bits.
    x=r.integers(FILL0,VOC,(n,T))
    q=r.integers(0,KEYS,n)
    other=(q+r.integers(1,KEYS,n))%KEYS
    y=r.integers(0,2,n); order=r.integers(0,2,n)
    qtrue=q%2
    p=r.integers(0,min(4,T-5),n)
    rr=np.arange(n)
    x[rr,p]=np.where(order==0,q,other)
    x[rr,p+1]=KEYS+(y^order)
    x[rr,p+2]=np.where(order==0,other,q)
    x[rr,p+3]=KEYS+(y^order^1)
    x[:,-1]=q
    c=p+1+2*order
    if mode=='train':
        # Offset learned in weights via no-evidence sequences.
        omit=r.random(n)<.35
        x[omit,:-1]=r.integers(FILL0,VOC,(sum(omit),T-1))
        y=np.where(omit,qtrue,y)
    return x,y,c,qtrue

class Model:
 def __init__(self,r):
    self.p={}; self.m={}; self.v={}; self.step=0
    def add(k,shape,s):
        self.p[k]=(r.normal(0,s,shape)).astype(np.float32)
        self.m[k]=np.zeros(shape,np.float32);self.v[k]=np.zeros(shape,np.float32)
    add('E',(VOC,D),.33)
    for j in ['', 'b']:
        for k in 'qkvo': add(k+j,(D,D),D**-.5)
    add('adj',(H,),.0)
    add('diag',(H,),.0)
    add('out',(D,2),D**-.5)
 def forward(self,x,intervene=None,record=False,noadj=False,patch=None,patch_a=None):
    p=self.p; B,L=x.shape
    h=p['E'][x]
    def heads(z): return z.reshape(B,-1,H,U).transpose(0,2,1,3)
    def join(z): return z.transpose(0,2,1,3).reshape(B,-1,D)
    def softmax(z):
        a=np.exp(z-z.max(-1,keepdims=True));return a/a.sum(-1,keepdims=True)
    q,k,v=[heads(h@p[s]) for s in 'qkv']
    ids=np.arange(L); dist=ids[:,None]-ids
    eye=dist==0; prev=dist==1
    s=q@k.transpose(0,1,3,2)*SCALE
    if not noadj:
        s+=p['adj'][None,:,None,None]*prev+p['diag'][None,:,None,None]*eye
    a=softmax(np.where(dist>=0,s,-np.inf))
    if patch_a is not None: a=patch_a(a)
    z=join(a@v); h1=h+z@p['o']
    qb=heads(h1[:,-1:]@p['qb']); kb=heads(h1@p['kb']); vb=heads(h1@p['vb'])
    if patch is not None: h1,qb,kb,vb=patch(h1,qb,kb,vb)
    b=softmax(qb@kb.transpose(0,1,3,2)*SCALE)
    if intervene is not None: b=intervene(b)
    zb=join(b@vb); h2=h1[:,-1:]+zb@p['ob']; logits=(h2@p['out'])[:,0]
    if record:return logits,b
    return logits,(h,q,k,v,a,z,h1,qb,kb,vb,b,zb,h2,prev,eye)
 def train(self,x,y):
    logits,cache=self.forward(x); p=self.p
    h,q,k,v,a,z,h1,qb,kb,vb,b,zb,h2,prev,eye=cache
    B,L=x.shape
    def heads(z): return z.reshape(B,-1,H,U).transpose(0,2,1,3)
    def join(z): return z.transpose(0,2,1,3).reshape(B,-1,D)
    def param(x,y): return x.reshape(-1,D).T@y.reshape(-1,y.shape[-1])
    def softjac(a,g): return a*(g-(g*a).sum(-1,keepdims=True))
    f=np.exp(logits-logits.max(-1,keepdims=True));f/=f.sum(-1,keepdims=True)
    loss=-np.log(f[np.arange(B),y]+1e-30).mean()
    f[np.arange(B),y]-=1; d=f[:,None]/B
    g={'out':param(h2,d)}
    dh2=d@p['out'].T
    g['ob']=param(zb,dh2)
    dzb=heads(dh2@p['ob'].T)
    dsb=softjac(b,dzb@vb.transpose(0,1,3,2))*SCALE
    dvb=join(b.transpose(0,1,3,2)@dzb)
    dqb=join(dsb@kb)
    dkb=join(dsb.transpose(0,1,3,2)@qb)
    for x1,y1,z1 in [('qb',h1[:,-1:],dqb),('kb',h1,dkb),('vb',h1,dvb)]:g[x1]=param(y1,z1)
    dh1=dkb@p['kb'].T+dvb@p['vb'].T
    dh1[:,-1:]+=dh2+dqb@p['qb'].T
    g['o']=param(z,dh1)
    dz=heads(dh1@p['o'].T); ds=softjac(a,dz@v.transpose(0,1,3,2))
    g['adj']=(ds*prev).sum((0,2,3));g['diag']=(ds*eye).sum((0,2,3));ds*=SCALE
    dv=join(a.transpose(0,1,3,2)@dz);dq=join(ds@k);dk=join(ds.transpose(0,1,3,2)@q)
    dh=dh1.copy()
    for key,dx in zip('qkv',(dq,dk,dv)):
        g[key]=param(h,dx);dh+=dx@p[key].T
    ge=np.zeros_like(p['E']);np.add.at(ge,x,dh);g['E']=ge
    self.step+=1;t=self.step
    for key,dg in g.items():
        m,v=self.m[key],self.v[key]
        dg=np.clip(dg,-2,2)
        m*=.9;m+=.1*dg;v*=.999;v+=.001*dg*dg
        p[key]-=.002*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return float(loss)

def long_from_same(x,S,r):
    B,T=x.shape
    assert S>=T
    return np.concatenate([x[:,:-1],r.integers(FILL0,VOC,(B,S-T)),x[:,-1:]],axis=-1)

def shifted_same_len(x,S,r):
    B,T=x.shape
    # Move query AND the entire short example together; matched query position
    # with suffix insertion, but preserve original key-query relative distance.
    return np.concatenate([r.integers(FILL0,VOC,(B,S-T)),x],axis=-1)

def exp(m,seed,T=12,N=512):
    r=np.random.default_rng(seed)
    x,y,c,prior=dataset(r,N,T,'test')
    idx=np.arange(N); assert (x[idx,c]==KEYS+y).all()
    cs=(x[:,None,:]==KEYS)|(x[:,None,:]==KEYS+1)
    swapped=np.where(cs[:,0,:],2*KEYS+1-x,x)
    naked=x.copy()
    naked[:,:-1]=np.where(naked[:,:-1]<FILL0,FILL0,naked[:,:-1])
    def ev(x,intervene=None,noadj=False):
       res=[m.forward(x[i:i+64],None if intervene is None else intervene(i),record=True,noadj=noadj) for i in range(0,len(x),64)]
       return np.concatenate([v[0] for v in res]),np.concatenate([v[1] for v in res])[:,:,0,:]
    l,b=ev(x); lp,_=ev(naked); ls,_=ev(swapped); na,_=ev(x,noadj=True)
    short=l.argmax(1)==y; pa=lp.argmax(1); priorok=pa==prior
    stats={'short':float(short.mean()),'short_both_swap':float((short&(ls.argmax(1)==1-y)).mean()),
           'no_cue_prior':float(priorok.mean()),'adjacency_bias_off':float((na.argmax(1)==y).mean())}
    for S in (24,40,80):
        xx=long_from_same(x,S,r)
        # Same exact filler tokens in prefix instead of before the query.
        pref=np.concatenate([xx[:,T-1:-1],x],axis=-1)
        ll,bb=ev(xx); pre,_=ev(pref)
        elig=priorok&(y!=prior)&short
        fail=elig&(ll.argmax(1)==prior)
        pick=np.flatnonzero(fail)
        ss={'suffix':float((ll.argmax(1)==y).mean()),'prefix_same_tokens':float((pre.argmax(1)==y).mean()),
            'eligible':int(elig.sum()),'reversions':int(fail.sum())}
        if pick.size:
            c0=c[pick]; y0=y[pick]; f0=xx[pick]
            orig=bb[pick]; clue=cs[pick,0].argmax(-1)
            ss['any_head_cue_more_than_wrong']=int((orig[np.arange(len(pick)),:,c0]>orig[np.arange(len(pick)),:,np.where(clue==c0,c0+2,clue)]).any(1).sum())
            # Four arms on each head separately; all downstream operations recomputed.
            for j in range(H):
                pred=[]; margins=[]
                for arm in (1,2,3):
                    def make(i):
                        def edit(prob):
                            p=prob.copy(); B=p.shape[0]; ids=np.arange(B);ix=c0[i:i+B]
                            w=p[:,j,0,:]; a=w[ids,ix].copy()
                            fb=w[:,T-1:-1].sum(-1); ast=a/(1-fb)
                            if arm==1:
                                w*=((1-ast)/(1-a))[:,None];w[ids,ix]=ast
                            elif arm==2:
                                w*=((1-a)/(1-fb-a))[:,None];w[:,T-1:-1]=0;w[ids,ix]=a
                            else:
                                w[:,T-1:-1]=0;w/=(1-fb)[:,None]
                            assert np.max(np.abs(w.sum(-1)-1))<2e-5
                            return p
                        return edit
                    zz,_=ev(f0,make)
                    pred.append(int((zz.argmax(1)==y0).sum()))
                    margins.append((zz[np.arange(len(y0)),y0]-zz[np.arange(len(y0)),1-y0]).astype(float))
                ss['h'+str(j)]={'rescues_mass_replace_both':pred,
                    'mass_only_vs_both_disagreements':int(((margins[0]>0)!=(margins[2]>0)).sum()),
                    'median_margin_mass_replace_both':[float(np.median(a)) for a in margins]}
        stats[str(S)]=ss
    return stats

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--seed',type=int,default=131); ap.add_argument('--steps',type=int,default=1800)
 args=ap.parse_args()
 r=np.random.default_rng(args.seed)
 m=Model(r)
 for i in range(args.steps):
  T=8 if i%2 else 12
  x,y,*_=dataset(r,64,T)
  loss=m.train(x,y)
  if i%300==299: print(i+1,loss,flush=True)
 out=exp(m,1000+args.seed)
 print(json.dumps(out,indent=2))
 np.savez_compressed(f'weights_{args.seed}.npz',**m.p)
 with open(f'result_{args.seed}.json','w') as f:json.dump(out,f,indent=2)
