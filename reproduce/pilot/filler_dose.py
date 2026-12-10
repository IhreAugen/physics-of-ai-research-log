"""Filler-dose replay of every in-training-range failure from the Dec 7 synthetic study."""
import json
import numpy as np
from pilot import fit, K, V, VOC, D, H, E, moments

def crossing(k, y):
    pairs=np.flatnonzero(np.signbit(y[1:]) != np.signbit(y[:-1]))
    return [float(k[i]-y[i]*(k[i+1]-k[i])/(y[i+1]-y[i])) for i in pairs]

def run():
    maxerror=0.0; cases=[]
    for seed in range(81,88):
        P, prior, fw=fit(seed,2500)
        rng=np.random.default_rng(8881)
        keys=np.repeat(np.arange(K),V-1); B=len(keys)
        old=prior[keys]; new=(old+np.tile(np.arange(1,V),K))%V
        sf=rng.integers(K+K*V,VOC,(B,3))
        short=np.column_stack((sf,K+keys*V+new,keys))
        prefix=rng.integers(K+K*V,VOC,(B,35))
        long=np.column_stack((prefix,short))
        no=long.copy(); no[:,-2]=sf[:,0]
        ls,_,rs,rsf,_=fw(short)
        ll,_,rl,rlf,(xx,a,q,kk,v,o,w,*_)=fw(long)
        lo,*_=fw(no)
        gates=(keys>=16)&(ls.argmax(-1)==new)&(ll.argmax(-1)==old)&(lo.argmax(-1)==old)
        head=json.load(open(f'run{seed}.json'))['head']
        for i in np.flatnonzero(gates):
            ww=w[i]
            rv=ww[:,:35].sum(1)/ww[:,35:].sum(1)
            vb=(ww[:,35:,None]*v[i,:,35:,:]).sum(1)/ww[:,35:].sum(1)[:,None]
            vp=(ww[:,:35,None]*v[i,:,:35,:]).sum(1)/ww[:,:35].sum(1)[:,None]
            def residual(k):
                hh=vp+(vb-vp)/(1+np.asarray(k)[:,None,None]*rv[:,None])
                return a[i]+hh.reshape(-1,D)@P['Wo']
            def mlp(x): return np.tanh(x@P['W1'])@P['W2']
            def logits(r): return (r/moments(r))@P['U']
            for k in (0,1,2,3):
                inp=np.concatenate((np.tile(prefix[i],k),short[i]))[None,:]
                true,*_=fw(inp)
                r=residual([k]); maxerror=max(maxerror,float(np.max(np.abs(true-logits(r+mlp(r))))))
            grid=np.linspace(0,4,4001)
            rvect=residual(grid)
            diff=P['U'][:,new[i]]-P['U'][:,old[i]]
            full=(rvect+mlp(rvect))@diff
            ds=(rvect+rsf[i]-rs[i])@diff
            dl=(rvect+rlf[i]-rl[i])@diff
            # Exact roots of the degree <= 2 frozen-short numerator.
            const=(a[i]+vp.flatten()@P['Wo']+rsf[i]-rs[i])@diff
            projected=P['Wo']@diff
            beta=((vb-vp)*projected.reshape(H,E)).sum(1)
            num=np.array([const+beta.sum(),const*rv.sum()+beta[0]*rv[1]+beta[1]*rv[0],const*rv.prod()])
            np.testing.assert_allclose(ds,np.polynomial.polynomial.polyval(grid,num)/((1+grid*rv[0])*(1+grid*rv[1])),atol=1e-12)
            roots=np.polynomial.polynomial.polyroots(num)
            cases.append(dict(seed=seed,key=int(keys[i]),label=int(new[i]),head=head,
                 full_crossings_grid=crossing(grid,full),shadow_short_crossings_exact=[float(z.real) for z in roots if abs(z.imag)<1e-8 and z.real>=0],
                 shadow_long_crossings_grid=crossing(grid,dl),short_frozen_numerator_k1=float(ds[1000]),full_numerator_k1=float(full[1000]),
                 cue_masses_long=ww[:,-2].tolist()))
    assert len(cases)==8 and maxerror<1e-10
    print(json.dumps(dict(maxerror_integer_repeat=maxerror,cases=cases),indent=2))
if __name__=='__main__':run()
