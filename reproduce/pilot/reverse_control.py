"""Replay exact same trained checkpoints; diagnostics for why a one-head reverse need not flip."""
import sys
import numpy as np
from pilot import fit, K,V,VOC
def check(length):
    results=[]
    for seed in range(81,88):
        P,pri,fw=fit(seed,2500)
        rng=np.random.default_rng(8881)
        keys=np.repeat(np.arange(K),V-1); B=len(keys); ix=np.arange(B)
        old=pri[keys]; new=(old+np.tile(np.arange(1,V),K))%V
        sf=rng.integers(K+K*V,VOC,size=(B,3))
        short=np.column_stack((sf,K+keys*V+new,keys))
        long=np.column_stack((rng.integers(K+K*V,VOC,size=(B,length-5)),short))
        no=long.copy(); no[:,-2]=sf[:,0]
        ls,a_s,rs,_,_=fw(short); ll,a_l,rl,_,_=fw(long)
        lo,*_=fw(no)
        eligible=(keys>=16)&(ls.argmax(-1)==new)&(ll.argmax(-1)==old)&(lo.argmax(-1)==old)
        # Both per-head mass edits add independent vectors at this site.
        delta=[]
        for hd in range(2):
            _,_,r,_,_=fw(short,patch=(hd,-2,a_l[:,hd,-2]))
            delta.append(r-rs)
        both,*_=fw(short,fixed=sum(delta))
        full,*_=fw(short,fixed=rl-rs)
        other,*_=fw(long,fixed=rs-rl)
        assert np.max(np.abs(full-ll))<1e-8
        assert np.max(np.abs(other-ls))<1e-8
        results.append([seed,int(sum(eligible)),int(sum(eligible&(both.argmax(-1)==old))),int(sum(eligible&(both.argmax(-1)==new)))])
    print(length,results)
for size in (40,128): check(size)
