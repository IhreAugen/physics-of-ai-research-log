from pathlib import Path
import json, sys
import numpy as np
base=Path(__file__).resolve().parent
prev=base.parent/'early_binding'
sys.path.insert(0,str(prev))
from binding import Model, dataset, long_from_same, KEYS
def run(seed,N=4096):
    model=Model(np.random.default_rng(seed))
    with np.load(prev/f'weights_{seed}.npz') as f:
        model.p={a:f[a].astype(float) for a in f.files}
    # Independent from yesterday's evaluation. No head or trial-level tuning.
    rng=np.random.default_rng(9000+seed); T=12; q=28
    x,y,c,prior=dataset(rng,N,T,'test')
    suffix=long_from_same(x,T+q,rng)
    prefix=np.concatenate((suffix[:,T-1:-1],x),axis=1)
    groups={k:[] for k in ('target','conflict','margin','swapped')}
    err=0.; capture=0.
    for start in range(0,N,32):
        n=slice(start,start+32); B=len(y[n]); r=np.arange(B)
        xy=x[n]; yb=y[n]
        ex=(xy==KEYS)|(xy==KEYS+1)
        loc=np.sort(np.where(ex,np.arange(T),0),axis=1)[:,-2:]
        rr=r[:,None,None]; hh=np.arange(2)[None,:,None]; ll=np.arange(2)[None,None,:]
        pp=loc[:,None,:]; dd=pp+q
        def forward(X,Y,mode='mass'):
            short,donor=model.forward(X)
            orig,oc=model.forward(Y)
            def edit(a):
                a=a.copy()
                w=a[rr,hh,dd,:].copy()
                i=(rr,hh,ll,dd-1)
                prev_prob=donor[4][rr,hh,pp,pp-1]
                if mode=='swap_sources':
                    prev_prob=prev_prob[...,::-1]
                w[i]=0.
                w*=(1-prev_prob)[...,None]/w.sum(-1,keepdims=True)
                w[i]=prev_prob
                a[rr,hh,dd,:]=w
                return a
            repaired,rc=model.forward(Y,patch_a=edit)
            return short,orig,repaired,oc,rc
        short,orig,full,old,new=forward(xy,prefix[n])
        suff,_=model.forward(suffix[n])
        sel=(yb!=prior[n])&(short.argmax(-1)==yb)&(suff.argmax(-1)==yb)&(orig.argmax(-1)==prior[n])
        out=model.p['ob']@model.p['out']
        def calc(b,v):
            write=(b@v).transpose(0,2,1,3).reshape(B,24)
            score=write@out + old[6][:,-1]@model.p['out']
            return score[r,yb]-score[r,1-yb]
        b0,v0,b1,v1=old[10],old[9],new[10],new[9]
        # Copy only binding states. Downstream query and direct residual remain identical.
        assert np.array_equal(old[7],new[7]) and np.array_equal(old[6][:,-1],new[6][:,-1])
        err=max(err,float(np.max(np.abs(calc(b1,v1)-(full[r,yb]-full[r,1-yb])))))
        is_cue=np.zeros_like(b0,dtype=bool)
        is_cue[rr,hh,0,dd]=True
        # All other scores stayed fixed: b1's conditional outside-cue proportions equal b0's.
        def mixed_b(mass,split):
            mass=(mass*is_cue).sum(-1,keepdims=True)
            split=split*is_cue
            split=split/split.sum(-1,keepdims=True)
            rest=b0*(~is_cue)
            rest=rest/rest.sum(-1,keepdims=True)
            return mass*split+(1-mass)*rest
        capture=max(capture,float(np.max(np.abs(mixed_b(b1,b1)-b1))))
        ba=mixed_b(b1,b0) # total label mass shifts, not relative selectivity
        bs=mixed_b(b0,b1) # relative selectivity shifts, not total label mass
        arms={'none':calc(b0,v0),'keys':calc(b1,v0),'values':calc(b0,v1),'both':calc(b1,v1),
              'mass_only':calc(ba,v0),'selectivity_only':calc(bs,v0),
              'mass_and_values':calc(ba,v1),'selectivity_and_values':calc(bs,v1)}
        # Paired label-swapped intervention is evaluated on all original prompts.
        xswap=np.where(ex,2*KEYS+1-xy,xy)
        yswap=np.where((prefix[n]==KEYS)|(prefix[n]==KEYS+1),2*KEYS+1-prefix[n],prefix[n])
        _,_,swapfull,_,_=forward(xswap,yswap)
        sw=swapfull.argmax(1)==1-yb
        groups['target'].extend(sel.tolist()); groups['conflict'].extend((yb!=prior[n]).tolist())
        groups['margin'].append(np.column_stack(list(arms.values()))); groups['swapped'].extend(sw.tolist())
    mat=np.concatenate(groups['margin']); target=np.array(groups['target']);conf=np.array(groups['conflict']);sw=np.array(groups['swapped'])
    nams=list(arms); good=mat>0
    def group(mask):
        return {'n':int(mask.sum()),'positive':dict(zip(nams,good[mask].sum(0).tolist())),'median':dict(zip(nams,np.median(mat[mask],axis=0).tolist()))}
    metrics={'all':group(np.ones(N,dtype=bool)),'conflict':group(conf),'selected':group(target),
             'both_and_counterfactual_correct_selected':int(np.sum(target&sw&good[:,3])),
             'identity_error':err,'outside_attention_error':capture}
    # Order-symmetric route attribution; downstream attention/value interaction retained.
    baseline,k,v,total=mat[:,:4].T
    for name,g in [('k_sym',((k-baseline)+(total-v))/2),('v_sym',((v-baseline)+(total-k))/2),('interaction',total-k-v+baseline)]:
        metrics[name]=float(np.median(g[target]))
    return metrics
if __name__=='__main__':
    print(json.dumps({str(s):run(s) for s in (131,132,133)},indent=2))
