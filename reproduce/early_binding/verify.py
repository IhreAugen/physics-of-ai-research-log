import numpy as np
from binding import Model,dataset,long_from_same,KEYS
r=np.random.default_rng(8123)
m=Model(r)
# Float64 finite differences against first Adam moment (before signs/normalization).
for name in m.p:
    m.p[name]=m.p[name].astype(float)
    m.m[name]=m.m[name].astype(float)
    m.v[name]=m.v[name].astype(float)
x,y,*_=dataset(r,7,8)
before={k:t.copy() for k,t in m.p.items()}
def loss():
    z=m.forward(x,record=True)[0]
    return np.mean(np.logaddexp(z[:,0],z[:,1])-z[np.arange(len(x)),y])
m.train(x,y)
m.p=before
err=0
for name,p in before.items():
    for ix in np.ndindex(p.shape) if p.size<5 else [np.unravel_index(i,p.shape) for i in r.choice(p.size,5,replace=False)]:
        val=p[ix];h=1e-5
        p[ix]=val+h; a=loss()
        p[ix]=val-h; b=loss()
        p[ix]=val
        err=max(err,abs((a-b)/(2*h)-m.m[name][ix]/.1))
assert err<1e-8
print('finite difference max absolute gradient error:',err)
for seed in (131,132,133):
    with np.load(f'weights_{seed}.npz',allow_pickle=False) as t:
        m.p={k:t[k].astype(float) for k in t.files}
    x,y,c,_=dataset(r,64,12,'test')
    S=40;gap=S-12
    xx=long_from_same(x,S,r)
    px=np.concatenate([xx[:,11:-1],x],axis=-1)
    _,cs=m.forward(x)
    _,cp=m.forward(px)
    A=cs[4]
    P=cp[4]
    R=P[:,:,gap:,gap:]
    R=R/R.sum(-1,keepdims=True)
    e=float(np.max(np.abs(R-A))); assert e<1e-12
    # Moving identical filler to immediately before query leaves every
    # earlier-layer state strictly before insertion unchanged.
    _,cu=m.forward(xx)
    e2=float(np.max(np.abs(cu[6][:,:11]-cs[6][:,:11])))
    assert e2<1e-10
    # Label-swapped short prompts share exactly identical token counts.
    sw=np.where((x==KEYS)|(x==KEYS+1),2*KEYS+1-x,x)
    assert np.array_equal(np.sort(sw,axis=1),np.sort(x,axis=1))
    print(seed,'prefix row renormalization max error',e,'suffix feature preservation',e2)
