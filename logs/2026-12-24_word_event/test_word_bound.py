# Exact-rational finite-tree regression for the interval bookkeeping (no model).
from fractions import Fraction as F
import heapq,random
V=(b'T',b'k',b'Tk',b'o',b'Tko',b' ',b'.',b'!',b'x',b'')
W=(b'Tko',b' Tko')
def classify(raw,t):
    if t==b'':return 'terminal' if raw in W else 'reject'
    s=raw+t
    if any(s.startswith(w) and len(s)>len(w) and s[len(w)] in b' .!' for w in W):return 'terminal'
    return 'advance' if any(w.startswith(s) for w in W) else 'reject'
def dist(history,seed):
    rng=random.Random(str((history,seed)));a=[rng.randrange(1,20) for _ in V];return [F(x,sum(a)) for x in a]
def exact(raw,history,seed):
    total=F(0)
    for i,(t,p) in enumerate(zip(V,dist(history,seed))):
        a=classify(raw,t)
        if a=='terminal':total+=p
        elif a=='advance':total+=p*exact(raw+t,history+(i,),seed)
    return total
def bound(seed,budget,cutoff):
    q=[(-F(1),(),b'')];lo=pruned=F(0)
    for j in range(budget):
        if not q:break
        nm,h,b=heapq.heappop(q);m=-nm
        for i,(t,p) in enumerate(zip(V,dist(h,seed))):
            a=classify(b,t);mass=m*p
            if a=='terminal':lo+=mass
            elif a=='advance':
                if mass<cutoff:pruned+=mass
                else:heapq.heappush(q,(-mass,h+(i,),b+t))
    return lo,lo+pruned+sum(-x[0] for x in q)
n=0
for seed in range(80):
    e=exact(b'',(),seed)
    for budget in (1,2,4,8,16,64):
        for cutoff in (F(0),F(1,100),F(1,1000)):
            lo,hi=bound(seed,budget,cutoff);assert lo<=e<=hi;(n:=n+1)
    assert bound(seed,1000,F(0))==(e,e)
print(f'PASS {n} exact rational interval checks + 80 exhaustive comparisons')
