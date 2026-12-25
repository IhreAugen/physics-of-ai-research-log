from pathlib import Path
from collections import Counter,defaultdict
import json, math, statistics as st
R=Path(__file__).resolve().parent
rows=json.loads((R/'bridge_results.json').read_text()); ds=defaultdict(list)
for r in rows:ds[r['condition']].append(r)
def key(r):return (r['pair'],r['swap'],r['query'])
def cls(r):
    if not r['ended']:return 'unterminated'
    h=r['hits']; a=h['target_correct'];b=h['target_alt']
    return 'correct' if a and not b else 'alternate' if b and not a else 'both' if a else 'neither'
def stats(rs):
    co=Counter(cls(r) for r in rs); counts=Counter(tuple(k for k in ('city_correct','city_alt','country_correct','country_alt') if r['hits'][k]) for r in rs)
    return dict(n=len(rs),counts=dict(co),hits={str(k):v for k,v in counts.items()},mean_correct_token=st.mean(r['good_p'] for r in rs),mean_alternate_token=st.mean(r['bad_p'] for r in rs),mean_log_odds=st.mean(r['log_odds'] for r in rs))
summary={k:stats(v) for k,v in ds.items()}; print(json.dumps(summary,indent=2))
if all(k in ds for k in ('base','country','prior')):
    base={key(r):r for r in ds['base']};country={key(r):r for r in ds['country']};prior={(r['pair'],r['query']):r for r in ds['prior']}
    both={k for k,r in base.items() if cls(country[k])=='correct' and cls(prior[(k[0],k[1]^k[2])])=='correct'}
    print('joint-native denominator',len(both),'base correct',sum(cls(base[k])=='correct' for k in both))
    summary['joint_native']={'n':len(both),'base_correct':sum(cls(base[k])=='correct' for k in both),'keys':sorted(both)}
    for cond,rs in ds.items():
        if cond=='base' or cond=='country' or cond.startswith('prior'):continue
        ss={key(r):r for r in rs}; assert set(ss)==set(base)
        x=dict(rescue=sum(cls(base[k])!='correct' and cls(ss[k])=='correct' for k in base),regress=sum(cls(base[k])=='correct' and cls(ss[k])!='correct' for k in base),joint_native_correct=sum(cls(ss[k])=='correct' for k in both),joint_native_alt=sum(cls(ss[k])=='alternate' for k in both))
        summary[cond]['paired']=x;print(cond,x)
    print('base failures',[(k,r['decoded'],country[k]['decoded'],prior[(k[0],k[1]^k[2])]['decoded']) for k,r in base.items() if cls(r)!='correct'])
if (R/'word_results.json').exists():
    data=json.loads((R/'word_results.json').read_text()); ws=defaultdict(list)
    for r in data:ws[r['condition']].append(r)
    summary['word']={}
    for cond,rs in ws.items():
        r=dict(n=len(rs),good_mean=[st.mean(z['good'][s] for z in rs) for s in ('lo','hi')],alt_mean=[st.mean(z['bad'][s] for z in rs) for s in ('lo','hi')],good_preference=sum(z['good']['lo']>z['bad']['hi'] for z in rs),alt_preference=sum(z['bad']['lo']>z['good']['hi'] for z in rs),max_residual=max(z[k]['remainder'] for z in rs for k in ('good','bad')))
        summary['word'][cond]=r;print('word',cond,r)
(R/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
