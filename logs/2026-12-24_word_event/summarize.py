import json,collections,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
d=json.loads((root/'results.json').read_text())
assert d['complete']
r=d['results']
def stats(s):
    return {'n':len(s),'top1':sum(x['top1_correct'] for x in s),'forced':sum(x['log_odds']>0 for x in s),'p_good':statistics.mean(x['good_p'] for x in s),'p_wrong':statistics.mean(x['bad_p'] for x in s),'logodds':statistics.mean(x['log_odds'] for x in s)}
out={}; passed=[]
for t in sorted(set(x['task'] for x in r)):
    print('\n',t)
    for gap in (0,32,145):
        for blk in (False,True):
            s=[x for x in r if x['task']==t and x['gap']==gap and x['block']==blk]; z=stats(s)
            out[f'{t}/{gap}/{blk}']=z;print(gap,blk,z)
    for pair in sorted(set(x['pair'] for x in r if x['task']==t)):
        p=[stats([x for x in r if x['task']==t and x['pair']==pair and x['gap']==gap and not x['block']]) for gap in (0,32,145)]
        ok=all(z['top1']>=6 and z['p_good']>=.30 for z in p[:2])
        if ok:passed.append([t,pair])
        print('panel',pair,ok,p)
    if t=='conflict':
        for swap in (0,1):
            for gap in (0,32,145):
                for blk in (False,True):
                    s=[x for x in r if x['task']==t and x['swap']==swap and x['gap']==gap and x['block']==blk];z=stats(s)
                    out[f'{t}/swap{swap}/{gap}/{blk}']=z;print('conflict swap',swap,gap,blk,z)
print('gate',passed)
index={(x['task'],x['pair'],x['swap'],x['order'],x['query'],x['gap'],x['block']):x for x in r}
blocked_diffs=[]
for k,x in index.items():
    if k[-2:]==(0,True):
        for gap in (32,145):
            y=index[k[:-2]+(gap,True)]
            blocked_diffs.append(max(abs(x['good_p']-y['good_p']),abs(x['bad_p']-y['bad_p']),abs(x['other_p']-y['other_p'])))
print('blocked shift max probability difference',max(blocked_diffs))
prior=json.loads((root/'prior.json').read_text());known={(x['pair'],x['query']) for x in prior if x['good_p']>=.3 and x['top1_correct']}
print('prior known',sorted(known))
for gap in (0,32,145):
    for block in (False,True):
        z=[x for x in r if x['task']=='conflict' and x['swap']==1 and (x['pair'],x['query']) in known and x['gap']==gap and x['block']==block]
        if z:print('prior-established conflict',gap,block,stats(z))
(root/'summary.json').write_text(json.dumps(dict(aggregates=out,passed=passed,blocked_shift_max=max(blocked_diffs),prior_known=sorted(known)),indent=2)+'\n')
