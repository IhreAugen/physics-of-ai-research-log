import json,statistics as s,math
from pathlib import Path
root=Path(__file__).resolve().parent
x=json.loads((root/'word_event_results.json').read_text())
r=json.loads((root/'results.json').read_text())['results']
ix={(a['task'],a['pair'],a['query'],a['swap'],a['order'],a['gap']):a for a in r if not a['block']}
def key(z):return tuple(z[k] for k in ['task','pair','query','swap','order','gap'])
out={}
for gap in (0,145):
 for swap in (0,1):
  a=[z for z in x if z['task']=='conflict' and z['gap']==gap and z['swap']==swap]
  y=[ix[key(z)] for z in a]
  scores=dict(n=len(a),canonical_mean=s.mean(b['good_p'] for b in y),word_lower_mean=s.mean(z['good']['lo'] for z in a),word_upper_mean=s.mean(z['good']['hi'] for z in a),word_wrong_lower_mean=s.mean(z['bad']['lo'] for z in a),word_preferred=sum(z['good']['lo']>z['bad']['hi'] for z in a),word_wrong_preferred=sum(z['bad']['lo']>z['good']['hi'] for z in a),token_preferred=sum(b['log_odds']>0 for b in y),token_word_disagreement=sum((z['good']['lo']>z['bad']['hi'])!=(b['log_odds']>0) for z,b in zip(a,y)))
  out[f'gap{gap}/swap{swap}']=scores
  print(gap,swap,scores)
idx={key(z):z for z in x};paired=[]
for z in x:
 if z['task']!='conflict' or z['gap']!=145:continue
 k=key(z);a=idx[k[:-1]+(0,)];u,v=ix[k[:-1]+(0,)],ix[k]
 paired.append(dict(pair=z['pair'],query=z['query'],swap=z['swap'],word_change_lo=z['good']['lo']-a['good']['hi'],word_change_hi=z['good']['hi']-a['good']['lo'],token_change=v['good_p']-u['good_p']))
print('paired changes',paired)
print('max remainder',max(z[k]['remainder'] for z in x for k in ('good','bad')))
print('total word event positive delta',sum(z['word_change_lo']>0 for z in paired),'negative',sum(z['word_change_hi']<0 for z in paired),'mean',s.mean(z['word_change_lo'] for z in paired),s.mean(z['word_change_hi'] for z in paired))
(root/'word_summary.json').write_text(json.dumps(dict(aggregates=out,paired_changes=paired,max_remainder=max(z[k]['remainder'] for z in x for k in ('good','bad'))),indent=2)+'\n')
