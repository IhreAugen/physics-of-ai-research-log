import json,collections
from pathlib import Path
R=Path(__file__).resolve().parent
rows=json.load(open(R/'bridge_results.json')); rev=json.load(open(R/'order_results.json'))
rows=[r for r in rows if r['condition'] in ('base','country')]+rev
for r in rows:r['order']=int(r['condition'].startswith('order1_'))
def k(r):return r['pair'],r['swap'],r['query']
def correct(r):return r['ended'] and r['hits']['target_correct'] and not r['hits']['target_alt']
def alt(r):return r['ended'] and r['hits']['target_alt'] and not r['hits']['target_correct']
out={}
for task in ('base','country'):
 a,b=[{k(r):r for r in rows if r['condition']==c} for c in (task,'order1_'+task)]
 print(task)
 for o,d in enumerate([a,b]):
  for q in range(2):
   rs=[r for r in d.values() if r['query']==q];print('order',o,'query',q,'correct',sum(correct(r) for r in rs),'alt',sum(alt(r) for r in rs),'outputs',[r['decoded'] for r in rs]);
 out[task]=dict(correct_order0=sum(correct(r) for r in a.values()),correct_order1=sum(correct(r) for r in b.values()),transitions={str(k):v for k,v in collections.Counter((correct(a[x]),correct(b[x])) for x in a).items()},by_query={str((o,q)):sum(correct(r) for r in d.values() if r['query']==q) for o,d in enumerate([a,b]) for q in range(2)})
 for o,d in enumerate([a,b]):
  if task=='country':
   print('first record selected',sum((correct(r) if r['query']==o else alt(r)) for r in d.values()))
 print('paired',out[task]);
(R/'order_summary.json').write_text(json.dumps(out,indent=2)+'\n')
