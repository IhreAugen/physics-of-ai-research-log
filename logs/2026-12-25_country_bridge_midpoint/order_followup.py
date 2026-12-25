import sys,json,re,hashlib,time
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'2026-12-24_word_event'))
from gate import panel,countries,enc,prefix,tok,candidates,probs,batch_logits
from decode_util import decode_batch,guards
rows=[]
for r in panel:
 if r['task']!='implicit' or r['order']!=1:continue
 a,ac,b,bc=countries[r['pair']];co,alt=[(a,b),(b,a)][r['swap']^r['query']]; name=['Alice','Bob'][r['query']];story,q=r['text'].split('\n')
 for cond in ['order1_base','order1_country']:
  msg=r['text'] if cond.endswith('base') else story+'\nWhich country does '+name+' live in?';good,bad=(r['correct'],r['wrong']) if cond.endswith('base') else (co,alt)
  z=dict(r,condition=cond,text=msg,ids=enc(msg),correct=good,wrong=bad,good=candidates(good),bad=candidates(bad),country_correct=co,country_alt=alt,city_correct=r['correct'],city_alt=r['wrong']);assert z['good'] and z['bad'] and not set(z['good'])&set(z['bad']);rows.append(z)
assert len(rows)==32
f=R/'order_frozen.json';s=json.dumps(rows,indent=2)+'\n'
if f.exists():assert f.read_text()==s
else:f.write_text(s)
print('frozen',len(rows),hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
if sys.argv[1]=='freeze':sys.exit()
out=[]
for cond in ['order1_base','order1_country']:
 rs=[x for x in rows if x['condition']==cond]
 for k in range(0,len(rs),8):
  b=rs[k:k+8]; raw=batch_logits(b,0,False);gen,done=decode_batch(b,0,False,k==0)
  for r,logit,ids,end in zip(b,raw,gen,done):
   ss=tok.decode(ids,skip_special_tokens=True);h={k:bool(re.search(r'\b'+re.escape(r[k])+r'\b',ss,re.I)) for k in ('country_correct','country_alt','city_correct','city_alt')};h['target_correct']=bool(re.search(r'\b'+re.escape(r['correct'])+r'\b',ss,re.I));h['target_alt']=bool(re.search(r'\b'+re.escape(r['wrong'])+r'\b',ss,re.I));out.append(dict(**{k:r[k] for k in ['condition','order','pair','query','swap','text','correct','wrong','country_correct','country_alt','city_correct','city_alt']},n_tokens=len(r['ids']),decoded=ss,generated=ids,ended=end,hits=h,**probs(logit,r)))
 (R/'order_results.json').write_text(json.dumps(out,indent=2)+'\n');print('completed',cond,len(out),flush=True)
(R/'order_guards.json').write_text(json.dumps(guards,indent=2)+'\n')
