import json,re,copy,itertools,hashlib
from decode_util import decode_batch,guards
from gate import panel,root,enc,countries,batch_logits,probs,tok
rows=[]
for r in panel:
 if r['task']!='implicit' or r['order']!=0:continue
 c1,w1,c2,w2=countries[r['pair']];places=[c1,c2];words=[w1,w2];mapping=[r['swap'],1-r['swap']]
 for form in ('direct','parenthetical'):
    rec=[f'{k} lives in {words[j]}.' if form=='direct' else f'{k} lives in the capital city of {places[j]} ({words[j]}).' for k,j in zip(('Alice','Bob'),mapping)]
    msg=' '.join(rec)+'\n'+r['text'].split('\n')[-1]
    rows.append(dict(r,form=form,text=msg,ids=enc(msg)))
(root/'matched_frozen.json').write_text(json.dumps(rows,indent=2)+'\n')
print('matched frozen',len(rows),hashlib.sha256((root/'matched_frozen.json').read_bytes()).hexdigest(),flush=True)
out=[]
for i in range(0,len(rows),8):
    batch=rows[i:i+8]
    raw=batch_logits(batch,0,False);gen,done=decode_batch(batch,0,False,i==0)
    for r,logit,g,end in zip(batch,raw,gen,done):
        s=tok.decode(g,skip_special_tokens=True)
        a=bool(re.search(r'\b'+re.escape(r['correct'])+r'\b',s,re.I));b=bool(re.search(r'\b'+re.escape(r['wrong'])+r'\b',s,re.I))
        out.append(dict(**{k:r[k] for k in ['pair','swap','query','form','correct','wrong','text']},decoded=s,ended=end,label='correct-only' if a and not b else 'wrong-only' if b and not a else 'both' if a else 'neither',**probs(logit,r)))
    print('matched',len(out),flush=True)
    (root/'matched_control_results.json').write_text(json.dumps(dict(guards=guards,results=out),indent=2)+'\n')
