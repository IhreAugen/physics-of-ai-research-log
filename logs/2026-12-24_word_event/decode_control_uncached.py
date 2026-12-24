# Prespecified continuation diagnostic: both query/mapping, order=0, all retained panels.
# Greedy 8-token bound, case-insensitive complete candidate word, not a general semantic judge.
import json,re,time
from gate import panel,batch_logits,tok,root
out=[]
base=[r for r in panel if r['order']==0]
stops={tok.eos_token_id,151643,151645}
for gap,block in [(0,False),(145,False),(0,True)]:
  for i in range(0,len(base),8):
    rows=base[i:i+8]
    seq=[dict(r,ids=list(r['ids'])) for r in rows]; generated=[[] for r in rows];done=[False]*len(rows)
    for t in range(8):
      logits=batch_logits(seq,gap,block)
      new=logits.argmax(-1).tolist()
      for j,k in enumerate(new):
        if done[j]:continue
        if k in stops:done[j]=True;continue
        seq[j]['ids'].append(k);generated[j].append(k)
      if all(done):break
    for r,gen,ended in zip(rows,generated,done):
      s=tok.decode(gen,skip_special_tokens=True)
      g=bool(re.search(r'\b'+re.escape(r['correct'])+r'\b',s,re.I))
      w=bool(re.search(r'\b'+re.escape(r['wrong'])+r'\b',s,re.I))
      out.append({**{k:r[k] for k in ['task','pair','swap','order','query','correct','wrong']},'gap':gap,'block':block,'decoded':s,'ids':gen,'ended':ended,'label':'correct-only' if g and not w else 'wrong-only' if w and not g else 'both' if g else 'neither'})
  print('decode',gap,block,flush=True)
(root/'decode_control.json').write_text(json.dumps(out,indent=2)+'\n')
