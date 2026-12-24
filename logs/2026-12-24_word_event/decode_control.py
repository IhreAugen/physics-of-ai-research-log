# Prespecified continuation diagnostic: both query/mapping, order=0, all retained panels.
# Greedy 8-token bound, case-insensitive complete candidate word, not a general semantic judge.
import json,re,time,torch
from gate import panel,batch_logits,tok,root,model
out=[];guards=[]
base=[r for r in panel if r['order']==0]
stops={tok.eos_token_id,151643,151645}
def decode_batch(rows,gap,block,check):
    B=len(rows);L=max(len(r['ids']) for r in rows)
    ids=torch.full((B,L),tok.pad_token_id,dtype=torch.long);valid=torch.zeros((B,L),dtype=torch.bool);pos=torch.zeros_like(ids);pre=torch.zeros_like(valid)
    for b,r in enumerate(rows):
        n=len(r['ids']);start=L-n;ids[b,start:]=torch.tensor(r['ids']);valid[b,start:]=True;p=torch.arange(n);p[r['prefix']:]+=gap;pos[b,start:]=p;pre[b,start:start+r['prefix']]=True
    t=torch.arange(L);allowed=(t[:,None]>=t[None,:])[None,:,:]&valid[:,None,:]
    if block:allowed=allowed&~((valid&~pre)[:,:,None]&pre[:,None,:])
    allowed|=(~valid)[:,:,None]&torch.eye(L,dtype=torch.bool)[None,:,:]
    mask=torch.zeros((B,1,L,L),dtype=torch.float32).masked_fill_(~allowed[:,None,:,:],torch.finfo(torch.float32).min)
    generated=[[] for r in rows];done=[False]*B;seq=[dict(r,ids=list(r['ids'])) for r in rows]
    with torch.inference_mode():
        x=model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=True,logits_to_keep=1)
        logits=x.logits[:,0,:].float();cache=x.past_key_values;last_pos=pos[:,-1:]
        for step in range(8):
            if check and step<3:
                ref=batch_logits(seq,gap,block)
                active=torch.tensor([not x for x in done])
                if active.any():
                    diff=float((ref[active].softmax(-1)-logits[active].softmax(-1)).abs().max())
                    assert diff<.001,diff
                    guards.append(dict(gap=gap,block=block,step=step,prob_max=diff))
            new=logits.argmax(-1)
            for j,k in enumerate(new.tolist()):
                if done[j]:continue
                if k in stops:done[j]=True;continue
                seq[j]['ids'].append(k);generated[j].append(k)
            if all(done) or step==7:break
            valid=torch.cat([valid,torch.ones((B,1),dtype=torch.bool)],dim=1);pre=torch.cat([pre,torch.zeros((B,1),dtype=torch.bool)],dim=1)
            ok=valid&~pre if block else valid
            mask=torch.zeros((B,1,1,valid.shape[1]),dtype=torch.float32).masked_fill_(~ok[:,None,None,:],torch.finfo(torch.float32).min)
            last_pos=last_pos+1
            x=model(input_ids=new[:,None],attention_mask=mask,position_ids=last_pos,past_key_values=cache,use_cache=True,logits_to_keep=1)
            logits=x.logits[:,0,:].float();cache=x.past_key_values
    return generated,done
for gap,block in [(0,False),(145,False),(0,True)]:
  for i in range(0,len(base),8):
    rows=base[i:i+8];generated,done=decode_batch(rows,gap,block,i==0)
    for r,gen,ended in zip(rows,generated,done):
      s=tok.decode(gen,skip_special_tokens=True)
      g=bool(re.search(r'\b'+re.escape(r['correct'])+r'\b',s,re.I))
      w=bool(re.search(r'\b'+re.escape(r['wrong'])+r'\b',s,re.I))
      out.append({**{k:r[k] for k in ['task','pair','swap','order','query','correct','wrong']},'gap':gap,'block':block,'decoded':s,'ids':gen,'ended':ended,'label':'correct-only' if g and not w else 'wrong-only' if w and not g else 'both' if g else 'neither'})
    (root/'decode_control.json').write_text(json.dumps(dict(guards=guards,results=out),indent=2)+'\n')
    print('decode',gap,block,len(out),flush=True)
