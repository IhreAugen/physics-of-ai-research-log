import os,sys,json,time,math,itertools,hashlib,re
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_num_threads(6);torch.manual_seed(0)
root=Path(__file__).resolve().parent
tok=AutoTokenizer.from_pretrained(root/'model',local_files_only=True)
sysmsg='Answer the question with only the requested word. No explanation.'
obj=[('apple','pear'),('guitar','piano'),('tiger','rabbit'),('hammer','spoon')]
countries=[('France','Paris','Italy','Rome'),('Japan','Tokyo','China','Beijing'),('Germany','Berlin','Spain','Madrid'),('England','London','Greece','Athens')]
def candidates(w):
    return sorted(set(ids[0] for s in {w,w.lower(),w.title()} for lead in ('',' ') if len(ids:=tok.encode(lead+s,add_special_tokens=False))==1))
def enc(msg):
    msgs=[{'role':'system','content':sysmsg},{'role':'user','content':msg}]
    return tok.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)
prefix=tok.apply_chat_template([{'role':'system','content':sysmsg}],tokenize=True,add_generation_prompt=False)
panel=[];rejected=[]
for task, pairs in [('literal',obj),('implicit',countries),('conflict',countries)]:
  for index,pair in enumerate(pairs):
    if task=='literal': keys=['A','B']; words=list(pair)
    elif task=='implicit': keys=['Alice','Bob']; places=[pair[0],pair[2]]; words=[pair[1],pair[3]]
    else: keys=[pair[0],pair[2]]; words=[pair[1],pair[3]]
    c=[candidates(w) for w in words]
    if not all(c) or set(c[0])&set(c[1]): rejected.append([task,index,pair,c]);continue
    for swap,order,query in itertools.product(range(2),repeat=3):
      mapping=[swap,1-swap]; correct=mapping[query]
      if task=='literal':
        rec=[f'Box {k} contains the {words[j]}.' for k,j in zip(keys,mapping)]
        question=f'Which object is in Box {keys[query]}?'
      elif task=='implicit':
        rec=[f'{k} lives in the capital city of {places[j]}.' for k,j in zip(keys,mapping)]
        question=f'Which city does {keys[query]} live in?'
      else:
        rec=[f'In a fictional world, the capital of {k} is {words[j]}.' for k,j in zip(keys,mapping)]
        question=f'In that fictional world, what is the capital of {keys[query]}?'
      msg=' '.join(rec[::(-1 if order else 1)])+'\n'+question
      ids=enc(msg); assert ids[:len(prefix)]==prefix
      if task=='implicit': assert all(re.search(r'\b'+re.escape(w)+r'\b',msg,re.I) is None for w in words)
      panel.append(dict(task=task,pair=index,swap=swap,order=order,query=query,text=msg,ids=ids,prefix=len(prefix),correct=words[correct],wrong=words[1-correct],good=c[correct],bad=c[1-correct]))
frozen=dict(checkpoint='7ae557604adf67be50417f59c2c2f167def9a775',system=sysmsg,panel=panel,rejected=rejected)
(root/'frozen.json').write_text(json.dumps(frozen,indent=2)+'\n')
print('frozen',len(panel),'rejected',rejected,'sha256',hashlib.sha256((root/'frozen.json').read_bytes()).hexdigest(),flush=True)
model=AutoModelForCausalLM.from_pretrained(root/'model',local_files_only=True,torch_dtype=torch.float32,attn_implementation='eager').eval()
def batch_logits(rows,gap,block,explicit=True):
    L=max(len(r['ids']) for r in rows); B=len(rows)
    ids=torch.full((B,L),tok.pad_token_id,dtype=torch.long); valid=torch.zeros((B,L),dtype=torch.bool); pos=torch.zeros_like(ids); pre=torch.zeros_like(valid)
    for b,r in enumerate(rows):
        n=len(r['ids']);start=L-n;ids[b,start:]=torch.tensor(r['ids']);valid[b,start:]=True;p=torch.arange(n);p[r['prefix']:]+=gap;pos[b,start:]=p;pre[b,start:start+r['prefix']]=True
    if explicit:
        t=torch.arange(L);allowed=(t[:,None]>=t[None,:])[None,:,:]&valid[:,None,:]
        if block: allowed=allowed&~((valid&~pre)[:,:,None]&pre[:,None,:])
        # Keep unused left-pad query rows finite.
        allowed|=(~valid)[:,:,None]&torch.eye(L,dtype=torch.bool)[None,:,:]
        mask=torch.zeros((B,1,L,L),dtype=torch.float32);mask.masked_fill_(~allowed[:,None,:,:],torch.finfo(torch.float32).min)
    else:
        assert not block;mask=valid.long()
    with torch.inference_mode():
        return model(input_ids=ids,attention_mask=mask,position_ids=pos,use_cache=False,logits_to_keep=1).logits[:,0,:].float()
def probs(logits,r):
    p=logits.softmax(-1);g=float(p[r['good']].sum());w=float(p[r['bad']].sum());top=int(p.argmax())
    return dict(good_p=g,bad_p=w,other_p=1-g-w,log_odds=math.log(max(g,1e-40)/max(w,1e-40)),top1_correct=top in r['good'],top1_token=tok.decode([top]),top1_p=float(p[top]))
if __name__=="__main__":
    test=[panel[0],panel[len(panel)//2],panel[-1]]
    a=batch_logits(test,0,False,False); b=batch_logits(test,0,False,True)
    c=torch.cat([batch_logits([r],0,False,True) for r in test])
    guard={'explicit_vs_2d_logit':float((a-b).abs().max()),'batch_vs_single_logit':float((b-c).abs().max()),'explicit_vs_2d_prob':float((a.softmax(-1)-b.softmax(-1)).abs().max()),'batch_vs_single_prob':float((b.softmax(-1)-c.softmax(-1)).abs().max())}
    print('guard',guard,flush=True);assert max(guard['explicit_vs_2d_logit'],guard['batch_vs_single_logit'])<.03 and max(guard['explicit_vs_2d_prob'],guard['batch_vs_single_prob'])<.001
    prior=[]
    for j,(c1,w1,c2,w2) in enumerate(countries):
        for k,(country,good,bad) in enumerate([(c1,w1,w2),(c2,w2,w1)]):
            a,b=candidates(good),candidates(bad)
            if not a or not b or set(a)&set(b):continue
            msg=f'What is the capital of {country}?'
            rr=dict(ids=enc(msg),prefix=len(prefix),good=a,bad=b)
            prior.append(dict(pair=j,query=k,country=country,answer=good,**probs(batch_logits([rr],0,False)[0],rr)))
    (root/'prior.json').write_text(json.dumps(prior,indent=2)+'\n')
    print('prior',prior,flush=True)
    results=[]
    start=time.time()
    for gap,block in itertools.product([0,32,145],[False,True]):
        for i in range(0,len(panel),8):
            rows=panel[i:i+8];logits=batch_logits(rows,gap,block)
            for r,l in zip(rows,logits):
                results.append({**{k:r[k] for k in ['task','pair','swap','order','query']},'gap':gap,'block':block,**probs(l,r)})
        print('carrier',gap,block,'elapsed',round(time.time()-start,2),flush=True)
        (root/'results.json').write_text(json.dumps(dict(guard=guard,results=results,elapsed=time.time()-start,complete=False),indent=2)+'\n')
    (root/'results.json').write_text(json.dumps(dict(guard=guard,results=results,elapsed=time.time()-start,complete=True),indent=2)+'\n')
