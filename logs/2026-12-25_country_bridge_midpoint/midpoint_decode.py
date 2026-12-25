# Predeclared whole-answer check: fresh forward per generated token, patch original prompt positions only.
import sys,json,re,time
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'2026-12-24_word_event'))
import torch
from gate import model,tok
rows=json.load(open(R/'frozen_bridge.json'));data=json.load(open(R/'midpoint_results.json'));assert len(data['results'])==32
D={(x['pair'],x['swap'],x['query'],x['condition']):x for x in rows if x['condition'] in ('assistant_correct','assistant_alt')};keys=sorted({k[:3] for k in D});P=52;T=56;L=data['layer'];layer=model.model.layers[L]
M={(x['pair'],x['swap'],x['query'],x['reverse']):x for x in data['results']}
stop={tok.eos_token_id,151643,151645}

def forward(ids,patch=None,save=False):
 B,N=ids.shape;pos=torch.arange(N).expand_as(ids);mask=torch.zeros((B,1,N,N),dtype=torch.float32).masked_fill_(~torch.ones((N,N),dtype=torch.bool).tril()[None,None,:,:],torch.finfo(torch.float32).min); hs=[]
 def hook(mod,args,kwargs):
  x=args[0] if args else kwargs['hidden_states']
  if save:hs.append(x.detach().clone())
  if patch is not None:
   y=patch(x)
   if args:return (y,)+args[1:],kwargs
   return args,{**kwargs,'hidden_states':y}
 h=layer.register_forward_pre_hook(hook,with_kwargs=True)
 try:
  with torch.inference_mode():z=model(input_ids=ids,position_ids=pos,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,0,:].float()
 finally:h.remove()
 return z,hs[0] if save else None

def scores(z,r,rev):
 p=z.double().softmax(-1);good=float(p[r['good']].sum());bad=float(p[r['bad']].sum());return (bad,good) if rev else (good,bad)
res=[];guards=[];st=time.time()
for start in range(0,len(keys),4):
 ks=keys[start:start+4];c=[D[k+('assistant_correct',)] for k in ks];a=[D[k+('assistant_alt',)] for k in ks];B=len(ks)
 _,states=forward(torch.tensor([x['ids'] for x in c+a]),save=True);hc,ha=states.split(B)
 for rev,(rec,hr,hd) in enumerate([(c,hc,ha),(a,ha,hc)]):
  plans=[('identity',hr,slice(P,T)),('bridge',hd,slice(P,P+1)),('suffix',hd,slice(P+1,T)),('full',hd,slice(P,T))]
  def patch(x):
   y=x.clone()
   for j,(_,s,sl) in enumerate(plans):y[j*B:(j+1)*B,sl]=s[:,sl]
   return y
  ids=torch.tensor([x['ids'] for x in rec*len(plans)]);gen=[[] for x in range(B*len(plans))];end=[False]*len(gen)
  for step in range(8):
   z,_=forward(ids,patch=patch);new=z.argmax(-1)
   if step==0:
    for j,(case,_,_) in enumerate(plans):
     for i,k in enumerate(ks):
      p,q=scores(z[j*B+i],rec[i],rev);old=M[k+(rev,)][case];err=max(abs(p-old['recipient']),abs(q-old['donor']));assert err<.001,(k,rev,case,err);guards.append(err)
   for i,token in enumerate(new.tolist()):
    if end[i]:continue
    if token in stop:end[i]=True
    else:gen[i].append(token)
   if all(end):break
   ids=torch.cat([ids,new[:,None]],dim=1)
  for j,(case,_,_) in enumerate(plans):
   for i,k in enumerate(ks):
    r=rec[i];s=tok.decode(gen[j*B+i],skip_special_tokens=True); recipient,donor=(r['wrong'],r['correct']) if rev else (r['correct'],r['wrong']);aa=bool(re.search(r'\b'+re.escape(recipient)+r'\b',s,re.I));bb=bool(re.search(r'\b'+re.escape(donor)+r'\b',s,re.I));res.append(dict(pair=k[0],swap=k[1],query=k[2],reverse=rev,case=case,recipient=recipient,donor=donor,decoded=s,tokens=gen[j*B+i],ended=end[j*B+i],label='both' if aa and bb else 'recipient' if aa else 'donor' if bb else 'neither'))
 print('completed',len(res),'elapsed',time.time()-st,'max replay difference',max(guards),flush=True)
 (R/'midpoint_decode_results.json').write_text(json.dumps(dict(guards=guards,results=res),indent=2)+'\n')
