import os, sys, json, math,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'2026-12-24_word_event'))
import torch
from gate import model,tok
from collections import defaultdict
rows=json.load(open(R/'frozen_bridge.json'))
d={ (x['pair'],x['swap'],x['query'],x['condition']):x for x in rows if x['condition'] in ('assistant_correct','assistant_alt','assistant_neutral')}
keys=sorted({k[:3] for k in d}); assert len(keys)==16
P=52; T=56; L=len(model.model.layers);idx=L//2; layer=model.model.layers[idx]; torch.manual_seed(0)
print('layers',L,'midpoint',idx,'site',P,flush=True)
# only canonical one-token candidate events, already strong for both native endpoints.
def tensors(rs):
 ids=torch.tensor([z['ids'] for z in rs]);assert ids.ndim==2 and ids.shape[1]==T
 pos=torch.arange(T).expand_as(ids);mask=torch.zeros((len(rs),1,T,T),dtype=torch.float32).masked_fill_(~torch.ones((T,T),dtype=torch.bool).tril()[None,None,:,:],torch.finfo(torch.float32).min)
 return ids,pos,mask

def forward(rs,patch=None,save=False):
 ids,pos,mask=tensors(rs); hs=[]
 def hook(mod,args,kwargs):
  if args: x=args[0]
  else:x=kwargs['hidden_states']
  if save:hs.append(x.detach().clone())
  if patch is not None:
   y=patch(x);assert y.shape==x.shape
   if args:return (y,)+args[1:],kwargs
   return args,{**kwargs,'hidden_states':y}
 handle=layer.register_forward_pre_hook(hook,with_kwargs=True)
 try:
  with torch.inference_mode():z=model(input_ids=ids,position_ids=pos,attention_mask=mask,use_cache=False,logits_to_keep=1).logits[:,0,:].float()
 finally:handle.remove()
 return z,hs[0] if save else None

def stat(z,r,reverse):
 p=z.double().softmax(-1);good=float(p[r['good']].sum());bad=float(p[r['bad']].sum());rec,don=(bad,good) if reverse else (good,bad)
 return dict(recipient=rec,donor=don,other=1-rec-don,margin=math.log(max(don,1e-40))-math.log(max(rec,1e-40)),top=tok.decode([int(z.argmax())]),top_is_donor=int(z.argmax()) in (r['good'] if reverse else r['bad']))

def compare(a,b):return dict(logit=float((a-b).abs().max()),prob=float((a.softmax(-1)-b.softmax(-1)).abs().max()))
allout=[];gg=[];st=time.time()
for k0 in range(0,len(keys),4):
 ks=keys[k0:k0+4];c=[d[k+('assistant_correct',)] for k in ks];a=[d[k+('assistant_alt',)] for k in ks];n=[d[k+('assistant_neutral',)] for k in ks]
 # same-answer donors: swap & query both flipped, both correct and alternate materials.
 cs=[d[(k[0],1-k[1],1-k[2],'assistant_correct')] for k in ks];as_=[d[(k[0],1-k[1],1-k[2],'assistant_alt')] for k in ks]
 for j in range(len(ks)):
  assert [i for i,(x,y) in enumerate(zip(c[j]['ids'],a[j]['ids'])) if x!=y]==[P]
  assert c[j]['ids'][P]==cs[j]['ids'][P] and a[j]['ids'][P]==as_[j]['ids'][P]
  assert c[j]['correct']==cs[j]['correct'] and a[j]['wrong']==as_[j]['wrong']
 log,states=forward(c+a+n+cs+as_,save=True);B=len(ks);lc,la,ln,lcs,las=log.split(B);hc,ha,hn,hcs,has=states.split(B)
 prefixdiff=float((hc[:,:P]-ha[:,:P]).abs().max());assert prefixdiff<2e-4
 for reverse,(rec,don,lr,ld,hr,hd,hs) in enumerate([(c,a,lc,la,hc,ha,hcs),(a,c,la,lc,ha,hc,has)]):
  results={};controls={}
  plans=[('identity',hr,slice(P,None)),('bridge',hd,slice(P,P+1)),('suffix',hd,slice(P+1,None)),('full',hd,slice(P,None)),('neutral_bridge',hn,slice(P,P+1)),('neutral_suffix',hn,slice(P+1,None)),('same_bridge',hs,slice(P,P+1)),('same_suffix',hs,slice(P+1,None))]
  # one larger batch by stacking 4 groups; max length and carrier identical
  for j0 in range(0,len(plans),4):
   chunk=plans[j0:j0+4]
   def patch(x):
    y=x.clone()
    for j,(_,s,sl) in enumerate(chunk):y[j*B:(j+1)*B,sl]=s[:,sl]
    return y
   z,_=forward(rec*len(chunk),patch)
   for j,(case,_,_) in enumerate(chunk):results[case]=z[j*B:(j+1)*B]
  for case,expected in [('identity',lr),('full',ld)]:
   g=compare(results[case],expected);assert g['logit']<.03 and g['prob']<.001,(case,g);controls[case]=g
  gg.append(dict(batch=k0,reverse=reverse,prefix_max=prefixdiff,**controls))
  for j,k in enumerate(ks):
   dd={case:stat(z[j],rec[j],reverse) for case,z in results.items()};dd['native']=stat(lr[j],rec[j],reverse);dd['native_donor']=stat(ld[j],rec[j],reverse); dd['interaction']=dd['full']['margin']-dd['bridge']['margin']-dd['suffix']['margin']+dd['native']['margin']
   allout.append(dict(pair=k[0],swap=k[1],query=k[2],reverse=reverse,correct=rec[j]['correct'],alternate=rec[j]['wrong'],**dd))
 print('completed',len(allout),'elapsed',time.time()-st,flush=True)
 (R/'midpoint_results.json').write_text(json.dumps(dict(layer=idx,num_layers=L,site=P,guards=gg,results=allout),indent=2)+'\n')
