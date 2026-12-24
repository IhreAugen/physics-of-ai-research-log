import os,sys,json,math,time
import torch
import numpy as np
from transformers import GPTNeoXForCausalLM
from tokenizers import Tokenizer
from pathlib import Path
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
torch.manual_seed(20261223)
m=GPTNeoXForCausalLM.from_pretrained(".",local_files_only=True,torch_dtype=torch.float32,attn_implementation="eager").eval()
tok=Tokenizer.from_file("tokenizer.json")
config=m.config
H=config.num_attention_heads; K=config.hidden_size//H; RD=int(K*config.rotary_pct)
def rot(x,pos):
    inv=1.0/(config.rotary_emb_base**(torch.arange(0,RD,2,dtype=x.dtype)/RD))
    phases=pos[:,None]*inv[None,:]
    phi=torch.cat([phases,phases],dim=-1).view(1,1,len(pos),RD)
    v=x[...,:RD]; half=RD//2; r=torch.cat([-v[...,half:],v[...,:half]],dim=-1)
    return torch.cat([v*phi.cos()+r*phi.sin(),x[...,RD:]],dim=-1)
def mask(T,P,E):
    a=torch.arange(T); allow=a[:,None]>=a[None,:];allow[E:,:P]=False
    return allow[None,None]
def scores(layer,x,P,E,delta,canonical=True):
    B,T,D=x.shape
    h=layer.input_layernorm(x)
    q,k,v=layer.attention.query_key_value(h).view(B,T,H,3*K).transpose(1,2).split(K,dim=-1)
    pos=torch.arange(T); shift=pos.clone();shift[P:]+=delta
    a=(rot(q,shift)@rot(k,shift).transpose(-1,-2))/math.sqrt(K)
    if canonical and delta:
        a[:,:,P:,P:]=(rot(q,pos)@rot(k,pos).transpose(-1,-2))[:,:,P:,P:]/math.sqrt(K)
    a=a.masked_fill(~mask(T,P,E),float("-inf"))
    return a,v
def fwd(layer,x,P,E,delta,kind=None,donor=None,canonical=True):
    a,v=scores(layer,x,P,E,delta,canonical)
    w=a.softmax(-1)
    pre=a[:,:,P:E,:P]; Z=w[:,:,P:E,:P].sum(-1,keepdim=True)
    mix=pre.softmax(-1)
    factors=(Z,mix)
    if kind:
        dmass,dmix=donor
        mass=dmass if kind in ("mass","both") else Z
        mu=dmix if kind in ("mix","both") else mix
        body=a[:,:,P:E,P:].softmax(-1)
        w[:,:,P:E,:]=torch.cat([mass*mu,(1-mass)*body],-1)
    att=(w@v).transpose(1,2).reshape(x.shape)
    x=x+layer.attention.dense(att)+layer.mlp(layer.post_attention_layernorm(x))
    return x, factors
def endpoint(x):
    return m.embed_out(m.gpt_neox.final_layer_norm(x[:,-1,:]))
def run(x,P,E,delta,start=0,stop=24,kinds=None,donors=None):
    fac=[];states=[]
    for j in range(start,stop):
        x,f=fwd(m.gpt_neox.layers[j],x,P,E,delta,kind=None if kinds is None else kinds,donor=None if donors is None else donors[j],canonical=True)
        fac.append(f);states.append(x)
    return x,fac,states
def margins(logit,correct,wrong):
    i=torch.arange(len(correct));return (logit[i,correct]-logit[i,wrong]).cpu().numpy()
def official(ids,P,E,delta):
    T=ids.shape[1]; pos=torch.arange(T);pos[P:]+=delta
    am=torch.zeros((1,1,T,T),dtype=torch.float32).masked_fill(~mask(T,P,E),torch.finfo(torch.float32).min)
    return m(input_ids=ids,position_ids=pos.unsqueeze(0),attention_mask=am,use_cache=False).logits[:,-1,:]
def batch_test(rows):
    ids=torch.tensor([r['ids'] for r in rows]); P=rows[0]['prefix'];E=rows[0]['end']
    correct=torch.tensor([r['correct'] for r in rows]);wrong=torch.tensor([r['wrong'] for r in rows])
    emb=m.gpt_neox.embed_in(ids)
    near,nf,ns=run(emb,P,E,0);far,ff,fs=run(emb,P,E,145)
    nlog,flog=endpoint(near),endpoint(far)
    # compare both official mask endpoints first row
    err=[float((nlog[:1]-official(ids[:1],P,E,0)).abs().max()),float((flog[:1]-official(ids[:1],P,E,145)).abs().max())]
    # Two matched first layer states. Keep these intervention paths through layer 1 only.
    q0,_,qa=run(emb,P,E,0,stop=2,kinds="mix",donors=ff)
    q1,_,qb=run(emb,P,E,145,stop=2,kinds="mass",donors=nf)
    l0err=float((qa[0]-qb[0]).abs().max())
    # joint donor clamp guard throughout: combine both factors from appropriate native carriers.
    mixed=[(n[0],f[1]) for n,f in zip(nf,ff)]
    b0,_,bs=run(emb,P,E,0,kinds="both",donors=mixed)
    b1,_,bt=run(emb,P,E,145,kinds="both",donors=mixed)
    full_guard=max(float((a-b).abs().max()) for a,b in zip(bs,bt))
    # common downstream geometry, both states concatenated in batch
    v=torch.cat([q0,q1],dim=0); n=len(rows)
    y0,_,_=run(v,P,E,0,start=2); y1,_,_=run(v,P,E,145,start=2)
    z0,z1=endpoint(y0),endpoint(y1)
    a0,b0=z0[:n],z0[n:];a1,b1=z1[:n],z1[n:]
    vals=[]
    for i,r in enumerate(rows):
        c,w=int(correct[i]),int(wrong[i])
        def mar(t):return float(t[i,c]-t[i,w])
        nn,fn=mar(nlog),mar(flog)
        d0,d1=mar(b0)-mar(a0),mar(b1)-mar(a1)
        vals.append(dict(mapping=r['mapping'],order=r['order'],query=r['query'],native_near=nn,native_far=fn,
            near_contrast=d0,far_contrast=d1,flip=(d0*d1<0 and min(abs(d0),abs(d1))>.05),
            layer1_record_diff=float((q1[i,P:E]-q0[i,P:E]).abs().max()),
            top_near=int(nlog[i].argmax())==c,top_far=int(flog[i].argmax())==c,
            candidate_mass_near=float(nlog[i].softmax(0)[[c,w]].sum()),candidate_mass_far=float(flog[i].softmax(0)[[c,w]].sum())))
    return vals,dict(endpoint=err,layer0=l0err,full_guard=full_guard)
@torch.inference_mode()
def main():
    dat=json.load(open("frozen.json")); allrows=[]; start=time.monotonic()
    for p in dat['panels']:
        rows,guards=batch_test(p['rows'])
        print(p['pair'],p['format'],guards,flush=True)
        if max(guards['endpoint'])>.01 or guards['layer0']>.002 or guards['full_guard']>.002:
            print("FAILED GUARD",flush=True);raise AssertionError(guards)
        nn=[r['native_near'] for r in rows];ff=[r['native_far'] for r in rows]
        strong=np.mean(nn)>.5 and np.mean(ff)>.5 and sum(x>0 for x in nn)>=6 and sum(x>0 for x in ff)>=6
        out=dict(pair=p['pair'],format=p['format'],strong=bool(strong),rows=rows,guards=guards)
        print("RESULT", np.mean(nn),np.mean(ff),strong,sum(r['flip'] for r in rows),flush=True)
        allrows.append(out)
        Path("results.json").write_text(json.dumps(dict(panels=allrows,seconds=time.monotonic()-start),indent=2))
    print("DONE",time.monotonic()-start)
if __name__=="__main__":main()
