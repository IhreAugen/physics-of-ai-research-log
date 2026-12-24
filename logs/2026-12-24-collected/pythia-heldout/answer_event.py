# Fixed token-level terminated-answer event, first preregistered country pair and both formats.
# This does not cover all semantic paraphrases or tokenizer-equivalent token strings.
from replay import *
def score_endpoint_seq(x):
    return m.embed_out(m.gpt_neox.final_layer_norm(x[:,-2:,:]))
def pair_margin(logits,rows,term):
    # paired branches [correct candidate for each row, wrong for each row]
    N=len(rows)
    C=torch.tensor([r['correct'] for r in rows]+[r['wrong'] for r in rows])
    idx=torch.arange(2*N)
    first=logits[:,0,:].log_softmax(-1)[idx,C]
    tail=logits[:,1,:].log_softmax(-1)[:,term].logsumexp(-1)
    return (first[:N]-first[N:]).numpy(), (first[:N]+tail[:N]-first[N:]-tail[N:]).numpy(), tail.numpy()
@torch.inference_mode()
def test(p):
    rows=p['rows']; N=len(rows);P=rows[0]['prefix'];E=rows[0]['end']
    term=sorted({tok.encode(s,add_special_tokens=False).ids[0] for s in [".","\n",",",";"] if len(tok.encode(s,add_special_tokens=False).ids)==1})
    assert len(term)==4
    out=[]
    for start in [0,4]:
        rs=rows[start:start+4];n=len(rs)
        ids=torch.tensor([r['ids']+[r['correct']] for r in rs]+[r['ids']+[r['wrong']] for r in rs])
        emb=m.gpt_neox.embed_in(ids)
        a,af,_=run(emb,P,E,0,stop=2);b,bf,_=run(emb,P,E,145,stop=2)
        p0,_,s0=run(emb,P,E,0,stop=2,kinds="mix",donors=bf)
        p1,_,s1=run(emb,P,E,145,stop=2,kinds="mass",donors=af)
        assert float((s0[0]-s1[0]).abs().max())<.002
        # native prefixes and both reciprocal states continued under common geometry
        q=torch.cat([p0,p1],0)
        B=[]
        for D in (0,145):
            y,_,_=run(q,P,E,D,start=2)
            l=score_endpoint_seq(y)
            base=pair_margin(l[:2*n],rs,term)
            alt=pair_margin(l[2*n:],rs,term)
            B.append((alt[0]-base[0],alt[1]-base[1],base,alt))
        for i,r in enumerate(rs):
            x,z=B[0][0][i],B[1][0][i]; xx,zz=B[0][1][i],B[1][1][i]
            out.append(dict(mapping=r['mapping'],order=r['order'],query=r['query'],
                first_near=float(x),first_far=float(z),event_near=float(xx),event_far=float(zz),
                first_flip=bool(x*z<0 and min(abs(x),abs(z))>.05),
                event_flip=bool(xx*zz<0 and min(abs(xx),abs(zz))>.05)))
    return out
if __name__=='__main__':
    f=json.load(open('frozen.json')); prev=json.load(open('results.json'))['panels']; res=[]
    for p in f['panels'][:2]:
        rows=test(p); reference=next(r for r in prev if r['pair']==p['pair'] and r['format']==p['format'])
        gap=max(abs(r['first_'+g]-ref[g+'_contrast']) for r,ref in zip(rows,reference['rows']) for g in ['near','far'])
        assert gap<.01, gap
        res.append(dict(pair=p['pair'],format=p['format'],guard=float(gap),rows=rows))
        print(p['format'],gap,sum(r['first_flip'] for r in rows),sum(r['event_flip'] for r in rows),flush=True)
        Path('answer_event_results.json').write_text(json.dumps(res,indent=2))
