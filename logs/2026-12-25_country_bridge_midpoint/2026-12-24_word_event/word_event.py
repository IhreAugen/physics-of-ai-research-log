import heapq,json,re,itertools,time,sys
import numpy as np
from collections import defaultdict
from functools import lru_cache
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
from gate import panel,batch_logits,tok,root,enc,prefix,countries
decoder={v:k for k,v in bytes_to_unicode().items()}
special=set(tok.all_special_ids)
vocab=tok.get_vocab()
by_first=defaultdict(list)
bytes_by_id={}
for t,i in vocab.items():
    if i in special:continue
    try: b=bytes(decoder[c] for c in t)
    except KeyError:continue
    if b:
        by_first[b[0]].append((i,b));bytes_by_id[i]=b
bound=set(b' \t\r\n.,;:!?)]}')
boundary_ids=[i for i,b in bytes_by_id.items() if b[0] in bound]+[tok.eos_token_id]
assert len(boundary_ids)==len(set(boundary_ids))
@lru_cache(None)
def variants(w):
    return tuple(sorted({(lead+s).encode() for s in {w,w.lower(),w.title()} for lead in ('',' ')}))
@lru_cache(None)
def branches(w,prefix_bytes):
    terminal=set();advance={}
    first=set()
    for tar in variants(w):
        if not tar.startswith(prefix_bytes):continue
        rest=tar[len(prefix_bytes):]
        if not rest:
            terminal.update(boundary_ids)
        else:first.add(rest[0])
    for c in first:
        for i,b in by_first[c]:
            s=prefix_bytes+b
            for tar in variants(w):
                if tar.startswith(s):advance[i]=s
                elif s.startswith(tar) and len(s)>len(tar) and s[len(tar)] in bound:terminal.add(i)
    assert not terminal.intersection(advance)
    return tuple(sorted(terminal)),tuple(sorted(advance.items()))
# Strong tokenizer guard: actual decoded ASCII equals reconstructed bytes for all prefix-continuation tokens.
for w in sorted({r['correct'] for r in panel}|{r['wrong'] for r in panel}):
    for tar in variants(w):
        for k in range(len(tar)+1):
            for i,b in branches(w,tar[:k])[1]:
                assert tok.decode([i],clean_up_tokenization_spaces=False).encode()==bytes_by_id[i],(i,tok.decode([i]),bytes_by_id[i])
def evaluate(rows,gap,max_nodes=24,threshold=1e-5):
    # Each (prompt, word) is an independent branch-and-bound tree; root reused.
    trees=[]
    for r in rows:
        for w in [r['correct'],r['wrong']]:
            trees.append(dict(row=r,word=w,queue=[(-1.,(),b'')],lo=0.,pruned=0.,nodes=0))
    while True:
        work=[]; keys={};req=[]
        for tr in trees:
            if tr['nodes']>=max_nodes or not tr['queue']:continue
            neg,ids,b=heapq.heappop(tr['queue']);m=-neg
            tr['nodes']+=1
            k=(tuple(tr['row']['ids']),ids)
            if k not in keys:
                keys[k]=len(req);req.append({**tr['row'],'ids':list(k[0])+list(ids)})
            work.append((tr,m,ids,b,keys[k]))
        if not work:break
        pp=[]
        for i in range(0,len(req),8):
            pp.extend(batch_logits(req[i:i+8],gap,False).double().softmax(-1).numpy())
        for tr,m,ids,b,k in work:
            p=pp[k];term,adv=branches(tr['word'],b)
            tr['lo']+=m*float(p[list(term)].sum()) if term else 0.
            for i,s in adv:
                mass=m*float(p[i])
                if mass<threshold:tr['pruned']+=mass
                else:heapq.heappush(tr['queue'],(-mass,ids+(i,),s))
    out=[]
    for tr in trees:
        rem=tr['pruned']+sum(-v[0] for v in tr['queue'])
        out.append(dict(word=tr['word'],lo=tr['lo'],hi=min(1,tr['lo']+rem),remainder=rem,nodes=tr['nodes']))
    return [dict(good=out[j],bad=out[j+1]) for j in range(0,len(out),2)]
def main():
    pri=[]
    for j,(c1,w1,c2,w2) in enumerate(countries):
        for k,(country,good,bad) in enumerate([(c1,w1,w2),(c2,w2,w1)]):
            msg=f'What is the capital of {country}?'
            pri.append(dict(task='prior',pair=j,query=k,swap=0,order=0,ids=enc(msg),prefix=len(prefix),correct=good,wrong=bad))
    remaining='--remaining' in sys.argv
    out=json.loads((root/'word_event_results.json').read_text()) if remaining else []
    plan=([([r for r in panel if r['order']==0 and r['task']==task],g) for task in ('implicit','literal') for g in (0,145)] if remaining else [(pri,0)]+[([r for r in panel if r['order']==0 and r['task']=='conflict'],g) for g in (0,145)])
    for rows,gap in plan:
        for i in range(0,len(rows),8):
            batch=rows[i:i+8]
            e=evaluate(batch,gap)
            for r,v in zip(batch,e):
                assert v['good']['lo']+v['bad']['lo']<=1.00000001
                out.append({**{k:r[k] for k in ['task','pair','query','swap','order','correct','wrong']},'gap':gap,**v})
            (root/'word_event_results.json').write_text(json.dumps(out,indent=2)+'\n')
            print('word events',batch[0]['task'],gap,len(out),flush=True)
if __name__=='__main__':main()
