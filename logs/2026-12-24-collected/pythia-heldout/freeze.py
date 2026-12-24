from tokenizers import Tokenizer
from itertools import product
import json,hashlib
tok=Tokenizer.from_file("tokenizer.json")
enc=lambda s: tok.encode(s, add_special_tokens=False).ids
pairs=[("Japan","Tokyo","France","Paris"),("Germany","Berlin","Spain","Madrid"),("Canada","Ottawa","Australia","Canberra"),("Greece","Athens","Egypt","Cairo"),("Norway","Oslo","Sweden","Stockholm"),("China","Beijing","Russia","Moscow"),("Ireland","Dublin","Portugal","Lisbon"),("Finland","Helsinki","Denmark","Copenhagen")]
prefixes={"short":"Context:\n","long":"Answer the question based on the context below. Keep the answer short.\nContext:\n"}
panels=[]; exclusions=[]
for a,ca,b,cb in pairs:
    if any(len(enc(" "+s))!=1 for s in [a,ca,b,cb]):
        exclusions.append([a,b,"country/capital tokenization",[(s,enc(" "+s)) for s in [a,ca,b,cb]]]);continue
    answers=[enc(" "+ca)[0],enc(" "+cb)[0]]
    for fmt,prefix in prefixes.items():
        rows=[]
        for mapping,order,query in product(range(2),repeat=3):
            names=["Alice","Bob"]; cs=[a,b][::(-1 if mapping else 1)]
            rec="\n".join(f"{names[i]} lives in the capital city of {cs[i]}." for i in ([1,0] if order else [0,1]))
            q=names[query]
            suffix=f"\nQuestion: Which city does {q} live in?\nAnswer: {q} lives in the city of"
            prompt=prefix+rec+suffix
            ids=enc(prompt); p=len(enc(prefix)); end=len(enc(prefix+rec))
            if ids[:p]!=enc(prefix) or ids[:end]!=enc(prefix+rec) or any(z in ids for z in answers) or any(s.lower() in prompt.lower() for s in [ca,cb]) or any(enc(prompt+" "+s)!=ids+[v] for s,v in zip([ca,cb],answers)):
                exclusions.append([a,b,fmt,"alignment or answer present",mapping,order,query]);rows=[];break
            rows.append(dict(mapping=mapping,order=order,query=query,ids=ids,correct=answers[mapping^query],wrong=answers[1^(mapping^query)],prefix=p,end=end,text=prompt))
        if len(rows)==8 and len({(len(r['ids']),r['prefix'],r['end']) for r in rows})==1:
            panels.append(dict(pair=[a,b],format=fmt,rows=rows))
        elif rows:exclusions.append([a,b,fmt,"length mismatch"])
data={"panels":panels,"exclusions":exclusions,"fixed_delta":145,"candidate_terminators":[".","\n",",",";"],"india_excluded":"New Delhi not Delhi, pre-inference"}
open("frozen.json","w").write(json.dumps(data,indent=2))
print("panels",[(x["pair"],x["format"],len(x['rows'][0]['ids']),x['rows'][0]['prefix'],x['rows'][0]['end']) for x in panels],"exclusions",exclusions)
print("sha",hashlib.sha256(open("frozen.json","rb").read()).hexdigest())
