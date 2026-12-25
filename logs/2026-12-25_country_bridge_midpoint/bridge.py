import sys, json, itertools, re, math, time, hashlib, copy
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PREV=ROOT/'2026-12-24_word_event'
sys.path.insert(0,str(PREV))
from gate import panel, countries, enc, tok, prefix, candidates, probs, batch_logits
from decode_util import decode_batch,guards
from word_event import evaluate
import torch

base=[r for r in panel if r['task']=='implicit' and r['order']==0]
assert len(base)==16
neutral_names=['unspecified','unknown','unlisted','undetermined','blank','none']

def row(r,condition,msg,good,bad,prefill='',orig=None):
    ids=enc(msg)+tok.encode(prefill,add_special_tokens=False)
    assert ids[:len(prefix)]==prefix
    rr=dict(r,condition=condition,text=msg,prefill=prefill,ids=ids,prefix=len(prefix),correct=good,wrong=bad,good=candidates(good),bad=candidates(bad))
    assert rr['good'] and rr['bad'] and not set(rr['good'])&set(rr['bad'])
    return rr
rows=[]; priors=[]
for r in base:
    a,ac,b,bc=countries[r['pair']];cc=[a,b];city=[ac,bc];i=r['swap']^r['query'];co,alt=cc[i],cc[1-i];good,bad=city[i],city[1-i]
    story,q=r['text'].split('\n'); name=['Alice','Bob'][r['query']]
    def user(label):return story+'\nCountry: '+label+'.\n'+q
    def assistant(label):return 'Country: '+label+'.\nCity:'
    def fit(n,fun,correct,other):return abs(fun(n)-correct)+abs(fun(n)-other)
    f=lambda s:len(enc(user(s))); g=lambda s:len(tok.encode(assistant(s),add_special_tokens=False))
    nu=min(neutral_names,key=lambda n:fit(n,f,f(co),f(alt)))
    na=min(neutral_names,key=lambda n:fit(n,g,g(co),g(alt)))
    cases=[('base',r['text'],good,bad,''),('country',story+'\nWhich country does '+name+' live in?',co,alt,''),('user_correct',user(co),good,bad,''),('user_alt',user(alt),good,bad,''),('user_neutral',user(nu),good,bad,''),('assistant_correct',r['text'],good,bad,assistant(co)),('assistant_alt',r['text'],good,bad,assistant(alt)),('assistant_neutral',r['text'],good,bad,assistant(na)),('assistant_format',r['text'],good,bad,'City:'),('assistant_feng',r['text'],good,bad,name+' lives in the city of')]
    for cond,msg,w1,w2,p in cases:
        rr=row(r,cond,msg,w1,w2,p)
        assert all(re.search(r'\b'+re.escape(w)+r'\b',msg+p,re.I) is None for w in city)
        rr.update(country_correct=co,country_alt=alt,city_correct=good,city_alt=bad,neutral_user=nu,neutral_assistant=na)
        rows.append(rr)
for j,(a,ac,b,bc) in enumerate(countries):
    for i,(co,good,alt,bad) in enumerate([(a,ac,b,bc),(b,bc,a,ac)]):
        for cond,p in [('prior',''),('prior_assistant','Country: '+co+'.\nCity:'),('prior_format','City:')]:
            rr=row(dict(pair=j,query=i,swap=0,order=0),cond,f'What is the capital of {co}?',good,bad,p)
            rr.update(country_correct=co,country_alt=alt,city_correct=good,city_alt=bad)
            priors.append(rr)
allrows=rows+priors
frozen=ROOT/'frozen_bridge.json'; s=json.dumps(allrows,indent=2)+'\n'
if frozen.exists():assert frozen.read_text()==s
else:frozen.write_text(s)
print('frozen',len(allrows),hashlib.sha256(frozen.read_bytes()).hexdigest(),flush=True)
for cond in ('base','country','user_correct','user_alt','user_neutral','assistant_correct','assistant_alt','assistant_neutral','assistant_format','assistant_feng','prior','prior_assistant','prior_format'):
    rs=[r for r in allrows if r['condition']==cond];print('lengths',cond,[len(r['ids']) for r in rs],flush=True)

def label(text,r):
    hits={k:bool(re.search(r'\b'+re.escape(r[k])+r'\b',text,re.I)) for k in ('country_correct','country_alt','city_correct','city_alt')}
    hits['target_correct']=bool(re.search(r'\b'+re.escape(r['correct'])+r'\b',text,re.I)); hits['target_alt']=bool(re.search(r'\b'+re.escape(r['wrong'])+r'\b',text,re.I))
    return hits

def run(conditions):
    outpath=ROOT/'bridge_results.json'; out=json.loads(outpath.read_text()) if outpath.exists() else []
    st=time.time()
    for cond in conditions:
        rs=[r for r in allrows if r['condition']==cond]; assert len(rs)>0
        if len([o for o in out if o['condition']==cond])==len(rs):continue
        assert not any(o['condition']==cond for o in out)
        track=[]
        for idx in range(0,len(rs),8):
            batch=rs[idx:idx+8]; raw=batch_logits(batch,0,False); gen,done=decode_batch(batch,0,False,idx==0 and cond in ['base','user_correct','assistant_correct','prior'])
            for r,l,ids,end in zip(batch,raw,gen,done):
                ss=tok.decode(ids,skip_special_tokens=True)
                track.append(dict(**{k:r[k] for k in ['condition','pair','query','swap','text','prefill','correct','wrong','country_correct','country_alt','city_correct','city_alt']},n_tokens=len(r['ids']),decoded=ss,generated=ids,ended=end,hits=label(ss,r),**probs(l,r)))
        out.extend(track);outpath.write_text(json.dumps(out,indent=2)+'\n')
        (ROOT/'cache_guards.json').write_text(json.dumps(guards,indent=2)+'\n')
        print('completed',cond,len(track),'elapsed',time.time()-st,'correct-only',sum(z['ended'] and z['hits']['target_correct'] and not z['hits']['target_alt'] for z in track),'alternate-only',sum(z['ended'] and z['hits']['target_alt'] and not z['hits']['target_correct'] for z in track),flush=True)

def words(conditions):
    outpath=ROOT/'word_results.json'; out=json.loads(outpath.read_text()) if outpath.exists() else []
    for cond in conditions:
        rs=[r for r in allrows if r['condition']==cond]
        for idx in range(0,len(rs),8):
            batch=rs[idx:idx+8]; done={(o['condition'],o['pair'],o['swap'],o['query']) for o in out}; batch=[r for r in batch if (cond,r['pair'],r['swap'],r['query']) not in done]
            if not batch:continue
            e=evaluate(batch,0)
            for r,v in zip(batch,e):
                assert v['good']['lo']+v['bad']['lo']<=1.00000001
                out.append({**{k:r[k] for k in ['condition','pair','query','swap','correct','wrong']},**v})
            outpath.write_text(json.dumps(out,indent=2)+'\n');print('words',cond,len(out),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='freeze':pass
    elif sys.argv[1]=='primary':run(['base','country','prior','user_correct','user_alt','user_neutral'])
    elif sys.argv[1]=='assistant':run(['assistant_format','assistant_feng','assistant_correct','assistant_alt','assistant_neutral','prior_format','prior_assistant'])
    elif sys.argv[1]=='words':words(['base','user_correct','user_alt','user_neutral'])
