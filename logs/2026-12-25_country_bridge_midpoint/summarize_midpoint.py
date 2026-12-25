from pathlib import Path
import json,statistics as st
R=Path(__file__).resolve().parent
j=json.load(open(R/'midpoint_results.json'));r=j['results'];assert len(r)==32
print('layer',j['layer'],'site',j['site'],'rows',len(r))
print('guards',max(x['prefix_max'] for x in j['guards']),max(x[k]['logit'] for x in j['guards'] for k in ('identity','full')),max(x[k]['prob'] for x in j['guards'] for k in ('identity','full')))
summary={'layer':j['layer'],'site':j['site'],'n':len(r),'directions':{}}
for reverse in [None,0,1]:
 a=r if reverse is None else [x for x in r if x['reverse']==reverse]; n=len(a); out={}
 for case in ('native','identity','bridge','suffix','full','neutral_bridge','neutral_suffix','same_bridge','same_suffix','native_donor'):
  z=dict(n=n,donor_mean=st.mean(x[case]['donor'] for x in a),recipient_mean=st.mean(x[case]['recipient'] for x in a),other_mean=st.mean(x[case]['other'] for x in a),margin_mean=st.mean(x[case]['margin'] for x in a),gain_mean=st.mean(x[case]['donor']-x['native']['donor'] for x in a),recipient_loss_mean=st.mean(x['native']['recipient']-x[case]['recipient'] for x in a),donor_preferred=sum(x[case]['margin']>0 for x in a),donor_top=sum(x[case]['top_is_donor'] for x in a),donor_gain_gt_half=sum(x[case]['donor']-x['native']['donor']>.5 for x in a))
  out[case]=z;print(reverse,case,z)
 out['interaction']=dict(mean=st.mean(x['interaction'] for x in a),min=min(x['interaction'] for x in a),max=max(x['interaction'] for x in a),positive=sum(x['interaction']>0 for x in a))
 summary['directions'][str(reverse)]=out;print('interaction',reverse,out['interaction'])
(R/'midpoint_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
