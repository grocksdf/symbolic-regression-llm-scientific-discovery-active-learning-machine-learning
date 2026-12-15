from boundary import *
from collections import Counter
rows=list(csv.DictReader(open(P/'language.csv',encoding='utf-8-sig')))
v={x['q']:x for x in read(P/'beam.json') if x['arm']=='A'}
ct=Counter();tot=Counter();bar=Counter()
for r in rows:
 q=r['q'];x=read(P/(q+'.json'));t=v.get(q,{})
 h=[z[1] for a in x.values() for z in a['hits']]
 for a in x.values():tot.update(a['count'])
 tag=r['barrier']
 r.update(min_over_hit=min(h,default=''),over_hit_arms=''.join(a for a in x if x[a]['hits']),over_unknown_A=x['A']['count'].get('UNKNOWN',0),beam=t.get('beam',''))
 if tag=='HIT':lab='selected' if r['top']=='HIT' else 'selection'
 elif tag=='UNKNOWN':lab='unknown'
 elif h:lab='cap_compact' if r['expanded_support_witness']=='A_LEGAL' else 'cap'
 elif tag!='UNRESOLVED':lab='language';bar.update(tag.split('+'))
 elif t['trace']:lab='distributed_only'
 elif t['beam']:
  lab='before_fit'
  for i,(f,b) in enumerate(t['beam']):
   if f and not b:lab='beam';break
 else:lab='other'
 r['category']=lab;ct[lab]+=1
 if h and tag!='HIT':print(q,min(h),r['over_hit_arms'],lab)
print(ct,bar,tot,sum(int(l.split()[2]) for l in (P/'log.txt').read_text().splitlines()))
with open(P/'ATTRIBUTION.csv','x',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
write(P/'SUMMARY.json',dict(categories=ct,flags=bar,over_by_arm_occurrences=tot))
