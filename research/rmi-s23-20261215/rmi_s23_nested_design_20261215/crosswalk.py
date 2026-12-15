"""Summarize pre-existing diagnoses. Kept separate from any generator."""
from pathlib import Path
import csv,json,hashlib
from collections import Counter
O=Path(__file__).resolve().parent
files={}
def rows(path):
 p=O.parent/path;files[path]=hashlib.sha256(p.read_bytes()).hexdigest()
 with p.open(encoding='utf-8-sig') as f:arr=list(csv.DictReader(f))
 assert len(arr)==len(set(x['q'] for x in arr))
 return {x['q']:x for x in arr}
a=rows('rmi_s23_boundary_20261215/ATTRIBUTION.csv')
s=rows('rmi_posthoc_20261215/sign_check.csv')
i=rows('rmi_reciprocal_repair_20261215/interaction/interaction.csv')
d=rows('rmi_domain_comparison_20261215/PAIRS_source.csv')
p=rows('rmi_domain_comparison_20261215/POSTHOC_TRANSFORM.csv')
assert len(a)==240 and len(d)==122 and set(s)==set(i)==set(p) and len(i)==111
for v in (s,i,d,p):assert all(t['task']==a[q]['task'] for q,t in v.items())
l=[q for q,t in a.items() if t['category']=='language']
u=[q for q in l if q in s]
z=[q for q in u if s[q]['literal_under_cap']=='True' and s[q]['open']=='PROVEN_ON_DOMAIN']
assert all(i[q]['subset']==str(q in z) for q in i)
data=dict(files=files,language=len(l),family=Counter(a[q]['family'] for q in l),
 transform=len(u),literal_proof=Counter(s[q]['universal']+' -> '+s[q]['open'] for q in u),
 direct_denominator=sum(s[q]['direct_variable_denominator']=='True' for q in u),
 eligible_literal=len(z),eligible_previous_open=Counter(p[q]['pool'] for q in z),
 eligible_mixed=Counter(i[q]['stage'] for q in z),
 mixed=Counter(i[q]['stage'] for q in u),
 language_with_source=Counter(d[q]['arm_pool'] for q in l if q in d))
with (O/'crosswalk.json').open('x') as f:json.dump(data,f,indent=2)
print({k:v for k,v in data.items() if k!='files'})
