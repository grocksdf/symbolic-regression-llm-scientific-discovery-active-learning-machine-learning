from language import _parse,_topology
from language import *
from collections import Counter
# Diagnostic only. Preserve original score; distribute outer additions over products.
def normalize(t):
 if t.is_Add:return sp.Add(*(normalize(z) for z in t.args))
 if t.is_Mul:return sp.expand_mul(sp.Mul(*(normalize(z) for z in t.args)),deep=False)
 return t
def shape(t):return _topology(normalize(t),I)
def parse(s):return _parse(s,sy,truth=False,max_ast_nodes=512)[0]
data=read(PR/'INPUT_LOCK.json')['inputs']
out=[]
for row in csv.DictReader(open(P/'language.csv',encoding='utf-8-sig')):
 if row['barrier']!='UNRESOLVED':continue
 q=row['q'];b=audit.reference(data[q])['binding'];sy=b['symbols'];I=frozenset(sp.Symbol('x'+str(j)) for j in range(len(sy)))
 e=_parse(b['expression'],sy,truth=True,max_ast_nodes=512)[0]
 target=shape(e)
 d=H/'runs'/q;orig=[parse(r['expression']) for r in load(d/'dictionary.json.gz')['rows']]
 for a in 'ABCDE':
  if not (d/(a+'.json.gz')).exists():continue
  g=load(d/(a+'.json.gz'));terms=orig+[parse(r['expression']) for r in g['extra']]
  keys=[shape(v) for v in terms]
  assert all(len(t)==1 for t in keys)
  keys=[t[0] for t in keys]
  matches=[];missing=len(set(target)-set(keys))
  if not missing:
   for s in g['supports']:
    if Counter(keys[j] for j in s['support'])!=Counter(target):continue
    for v in s.get('render',{}).get('variants',[]):
     txt=f"({g['rms']:.17g})*({v['expression']})"
     z=parse(txt)
     matches.append([v['nodes'],shape(z)==target,assess(audit.reference(data[q]),txt)[0],v['representation']])
  out.append(dict(q=q,arm=a,expanded_count=len(target),missing=missing,repeated=len(target)!=len(set(target)),trace=matches))
  del g
write(P/'distributed.json',out)
print(Counter((v['missing'],bool(v['trace']),any(t[0]<=20 and t[1] for t in v['trace'])) for v in out if v['arm']=='A'))
