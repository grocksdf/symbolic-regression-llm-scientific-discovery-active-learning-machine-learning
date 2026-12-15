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
  trace=[]
  if not missing and len(target)==len(set(target)) and len(target)<=5:
   search=m.ConditionalSearch.__new__(m.ConditionalSearch)
   search.rendered={tuple(t['support']):t['render'] for t in g['supports'] if 'render' in t}
   for k in range(1,len(target)+1):
    fits=[t for t in g['supports'] if len(t['support'])==k]
    keep=search.beam([t for t in fits if 'render' in t])
    assert len(keep)==g['stages'][str(k)]['beam']
    def valid(z):return Counter(keys[i] for i in z)<=Counter(target)
    trace.append([sum(valid(t['support']) for t in fits),sum(valid(t) for t in keep)])
  out.append(dict(q=q,arm=a,expanded_count=len(target),missing=missing,repeated=len(target)!=len(set(target)),trace=matches,beam=trace))
  del g
write(P/'beam.json',out)
print(Counter((v['missing'],bool(v['trace']),any(t[0]<=20 and t[1] for t in v['trace'])) for v in out if v['arm']=='A'))
