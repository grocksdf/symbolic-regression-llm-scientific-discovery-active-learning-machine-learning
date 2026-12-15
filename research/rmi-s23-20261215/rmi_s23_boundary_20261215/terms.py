from language import _parse,_topology
from language import *
import itertools
from collections import Counter
data=read(PR/'INPUT_LOCK.json')['inputs']
def shapes(t):
 return _topology(t,I)
def flat(t):
 return not any(isinstance(n,sp.Add) and n.free_symbols&I for n in sp.preorder_traversal(t) if n.func==sp.Add and not n.has(sp.Abs))
def expanded(t):
 return sp.expand_mul(t,deep=False)
out=[]
for row in csv.DictReader(open(P/'language.csv',encoding='utf-8-sig')):
 if row['barrier']!='UNRESOLVED':continue
 q=row['q'];b=audit.reference(data[q])['binding'];sy=b['symbols'];I=frozenset(sp.Symbol('x'+str(j)) for j in range(len(sy)))
 e=_parse(b['expression'],sy,truth=True,max_ast_nodes=512)[0]
 d=H/'runs'/q
 parse=lambda s:_parse(s,sy,truth=False,max_ast_nodes=512)[0]
 orig=[parse(r['expression']) for r in load(d/'dictionary.json.gz')['rows']]
 target=shapes(e)
 for a in 'ABCDE':
  if not (d/(a+'.json.gz')).exists():continue
  g=load(d/(a+'.json.gz'));terms=orig+[parse(r['expression']) for r in g['extra']]
  index=collections.defaultdict(list)
  for j,t in enumerate(terms):
   if len(shapes(t))==1:index[shapes(t)[0]].append(j)
  missing=[v for v in target if not index[v]]
  pre='NA';info=[];hit=0
  if not missing:
   for s in g['supports']:
    if tuple(sorted([shapes(terms[i])[0] for i in s['support']],key=repr))!=target:continue
    for v in s.get('render',{}).get('variants',[]):
     r=f"({g['rms']:.17g})*({v['expression']})"
     st=assess(audit.reference(data[q]),r)[0]
     info.append([v['nodes'],st,shapes(parse(r))==target,v['representation']])
  elif (d/'screen.npz').exists():
   with np.load(d/'screen.npz') as u:
    pairs=u['pairs'][u['representative']]
    common=u['common']
   def match(i,j,goal):
    return shapes(orig[i]*orig[j])==(goal,)
   pre=[]
   for goal in missing:
    ids=[i for i,t in enumerate(orig) if t.free_symbols&I<=set(sp.Symbol(z) for z in __import__('re').findall(r"'(x[0-9]+)'",repr(goal)))]
    val=[k for k,(i,j) in enumerate(pairs) if i in ids and j in ids and match(i,j,goal)]
    pre.append([len(val),sum(int(common[k]) for k in val)])
  out.append(dict(q=q,arm=a,missing=len(missing),prefilter=pre,trace=info,absent_shapes=[str(t)[:400] for t in missing]))
  del g
write(P/'terms.json',out)
print(Counter((v['missing'],bool(v['trace'])) for v in out if v['arm']=='A'))
for v in out:
 if not v['missing'] and v['arm']=='A':print(v['q'],v['trace'][:5])
