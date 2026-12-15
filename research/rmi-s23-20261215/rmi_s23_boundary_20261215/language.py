from boundary import *
import sympy as sp
from hypothesis_mvp.discovery.formula_recovery import _parse,_topology,_shape
def violations(e,I,allowed):
 flags=set()
 for z in sp.preorder_traversal(e):
  if not z.free_symbols&I:continue
  if z.is_Pow:
   if z.exp.is_negative:flags.add('variable_denominator')
   elif not z.exp.is_Integer and z.base.func!=sp.Abs:flags.add('fractional_non_abs')
  if isinstance(z,sp.Function):
   if z.func==sp.exp:
    # allow arbitrary linear combinations of x and abs(x) and shifts (generous superset)
    for t in sp.Add.make_args(z.args[0]):
     fac=[a for a in sp.Mul.make_args(t) if a.free_symbols&I]
     if fac and (len(fac)!=1 or not (fac[0] in I or fac[0].func==sp.Abs)):flags.add('nonlinear_exp')
   elif _shape(z,I) not in allowed:flags.add('missing_function_argument')
 return sorted(flags)
def main():
 items=read(PR/'INPUT_LOCK.json')['inputs'];ct=collections.Counter()
 with (P/'language.csv').open('x',encoding='utf-8-sig',newline='') as fd:
  w=csv.writer(fd);w.writerow(['q','task','family','pool','top','barrier','target_terms','dictionary_terms_present','expanded_support_witness'])
  for q,it in items.items():
   a=read(H/'evaluation'/q/'done.json')['rows'][0];ref=audit.reference(it)
   flags=[];n=k='';witness=''
   if a['pool']!='UNKNOWN':
    b=ref['binding'];sy=b['symbols'];I=frozenset(sp.Symbol('x'+str(j)) for j in range(len(sy)))
    e=_parse(b['expression'],sy,truth=True,max_ast_nodes=512)[0]
    rows=load(H/'runs'/q/'dictionary.json.gz')['rows']
    expr=[_parse(r['expression'],sy,truth=False,max_ast_nodes=512)[0] for r in rows]
    allowed={_shape(z,I) for r in expr for z in sp.preorder_traversal(r) if isinstance(z,sp.Function)}
    assert all(not violations(r,I,allowed) for r in expr)
    flags=violations(e,I,allowed)
    if a['pool']=='HIT':assert not flags
    target=_topology(e,I);n=len(target);k=0
    for arm in 'ABCDE':
     p=H/'runs'/q/(arm+'.json.gz')
     if not p.exists():continue
     g=load(p);terms=expr+[_parse(r['expression'],sy,truth=False,max_ast_nodes=512)[0] for r in g['extra']]
     keys=[_topology(t,I) for t in terms]
     have={v[0] for v in keys if len(v)==1}
     k=max(k,sum(t in have for t in target))
     if k==n and n<=5 and len(set(target))==n and not witness:
      idx=[keys.index((t,)) for t in target] if set(target)<=have else []
      if idx:
       hit=next((s for s in g['supports'] if sorted(idx)==s['support']),None)
       witness=arm+'_'+(hit.get('render',{}).get('status','REJECT') if hit else 'NOT_SHORTLISTED')
     del g
   label='+'.join(flags) or ('UNRESOLVED' if a['pool']=='NO_HIT' else a['pool'])
   ct[label]+=1;w.writerow([q,it['task'],it['family'],a['pool'],a['top'],label,n,k,witness])
 print(ct)
if __name__=='__main__':main()
