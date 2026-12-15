from control import *
import csv,math,statistics,itertools,zipfile
import numpy as np
from collections import Counter
def csvout(p,rows):
 with (H/p).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for v in rows for k in v)))
  w.writeheader();w.writerows(rows)
def mean(a):return float(np.mean(a)) if len(a) else None
def summary(rows):
 def ct(key):return dict(Counter(r[key] for r in rows))
 def total(key):return sum(r.get(key,0) for r in rows)
 met=[r['selection_nmse'] for r in rows if r.get('selection_nmse')!=None]
 return dict(n=len(rows),status=ct('status'),pool=ct('pool'),top=ct('top'),prefix=ct('prefix'),
    exact_candidates=total('exact'),top_exact=total('top_exact'),exact_tasks=sum(bool(r.get('exact')) for r in rows),
    unique_sum=total('unique'),generated_extensions=total('added'),in_shortlist=total('attempted_extra'),eligible_expressions_with_extensions=total('eligible_extension'),extension_top=total('chosen_new'),extension_hit_tasks=sum(bool(r.get('ext_hits')) for r in rows),
    logical_fits=total('svds'),total_proposed=total('proposals'),selection_nmse=mean(met),valid_nmse=len(met),selection_median=statistics.median(met) if met else None,selection_acc10=total('selection_acc10'),
    avg_selected_nodes=mean([r['nodes'] for r in rows if 'nodes' in r]),cached_support_count=sum(r.get('render_hits',0) for r in rows if not r['alias']),nonalias_wall=sum(r.get('wall',0.) for r in rows if not r['alias']),aliases=sum(bool(r['alias']) for r in rows))
def compare(pairs,key):
 groups=sorted({x['group'] for x,y in pairs});mp={g:i for i,g in enumerate(groups)}
 k=len(groups);v=np.zeros(k);w=np.zeros(k);gained=[];lost=[];known=[]
 for x,y in pairs:
  i=mp[x['group']]
  l,r=x[key],y[key];a=int(l=='HIT')-int(r=='HIT')
  if a>0:gained.append(x['task'])
  if a<0:lost.append(x['task'])
  if {l,r}<={'HIT','NO_HIT'}:known.append(a)
  v[i]+=a;w[i]+=1
 if k==0:return {}
 idx=np.random.default_rng(2601).integers(k,size=(10000,k))
 samples=v[idx].sum(axis=1)/w[idx].sum(axis=1)
 return dict(n=len(pairs),clusters=k,mean=float(v.sum()/w.sum()),ci95=np.percentile(samples,[2.5,97.5]).tolist(),gained=gained,lost=lost,resolved=len(known),resolved_mean=mean(known))
def main():
 c=verify();done=read(H/'EVALUATION_COMPLETE.json')
 assert done['freeze']==sha(H/'FROZEN.json') and len(done['results'])==240
 rows=[];costs=[];hits=[];fail=[];trial=0
 for q,h in done['results'].items():
  d=H/'evaluation'/q;r=H/'runs'/q
  assert sha(d/'done.json')==h
  result=read(d/'done.json')
  assert all(sha(d/k)==v for k,v in result['sha'].items())
  assert [v['arm'] for v in result['rows']]==list('ABCDE')
  rows+=result['rows'];hits+=result['hits'];trial+=result['new_evaluations']
  sc=read(r/'screen.json') if (r/'screen.json').exists() else {}
  term=read(r/'terminal.json')
  costs.append(dict(q=q,wall=term['wall'],rc=term['rc'],warn_bytes=(r/'err.log').stat().st_size,screen_s=sc.get('wall',0),**{k:sc.get(k) for k in ('opportunities','unique','common','invalid_values','fallback_svd','rejected','opponent_seconds','projection_seconds')}))
  for v in result['rows']:
   if v['status']!='SELECTED':fail.append(v)
   if 'svds' in v:assert v['svds']<=sum(c['inputs'][q]['ceiling'])
  if sc and sc.get('common'):
   assert len({v['added'] for v in result['rows'][1:] if 'svds' in v})<=1
 csvout('TASK_ARMS.csv',rows);csvout('COSTS.csv',costs);csvout('HITS.csv',hits);csvout('FAILURES.csv',fail or [dict(status='NONE')])
 S=dict(freeze=done['freeze'],analysis=sha(Path(__file__)),new_assessments=trial,actual_task_seconds=sum(v['wall'] for v in costs),screen_seconds=sum(v['screen_s'] for v in costs),warning_or_error_logs=sum(v['warn_bytes']>0 for v in costs),tasks=len(costs),failures=len(fail),baseline_identical=sum(v.get('baseline_pool_equal',False) for v in rows if v['arm']=='A'),base_top_equal=sum(v.get('baseline_top_equal',False) for v in rows if v['arm']=='A'),sections={})
 matches=[]
 for label in ['all','opportunity']+sorted({r['family'] for r in rows}):
  sub=[r for r in rows if label=='all' or (label=='opportunity' and r['opportunity']) or r['family']==label]
  A={a:[r for r in sub if r['arm']==a] for a in 'ABCDE'}
  s=dict(arms={a:summary(rr) for a,rr in A.items()},paired={})
  S['sections'][label]=s
  for ab in ['ED','EA','DC','EB','BA','DA','CA']:
   pairs=list(zip(A[ab[0]],A[ab[1]],strict=True))
   assert all(x['q']==y['q'] for x,y in pairs)
   diffs=[x['selection_nmse']-y['selection_nmse'] for x,y in pairs if x.get('selection_nmse')!=None and y.get('selection_nmse')!=None]
   rec={k:compare(pairs,k) for k in ['pool','top','prefix']}
   rec.update(nmse_pairs=len(diffs),nmse_diff=mean(diffs),lost_selection=sum(x['status']!='SELECTED' and y['status']=='SELECTED' for x,y in pairs))
   s['paired'][ab]=rec
   if label=='all':
    for x,y in pairs:matches.append(dict(q=x['q'],task=x['task'],contrast=ab,opportunity=x['opportunity'],arm1=x['pool'],arm2=y['pool'],top1=x['top'],top2=y['top'],same_final=x.get('selected')==y.get('selected'),pool_delta=int(x['pool']=='HIT')-int(y['pool']=='HIT')))
 csvout('PAIRED.csv',matches)
 write(H/'SUMMARY.json',S)
 print(S['baseline_identical'],S['base_top_equal'],S['failures'])
 for a,u in S['sections']['all']['arms'].items():print(a,u,flush=True)
 for a,rec in S['sections']['all']['paired'].items():print(a,rec['pool'],flush=True)
if __name__=='__main__':main()
