"""After freeze only. Compare membership, loss, cost and delivered hits; never change a selection."""
from analysis_tables import *
import gzip
def main():
 c=verify()
 summary=read(H/'SUMMARY.json')
 assert summary['freeze']==sha(H/'FROZEN.json')
 done=read(H/'EVALUATION_COMPLETE.json')
 visits=[];traces=[];curves=[];effects=[];extensions=[]
 total=Counter()
 for q,job in c['inputs'].items():
  ev=H/'evaluation'/q;run=H/'runs'/q
  assert sha(ev/'done.json')==done['results'][q]
  rr=read(ev/'done.json')['rows'];meta={a:read(run/(a+'.json')) for a in 'ABCDE'}
  sc=read(run/'screen.json') if (run/'screen.json').exists() else {}
  if sc.get('common'):
   with np.load(run/'screen.npz',allow_pickle=False) as dat:
    scores=dat['score'];common=dat['common']
    assert np.array_equal(common,np.isfinite(scores).all(axis=1))
    assert len(dat['tags'])==150 and len(set(dat['tags']))==3
    assert len(scores)==sc['unique'] and int(common.sum())==sc['common']
    for i,a in enumerate('BCDE'):
     groups=meta[a].get('groups',[])
     assert len(set(groups))==len(groups) and all(common[g] for g in groups)
     if groups and not sc['rejected']:
      k=min(len(groups),int(common.sum()))
      assert set(np.argsort(-np.where(common,scores[:,i],-np.inf),kind='stable')[:k])==set(groups)
   for key in ['opportunities','common_pairs','common','unique','invalid_values']:total[key]+=sc[key]
   for i in (0,1):
    total['fallback_'+('D','E')[i]]+=sc['fallback_svd'][i]
    total['projection_'+('D','E')[i]]+=sc['projection_seconds'][i]
   total['opponent_seconds']+=sc['opponent_seconds']
  rows={v['arm']:v for v in rr}
  min_budget=min([v.get('svds',0) for v in rr])
  for ab in ['ED','DC','EB','EA','CA','BA','DA']:
   x,y=[rows[a] for a in ab]
   g,h=[set(meta[a].get('groups',[])) for a in ab]
   z=dict(q=q,task=x['task'],contrast=ab,opportunity=job['pairs']>0,shared=len(g&h),different=g!=h,changed_top=x.get('selected')!=y.get('selected'),lost_selection=x['status']!='SELECTED' and y['status']=='SELECTED',unresolved_pool=(x['pool'] not in ('HIT','NO_HIT') or y['pool'] not in ('HIT','NO_HIT')))
   traces.append(z)
  for a,row in rows.items():
   cum=[dict(count=0,hit=0,unknown=0) for _ in range(4)]
   rc=Counter()
   seen=set();added=set();active=set();valid=set()
   if 'svds' in row:
    source=row['alias'] or a
    with gzip.open(run/(source+'.json.gz'),'rt',encoding='utf-8') as fd:data=json.load(fd)
    assert len(data['supports'])==row['svds']
    assert all(data['stages'].get(str(k),{}).get('shortlist',0)<=v for k,v in enumerate(job['ceiling'],1))
    for j,s in enumerate(data['supports']):
     idx={t for t in s['support'] if t>=job['width']}
     label=s.get('render',{}).get('status',s.get('status','unresolved'))
     if idx:
      rc['added_fits']+=1;rc['added_'+label]+=1
      active.update(idx)
      if label=='LEGAL':valid.update(idx)
    for j,ex in enumerate(data['extra'],job['width']):
     extensions.append(dict(q=q,task=row['task'],arm=a,idx=j,group=ex['group'],expression=ex['expression'],nodes=ex['nodes'],parents=ex['parents'],in_fits=j in active,in_legal= j in valid))
    del data
    assert len(active)==row['attempted_extra']
    with gzip.open(ev/(source+'.csv.gz'),'rt',encoding='utf8') as fd:
     for v in csv.DictReader(fd):
      i=int(v['first_fit_request']);assert 1<=i<=row['svds']
      for k,p in enumerate(cum,1):
       if i<=min_budget*k//4:
        p['count']+=1;p['hit']+=int(v['topology']=='HIT');p['unknown']+=int(v['topology']=='UNKNOWN')
     assert int(bool(cum[-1]['hit']))==int(row['prefix']=='HIT') or not min_budget
   visits.append(dict(q=q,task=row['task'],arm=a,opportunity=job['pairs']>0,offered=row.get('added',0),participating=len(active),legal=len(valid),chosen=row.get('chosen_new',False),**rc))
   for k,p in enumerate(cum,1):
    curves.append(dict(q=q,arm=a,quarter=k,requests=min_budget*k//4,hit=int(p['hit']>0),unknown=int(not p['hit'] and p['unknown']>0),legal_count=p['count']))
 out=dict(total=total,flow={},comparison={},curves={},note='Cumulative realized shortlist order, common per-task outer request ceilings; no speed or equal total cost claim. Reused outputs counted by arm.')
 for a in 'ABCDE':
  s=[x for x in visits if x['arm']==a]
  out['flow'][a]={k:sum(int(x.get(k,0)) for x in s) for k in set().union(*(x.keys() for x in s))-{'q','task','arm'}}
  out['curves'][a]=[{key:sum(x[key] for x in curves if x['arm']==a and x['quarter']==k) for key in ('requests','hit','unknown','legal_count')} for k in range(1,5)]
 for ab in sorted({x['contrast'] for x in traces}):
  s=[t for t in traces if t['contrast']==ab and t['opportunity']]
  out['comparison'][ab]={k:sum(x[k] for x in s) for k in ('shared','different','changed_top','lost_selection','unresolved_pool')}
  x,y=[summary['sections']['all']['arms'][a]['pool'] for a in ab]
  out['comparison'][ab]['unresolved_sensitivity_counts']=[x.get('HIT',0)-(240-y.get('NO_HIT',0)),240-x.get('NO_HIT',0)-y.get('HIT',0)]
 csvout('OPERATION.csv',visits);csvout('EXTENSION.csv',extensions);csvout('SCREEN_PAIRS.csv',traces);csvout('PREFIX_CURVES.csv',curves)
 write(H/'MECHANISM.json',out)
 print(out['comparison']['ED'],out['flow']['E'],flush=True)
if __name__=='__main__':main()
