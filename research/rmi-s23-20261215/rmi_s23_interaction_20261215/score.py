"""Separate post-freeze evaluation. Never pass reference metadata into a generation process."""
from control import *
import zipfile,csv,gzip,math,concurrent.futures as cf
os.environ.update(adapter.env())
from worker import m,np
sys.path.insert(0,str(ROOT/'rmi_v93_external_20261210'))
from strict_top1 import assess_symbolic
from eval_worker import metric
PR=H.parent/'rmi_pool_attribution_20261215'
sys.path.insert(0,str(PR))
import audit
def load(p):
 with gzip.open(p,'rt',encoding='utf8') as f:return json.load(f)
def digest(e):return hashlib.sha256(e.encode()).hexdigest()
def assess(ref,e):
 if ref['status']!='BOUND':return 'UNKNOWN',False,'UNBOUND_REFERENCE'
 b=ref['binding'];start=time.monotonic()
 try:
  res=assess_symbolic(e,b['expression'],b['symbols'])
  if time.monotonic()-start>20:return 'UNKNOWN',False,'TIMEOUT'
  st='HIT' if res.get('topology_match') is True else 'NO_HIT' if res.get('applicability')=='evaluated' and res.get('topology_match') is False else 'UNKNOWN'
  return st,res['canonical_exact'] is True,res.get('reason','')
 except Exception as err:return 'UNKNOWN',False,repr(err)[:200]
def state(h):
 if h['HIT']:return 'HIT'
 if h['UNKNOWN']:return 'UNKNOWN'
 if h['NO_HIT']:return 'NO_HIT'
 return 'NO_OUTPUT'
def worker(arg):
 q,item,job,prevhash,fr=arg
 dest=H/'evaluation'/q;d=H/'runs'/q
 dest.mkdir(exist_ok=True)
 if (dest/'done.json').exists():
  assert read(dest/'done.json')['freeze']==fr
  return q,'reused'
 assert sha(H/'FROZEN.json')==fr
 req=read(OLD/'requests'/(q+'.json'));rms=float(np.sqrt(np.mean(np.square(req['fit']['y']))))
 ref=audit.reference(item)
 T=np.array(req['selection']['X']);t=np.array(req['selection']['y'])
 prior=PR/'rows'/(q+'.csv.gz')
 assert sha(prior)==prevhash
 with gzip.open(prior,'rt',encoding='utf8') as f:
  cache={c['expression_sha256']:(c['status'],c['canonical_exact']=='PROVEN',c['reason']) for c in csv.DictReader(f)}
 baseline=OLD/'runs'/q/'B.json'
 assert sha(baseline)==job['baseline']
 orig=read(baseline)
 assert rms==orig['response_rms'] and orig['request_sha256']==job['request']
 prior_w=orig['selected']
 prior_expr={x['expression'] for x in m.legal_rows(orig['generation'])}
 del orig
 meta={a:read(d/(a+'.json')) for a in 'ABCDE'}
 length=min([x['cost']['svds'] for x in meta.values() if 'cost' in x] or [0])
 rows=[];nc=0;hits=[]
 for a,x in meta.items():
  row=dict(q=q,task=item['task'],family=item['family'],group=item['task'].split('/')[-1].split('_')[0] if 'lsr_transform/' in item['task'] else item['task'],arm=a,status=x['status'],opportunity=job['pairs']>0,alias=x.get('reuse',''),added=x.get('added',0),**x.get('cost',{}))
  if 'cost' not in x:
   rows.append(dict(row,pool='NO_OUTPUT',top='NO_OUTPUT',prefix='NO_OUTPUT',reason=x.get('reason','')[-300:]))
   continue
  if x.get('reuse'):
   base=next(v for v in rows if v['arm']==x['reuse'])
   rows.append(dict(base,**row));continue
  g=load(d/(a+'.json.gz'))
  assert x['rms']==rms==g['rms'] and x['selected']==g['selected']
  pool={};short=set();extensions=set();participants=set();first={}
  for i,s in enumerate(g['supports']):
   new=set(j for j in s['support'] if j>=job['width'])
   participants.update(new)
   for v in s.get('render',{}).get('variants',[]):
    if v['nodes']>20:continue
    e=v['expression'];pool.setdefault(e,v);first.setdefault(e,i+1)
    if i<length:short.add(e)
    if new:extensions.add(e)
  assert len(pool)==x['cost']['unique']
  hist=collections.Counter();ext=collections.Counter();small=collections.Counter()
  row.update(eligible_extension=len(extensions),attempted_extra=len(participants),prefix_count=length,exact=0,top_exact=0,top='NO_OUTPUT',chosen_new=False,baseline_pool_equal=set(pool)==prior_expr,baseline_top_equal=x['selected']==prior_w)
  if x['selected']:
   win=x['selected'];sel=win['expression'];assert sel in pool
   assert m.best([r for v in pool.values() if (r:=m.score(v,T,t/rms)) is not None])==win
   vals,inside,ok=m.guarded_predict(sel,T,req['domain'])
   met=metric(vals*rms,t,inside&ok)
   row.update(selection_nmse=met['NMSE'],selection_cap=met['capped_NMSE100'],selection_acc10=met['ACC10'],chosen_new=any(j>=job['width'] for j in win['support']),nodes=win['nodes'],selected=sel)
  else:sel=None
  with gzip.open(dest/(a+'.csv.gz'),'wt',encoding='utf8',newline='') as f:
   w=csv.writer(f);w.writerow(['expression','nodes','new_support','prefix','winner','topology','canonical_exact','reason','first_fit_request'])
   for e,v in pool.items():
    key=digest(e)
    if key not in cache:
     cache[key]=assess(ref,f'({rms:.17g})*({e})');nc+=1
    st,ok,reason=cache[key]
    hist[st]+=1;row['exact']+=int(ok)
    if e==sel:row.update(top=st,top_exact=int(ok))
    if e in short:small[st]+=1
    if e in extensions:ext[st]+=1
    if st=='HIT':hits.append(dict(q=q,arm=a,e=e,extra=e in extensions,top=e==sel))
    w.writerow([e,v['nodes'],int(e in extensions),int(e in short),int(e==sel),st,int(ok),reason,first[e]])
  rows.append(dict(row,pool=state(hist),prefix=state(small),n_hit=hist['HIT'],n_unknown=hist['UNKNOWN'],ext_hits=ext['HIT']))
 write(dest/'done.json',dict(freeze=fr,rows=rows,hits=hits,new_evaluations=nc,sha={p.name:sha(p) for p in dest.glob('*.gz')}))
 return q,nc
def main():
 c=verify();lock=read(H/'FROZEN.json');fr=sha(H/'FROZEN.json')
 assert lock['contract']==sha(F) and set(lock['records'])==set(c['inputs'])
 for q,h in lock['records'].items():
  d=H/'runs'/q;assert sha(d/'terminal.json')==h
  assert all(sha(d/k)==v for k,v in read(d/'terminal.json')['files'].items())
  assert sha(OLD/'requests'/(q+'.json'))==c['inputs'][q]['request']
 marker=H/'EVALUATION_STARTED.json'
 if not marker.exists():write(marker,dict(at=time.time(),freeze=fr,code=sha(Path(__file__))))
 assert read(marker)['code']==sha(Path(__file__)) and read(marker)['freeze']==fr
 with zipfile.ZipFile(H.parent/'RMI_240_FROZEN_POOL_ATTRIBUTION_20261215.zip') as z:
  hashes=json.loads(z.read('SHA256SUMS.json'))
  for k in ['INPUT_LOCK.json','audit.py']:assert sha(PR/k)==hashes[k]
 prior=read(PR/'INPUT_LOCK.json')['inputs']
 assert all(rec['freeze']==c['historical_freeze'] for rec in prior.values())
 out=H/'evaluation';out.mkdir(exist_ok=True)
 with cf.ProcessPoolExecutor(max_workers=3) as pool:
  fs=[pool.submit(worker,(q,prior[q],job,hashes['rows/'+q+'.csv.gz'],fr)) for q,job in sorted(c['inputs'].items(),key=lambda e:-e[1]['width'])]
  for i,f in enumerate(cf.as_completed(fs)):print(i+1,f.result(),flush=True)
 write(H/'EVALUATION_COMPLETE.json',dict(at=time.time(),freeze=fr,results={q:sha(out/q/'done.json') for q in c['inputs']}))
if __name__=='__main__':main()
