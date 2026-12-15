from interaction import *
import json,gzip,traceback
ROOT=H.parents[1]
OLD=H.parent/'rmi_llm_srbench_official_v1_20261214'
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,data):
 tmp=p.with_name(p.name+'.tmp')
 with tmp.open('x',encoding='utf8') as f:json.dump(data,f,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)
 assert not p.exists()
 tmp.rename(p)
def inputs(req):
 assert set(req)=={'task_id','domain','provenance','fit','selection'}
 D=m.validate(req['domain'])
 assert D==m.universal(len(D))
 X,y,a=m.partition(req['fit'],len(D));T,t,b=m.partition(req['selection'],len(D))
 assert not a&b and len(a)==150 and len(b)==50
 assert not set(map(tuple,X))&set(map(tuple,T))
 rms=float(np.sqrt(np.mean(y*y)));assert math.isfinite(rms) and rms>0
 return X,y,T,t,D,rms
class Search(m.ConditionalSearch):
 # Cache identical base-only renders, never reuse selection or scoring decisions.
 def represent(self,r):
  key=tuple(r['support'])
  if max(key)<self.oldsize and key in self.shared:
   record=self.shared[key]
   assert all(record[k]==v for k,v in r.items())
   self.rendered[key]=record['render']
   self.cache_hits+=1
   return record['render']
  out=super().represent(r)
  if max(key)<self.oldsize:self.shared[key]=dict(r,render=out)
  return out
 def shortlist(self,items,k):
  # Original per-mask quotas. Fixed ceiling for request counts, never use truth.
  ss=super().shortlist(items,k)
  if len(ss)>self.cap[k-1]:
   # Enforce inherited fit ceiling by the original projected-loss order.
   ordered=sorted(ss,key=lambda s:(items[s][0],s))
   limit=self.cap[k-1]
   ss=sorted(ordered[:limit])
  return ss
def run_arm(X,y,D,rows,extra,cache,caps):
 extended=rows+[dict(a,id=i+len(rows)) for i,a in enumerate(extra)]
 assert all(i==r['id'] and r['level']<=2 for i,r in enumerate(extended))
 s=Search(X,y,extended,D)
 s.oldsize=len(rows);s.cache_hits=0;s.shared=cache;s.cap=caps
 try:
  b=s.arm('coupled5')
  assert b['dictionary_size']==len(extended)
  return b,dict(render_hits=s.cache_hits,svds=len(s.fits),beam_states=sum(st['beam'] for st in b['stages'].values()))
 finally:s.factor_cost.cache_clear()
def finish(b,T,t):
 rows=[v for rec in b['supports'] for v in rec.get('render',{}).get('variants',[]) if v['nodes']<=20]
 scores={};seen={}
 for i,v in enumerate(rows):seen.setdefault(v['expression'],v)
 for e,v in seen.items():scores[e]=m.score(v,T,t)
 winner=m.best([x for x in scores.values() if x is not None])
 return winner,len(scores),sum(v is None for v in scores.values())
def gz(p,o):
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as f:json.dump(o,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def pack(rows):return [{k:v for k,v in r.items() if k!='values'} for r in rows]
def verify_src(c):
 for root,name in [(H,'runner'),(CORE,'core')]:
  for k,h in c[name].items():assert sha(root/k)==h
def run(q):
 contract=read(H/'RUN_CONTRACT.json');verify_src(contract)
 job=contract['inputs'][q];d=H/'runs'/q
 req=OLD/'requests'/(q+'.json')
 assert sha(req)==job['request']
 raw=read(req);assert raw['task_id']==q
 X,y,T,t,D,rms=inputs(raw)
 start=time.monotonic()
 rows,aud=m.conditional_dictionary(X,D)
 assert len(rows)==job['width']
 gz(d/'dictionary.json.gz',dict(rows=pack(rows),audit=aud))
 cache={}
 caps=job['ceiling']
 def one(arm,extra):
  begin=time.monotonic()
  try:
   b,cost=run_arm(X,y/rms,D,rows,extra,cache,caps)
   cost['proposals']=sum(v['unique_proposals'] for v in b['stages'].values())
   cost['search_wall']=time.monotonic()-begin
   win,count,bad=finish(b,T,t/rms)
   cost['unique']=count;cost['invalid_selection']=bad
   cost['wall']=time.monotonic()-begin
   gz(d/(arm+'.json.gz'),dict(extra=pack(extra),supports=b['supports'],stages=b['stages'],selected=win,rms=rms))
   report=dict(status='SELECTED' if win else 'NO_CANDIDATE',cost=cost,added=len(extra),groups=[r['group'] for r in extra],selected=win,rms=rms)
  except Exception:
   report=dict(status='FAILURE',reason=traceback.format_exc(),seconds=time.monotonic()-begin)
  write(d/(arm+'.json'),report)
  print(q,arm,report['status'],round(time.monotonic()-begin,3),flush=True)
 one('A',[])
 if read(d/'A.json')['status']=='SELECTED':
  assert read(d/'A.json')['cost']['svds']==sum(caps)
 start2=time.monotonic()
 try:
  choices,stats,archive=score_fit(X,y,rows,D,job['seed'])
  if archive:np.savez_compressed(d/'screen.npz',**archive)
  stats['wall']=time.monotonic()-start2
  write(d/'screen.json',stats)
 except Exception:
  for a in 'BCDE':write(d/(a+'.json'),dict(status='SCREEN_FAILURE',reason=traceback.format_exc()))
  return
 identical={(): 'A'}
 for a in 'BCDE':
  extra=sorted(choices.get(a,[]),key=lambda v:v['expression'])
  key=tuple(r['expression'] for r in extra)
  if key in identical:
   alias=identical[key];rec=read(d/(alias+'.json'))
   write(d/(a+'.json'),dict(rec,reuse=alias))
  else:
   one(a,extra);identical[key]=a
 print(q,'end',round(time.monotonic()-start,3),flush=True)
if __name__=='__main__':run(sys.argv[1])
