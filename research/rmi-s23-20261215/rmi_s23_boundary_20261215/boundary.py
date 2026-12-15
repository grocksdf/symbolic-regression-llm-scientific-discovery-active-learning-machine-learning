from pathlib import Path
import sys,json,collections,gzip,csv,time
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent/'rmi_s23_interaction_20261215'))
from score import *
def task(x):
 q,item,hashterm=x;d=H/'runs'/q
 assert sha(d/'terminal.json')==hashterm
 for k,v in read(d/'terminal.json')['files'].items():assert sha(d/k)==v
 ref=audit.reference(item);cache={};out={}
 with gzip.open(P/(q+'.csv.gz'),'wt',encoding='utf8',newline='') as f:
  w=csv.writer(f);w.writerow(['arm','support','nodes','id','state','reason','all_variants_over','exact'])
  for a in 'ABCDE':
   v=read(d/(a+'.json'))
   if v.get('reuse'):out[a]=out[v['reuse']];continue
   g=load(d/(a+'.json.gz'));ct=collections.Counter();witness=[]
   for s in g['supports']:
    r=s.get('render',{})
    for b in r.get('variants',[]):
     if b['nodes']<=20:continue
     e=b['expression']
     if e not in cache:cache[e]=assess(ref,f"({g['rms']:.17g})*({e})")
     st,ex,reason=cache[e];ct[st]+=1
     w.writerow([a,s['support'],b['nodes'],digest(e),st,reason,r['status']=='CAP',ex])
     if st=='HIT':witness.append([e,b['nodes'],r['status']])
   out[a]=dict(count=ct,hits=witness)
   del g
 write(P/(q+'.json'),out)
 return q,len(cache)
if __name__=='__main__':
 c=verify();fr=read(H/'FROZEN.json')
 for rec in read(H/'PACK_VERIFIED.json').values():assert sha(H.parent/rec['path'])==rec['sha256']
 assert sha(H/'FROZEN.json')==read(H/'EVALUATION_COMPLETE.json')['freeze']
 items=read(PR/'INPUT_LOCK.json')['inputs']
 write(P/'LOCK.json',dict(code=sha(Path(__file__)),freeze=sha(H/'FROZEN.json'),policy='all >20 variants including alternate renders, unchanged historical assessor, no refit; unknown preserved'))
 with cf.ProcessPoolExecutor(max_workers=6) as pool:
  jobs=[pool.submit(task,(q,items[q],fr['records'][q])) for q in sorted(items,key=lambda q:-c['inputs'][q]['width'])]
  for i,j in enumerate(cf.as_completed(jobs)):print(i+1,*j.result(),flush=True)
