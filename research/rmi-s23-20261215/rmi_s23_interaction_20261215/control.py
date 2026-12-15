from pathlib import Path
import os,sys,time,json,subprocess,hashlib,collections,platform
H=Path(__file__).resolve().parent
ROOT=H.parents[1];CORE=H.parent/'rmi_reciprocal_repair_20261215'/'corrected'
OLD=H.parent/'rmi_llm_srbench_official_v1_20261214'
sys.path.insert(0,str(ROOT/'experiments_rmi_llm_srbench_v1'))
import adapter
read,sha,write=adapter.read,adapter.sha,adapter.write
F=H/'RUN_CONTRACT.json'
def verify():
 assert adapter.check_core(ROOT/'rmi_v93_external_20261210')==717
 c=read(F)
 for name,root in [('runner',H),('core',CORE)]:
  for k,v in c[name].items():assert sha(root/k)==v
 assert sha(OLD/'RUN_FROZEN.json')==c['historical_freeze']
 return c
def prepare():
 assert __debug__ and not F.exists()
 os.environ.update(adapter.env())
 from worker import inputs,opportunities,SLOTS,BLOCK
 import scipy,numpy as np
 old=read(OLD/'RUN_FROZEN.json')
 assert old['requests_manifest_sha256']==sha(OLD/'REQUESTS_FROZEN.json')
 manifest=read(OLD/'REQUESTS_FROZEN.json')['records']
 assert adapter.check_core(ROOT/'rmi_v93_external_20261210')==717
 core=read(CORE.parent/'repair/contract.json')['source']
 for k,v in core.items():assert sha(CORE/k)==v
 runner={k:sha(H/k) for k in ['control.py','worker.py','interaction.py','checks.py','tests.json']}
 for k,v in read(H/'tests.json')['code'].items():assert runner[k]==v
 assert read(H/'tests.json')['passed']==7
 jobs={};start=time.monotonic()
 for q,v in manifest.items():
  r=OLD/'requests'/(q+'.json');b=OLD/'runs'/q/'B.json'
  assert sha(r)==v['request_sha256'] and sha(b)==old['records'][q]['artifacts']['B.json']
  x=read(r);X,y,T,t,D,rms=inputs(x);assert x['task_id']==q
  # Only resource metadata. No evaluation, no vault.
  raw=b.read_bytes();g=json.loads(raw.split(b'"dictionary":',1)[1].split(b'"dictionary_audit":',1)[0].strip().rstrip(b','))
  stages=json.loads(raw.split(b'"stages":',1)[1].split(b'"ledger":',1)[0].strip().rstrip(b','))
  caps=[stages.get(str(i),{}).get('shortlist',0) for i in range(1,6)]
  pairs=len(opportunities(g))
  jobs[q]=dict(request=sha(r),baseline=sha(b),seed=v['sample_seed'],width=len(g),ceiling=caps,pairs=pairs,n=X.shape[1])
 assert len(jobs)==240
 info=dict(inputs=jobs,runner=runner,core=core,environment=[sys.version,platform.platform(),np.__version__,scipy.__version__],at=time.time(),historical_freeze=sha(OLD/'RUN_FROZEN.json'),
  resource=dict(available=adapter.memory_available(),cpu=os.cpu_count(),seconds=time.monotonic()-start,largest=max(u['pairs'] for u in jobs.values()),total=sum(u['pairs'] for u in jobs.values()),opportunity_tasks=sum(u['pairs']>0 for u in jobs.values())),
  population='All 240 historical train requests. Retrospective development, no independent confirmation. Universal domain. No test/OOD. References after global freeze only.',
  arms=dict(A='proof-corrected v9.3 coupled5',B='uniform seeded random over deduplicated eligible product groups',C='max across decompositions of min parent cross-fit SSE gain over intercept',D='whole product cross-fit SSE gain over intercept',E='whole product cross-fit SSE gain over fold-specific sparse opponent: intercept plus up to four forward OLS additions from eligible original dictionary'),
  budget=dict(slots=SLOTS,block=BLOCK,folds='3 fit-only, seed from frozen sample, group equal X, greedy size balance. 150 fit / 50 selection',svd='per depth original B request count upper bound on original shortlist, overflow in ascending projected loss then support. Count actual. No changes to beam, legal checks or MDL.',wall_limit_per_task_s=900,workers=6,threads=1,nodes=20,max_terms=5,accounting='shared screening; cached identical original support rendering. Reuse A on empty expansion. Record per-arm counts, wall time and fallback SVD. Not equal total resources.'),
  primary='E-D delivered original pool topology HIT over all registered tasks. Also report E-A, D-C and E-B secondary; count transitions. Top1, exact, selection NMSE, legality, added formula attribution and costs descriptive. No formal secondary claims.',
  stats='Task equal, Transform base ID / Synth task clustered bootstrap 10000 draws seed 2601, descriptive 95% interval. Also preset opportunity subset and known pairs. No minimum effect threshold or new performance authorization. No changes on observed results.',
  safety='Keep unknown/failure/timeout separate, never drop. Any HIT then HIT else any UNKNOWN then UNKNOWN else NO_HIT. No output not a delivered hit. Flag any additional lost selection, invalid predictions or increased complete-pair mean selection NMSE. No claims from reused selection or historical families. Original evaluator 20 s retrospective timing guard per new expression.',
  scoring='Same archived assess_symbolic, wrapper response_rms .17g, same task and expression cache only after freeze. Top1 original best. Score per-cap split separately. No held-out labels.')
 write(F,info);print('LOCK',sha(F),info['resource'],flush=True)
def terminal(d,rc,sec):
 rr={}
 for a in 'ABCDE':
  p=d/(a+'.json')
  if not p.exists():write(p,dict(status='TIMEOUT' if rc=='TIMEOUT' else 'INTERRUPTED' if rc=='STOP' else 'PROCESS_FAILURE'))
  rr[a]=read(p)['status']
 write(d/'terminal.json',dict(rc=rc,status=rr,wall=sec,files={p.name:sha(p) for p in d.iterdir() if p.is_file()}))
 return rr
def run():
 c=verify();out=H/'runs';out.mkdir(exist_ok=True)
 assert not (H/'FROZEN.json').exists()
 tasks=c['inputs'];pending=sorted(tasks,key=lambda q:(-tasks[q]['width'],q))
 n=0;active={}
 for q in list(pending):
  d=out/q
  if not d.exists():continue
  if not (d/'terminal.json').exists():
   raise RuntimeError('incomplete process requires explicit local recovery '+q)
  pending.remove(q);n+=1
 while pending or active:
  for pr,(q,d,t) in list(active.items()):
   rc=pr.poll()
   if rc is None and time.monotonic()-t>c['budget']['wall_limit_per_task_s']:
    pr.kill();pr.wait();rc='TIMEOUT'
   if rc is not None:
    rr=terminal(d,rc,time.monotonic()-t)
    n+=1;del active[pr]
    print(time.strftime('%H%M%S'),n,q,rc,dict(collections.Counter(rr.values())),round(time.monotonic()-t,2),adapter.memory_available()//2**20,flush=True)
  if pending and len(active)<c['budget']['workers'] and (not active or adapter.memory_available()>1050*2**20):
   q=pending.pop(0);d=out/q;d.mkdir()
   with (d/'out.log').open('xb') as a,(d/'err.log').open('xb') as b:
    proc=subprocess.Popen([sys.executable,'-B',str(H/'worker.py'),q],cwd=ROOT,env=adapter.env(),stdout=a,stderr=b)
   active[proc]=(q,d,time.monotonic())
  time.sleep(.4)
 verify()
 lock={}
 for q,x in tasks.items():
  d=out/q;term=read(d/'terminal.json')
  assert sha(OLD/'requests'/(q+'.json'))==x['request']
  assert all(sha(d/k)==v for k,v in term['files'].items())
  lock[q]=sha(d/'terminal.json')
 write(H/'FROZEN.json',dict(contract=sha(F),records=lock,at=time.time()))
 print('FROZEN',len(lock),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='run':run()
