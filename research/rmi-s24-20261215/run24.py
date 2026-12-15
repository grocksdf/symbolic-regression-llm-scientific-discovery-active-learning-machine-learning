"""Freeze inputs and budgets, generate, then select. Reference access is evaluation-side."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json, os, sys, time, hashlib
from audit24 import H,O,S,R,P,read,save,sha,verify
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import nested as search
import numpy as np
from nested import core
from collections import defaultdict
import gzip

LOCK=H/'RUN_CONTRACT.json'
OLD=O/'rmi_llm_srbench_official_v1_20261214'
AD=H.parents[1]/'experiments_rmi_llm_srbench_v1'
WORKERS=4

def load_gz(p):
    with gzip.open(p,'rt',encoding='utf8') as f: return json.load(f)

def digest(s): return hashlib.sha256(s.encode('utf8')).hexdigest()

def prepared():
    contract=read(LOCK)
    verify(H,contract['source'])
    verify(R/'corrected',contract['repaired'])
    if sha(S/'FROZEN.json')!=contract['baseline_freeze']:
        raise ValueError('Baseline freeze mismatch')
    return contract

def freeze():
    preflight=read(H/'TECHNICAL_PREFLIGHT.json')
    assert preflight['status']=='PASS' and preflight['search_sha']==sha(H/'nested.py')
    b=read(AD/'metadata/BENCHMARK_CONTRACT.json')
    prior=read(S/'RUN_CONTRACT.json')
    old_lock=read(S/'FROZEN.json')
    k=read(H/'KERNEL_RESULTS.json')
    assert k['core_files_unchanged']==717 and k['status']=='PASS_CORRECTNESS_ONLY'
    verify(P,read(P/'SHA256SUMS.json'))
    repaired=read(R/'repair/contract.json')['source']
    verify(R/'corrected',repaired)
    groups=defaultdict(list);jobs={}
    for r in b['tasks']:
        q=r['coordinate']
        info=prior['inputs'][q]
        family=r['family']
        stratum=f'Transform:{info["n"]}' if family=='lsr_transform' else family
        groups[stratum].append((digest('RMI-S24-pilot-v1|'+r['task']),q))
        assert sha(OLD/'requests'/(q+'.json'))==info['request']
        folder=S/'runs'/q
        assert sha(folder/'terminal.json')==old_lock['records'][q]
        files=read(folder/'terminal.json')['files']
        for name in ('A.json','A.json.gz','dictionary.json.gz'):
            assert sha(folder/name)==files[name]
        jobs[q]=dict(seed=info['seed'],input=info['request'],
                     base={n:files[n] for n in ('A.json','A.json.gz','dictionary.json.gz')},
                     dimension=info['n'],stratum=stratum)
    pilot=sorted(q for group,items in groups.items()
                 for _,q in sorted(items)[:1 if group.startswith('Transform:') else 6])
    assert len(pilot)==30 and len(jobs)==240
    save(LOCK,dict(source={n:sha(H/n) for n in ('audit24.py','run24.py','nested.py',
                    'evaluate24.py','test24.py','TECHNICAL_PREFLIGHT.json','KERNEL_RESULTS.json',
                    'OLD_POOL_SUMMARY.json','RMI_S24_RESEARCH_SYNC_AND_SOLUTION/context_kernel.py',
                    'RMI_S24_RESEARCH_SYNC_AND_SOLUTION/PROPOSED_RESEARCH_CONTRACT.json')},
                  repaired=repaired,baseline_freeze=sha(S/'FROZEN.json'),pilot=pilot,jobs=jobs,
                  arms=['A',*search.ARMS],workers=WORKERS,limits=search.LIMITS,
                  test='historical fit/selection only, universal sign domain, raw 20 nodes. S2 0/8 NOT_RUN',
                  grammar='An intercept plus one constructed nonlinear term. G0 explores the frozen restricted dictionary. G1-G4 may recursively edit expressions, with at most one independent internal slot per expression.',
                  search='12 shared starts, up to 2 rounds, four parents, 8 candidates per parent, 2 reserved exploration and 6 prioritized per round. Bounded multistart VP; one fitted feature plus intercept. All trials fit-only.',
                  pilot_gate='All 30 terminal and all arms preserve A. At least one legal added recursive expression per arm overall. All 30 complete without arm errors or reaching hard limits. At least one calibrated, contextual and placebo credit actually exercised.',
                  score='Original assess_symbolic only after all 240 frozen. Primary added pool HIT beyond A, contrasting G1-G0,G2-G1,G3-G2,G3-G4. Full denominators.',
                  budget_compare='Common realized per-task incremental CPU prefix, also charge baseline separately. No from-scratch equal-total-cost superiority claim.',
                  provenance='Seed and row IDs pinned to prior request SHA; no task metadata passed to solver.'))

def select(baseline,offers,X,y):
    ranked=[baseline]
    invalid=0
    for row in offers:
        score=core.score(row,X,y)
        if score is None:
            invalid+=1
        else:
            ranked.append(score)
    return core.best(ranked),invalid

def task(args):
    q,job,limits=args
    d=H/'runs'/q
    d.mkdir(exist_ok=True)
    terminal=d/'DONE.json'
    if terminal.exists():
        assert read(terminal)['contract']==sha(LOCK)
        verify(d,read(terminal)['outputs'])
        return q,'reuse'
    verify(S/'runs'/q,job['base'])
    req_path=OLD/'requests'/(q+'.json')
    assert sha(req_path)==job['input']
    req=read(req_path)
    assert req['task_id']==q
    D=core.validate(req['domain'])
    fit=req['fit']
    X,y=np.array(fit['X']),np.array(fit['y'])
    assert X.shape==(150,job['dimension']) and y.shape==(150,)
    assert len(set(fit['row_ids']))==150 and D==core.universal(X.shape[1])
    dictionary=load_gz(S/'runs'/q/'dictionary.json.gz')['rows']
    old=read(S/'runs'/q/'A.json')
    rms=old['rms']
    assert rms==float(np.sqrt(np.mean(y*y)))
    generated={}
    for arm in search.ARMS:
        try:
            generated[arm]=search.search(X,y/rms,D,dictionary,job['seed'],arm,limits)
        except Exception as e:
            import traceback
            generated[arm]=dict(status='FAILURE',failure=traceback.format_exc(),candidates=[],cost={},elapsed={})
    temp=d/'GENERATION.tmp'
    with gzip.open(temp,'xt',encoding='utf-8') as f: json.dump(generated,f,allow_nan=False)
    temp.rename(d/'GENERATION.json.gz')
    # Selection data is only materialized numerically after generation is sealed.
    st=time.process_time()
    selection=req['selection']
    Xs,ys=np.array(selection['X']),np.array(selection['y'])/rms
    assert len(selection['row_ids'])==50 and not set(fit['row_ids'])&set(selection['row_ids'])
    assert not set(map(tuple,X))&set(map(tuple,Xs))
    base=old['selected']
    assert core.score(base,Xs,ys)==base
    base_set=set()
    with gzip.open(S/'evaluation'/q/'A.csv.gz','rt',encoding='utf-8') as f:
        import csv
        base_set={r['expression'] for r in csv.DictReader(f)}
    assert base['expression'] in base_set
    out={'A':dict(status='SELECTED',top=base,base_count=len(base_set))}
    for arm,g in generated.items():
        candidates=[r for r in g['candidates'] if r['expression'] not in base_set]
        top,bad=select(base,candidates,Xs,ys)
        out[arm]=dict(status=g['status'],top=top,base_count=len(base_set),new_count=len(candidates),selection_invalid=bad)
    save(d/'SELECTION.json',out)
    save(terminal,dict(contract=sha(LOCK),baseline=job['base'],selection_cpu=time.process_time()-st,
                       outputs={k:sha(d/k) for k in ('GENERATION.json.gz','SELECTION.json')}))
    return q,tuple((a,v['status'],v.get('new_count')) for a,v in out.items())

def run(scope):
    contract=prepared()
    (H/'runs').mkdir(exist_ok=True)
    if scope=='full':
        assert read(H/'PILOT_GATE.json')['status']=='PASS'
        coords=sorted(contract['jobs'])
    else:
        coords=contract['pilot']
    with ProcessPoolExecutor(max_workers=contract['workers']) as ex:
        futures={ex.submit(task,(q,contract['jobs'][q],contract['limits'])):q for q in coords}
        for n,f in enumerate(as_completed(futures),1):
            print(n,f.result(),flush=True)
    terminal={q:sha(H/'runs'/q/'DONE.json') for q in coords}
    if scope=='pilot':
        statuses=defaultdict(list);totals=defaultdict(int)
        for q in coords:
            d=H/'runs'/q
            for arm,g in load_gz(d/'GENERATION.json.gz').items():
                statuses[arm].append(g['status'])
                totals[arm]+=read(d/'SELECTION.json')[arm]['new_count']
                for k in ('optimizer','PLACEBO_MOVED','LOCAL_DIRECTION_UNRESOLVED'):
                    totals[f'{arm}_{k}']+=g['cost'].get(k,0)
        passed=all(totals[a]>0 and set(statuses[a])=={'COMPLETE'} for a in search.ARMS)
        passed=passed and totals['G2_optimizer']>0 and totals['G4_PLACEBO_MOVED']>0
        save(H/'PILOT_GATE.json',dict(status='PASS' if passed else 'FAIL',contract=sha(LOCK),
                                    terminals=terminal,totals=totals,statuses=statuses))
        print('PILOT',passed,dict(totals),flush=True)
    else:
        save(H/'FULL_FROZEN.json',dict(contract=sha(LOCK),terminals=terminal))
        print('FULL FROZEN',len(terminal),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['freeze','pilot','full'])
    n=p.parse_args()
    if n.stage=='freeze': freeze()
    else: run(n.stage)
