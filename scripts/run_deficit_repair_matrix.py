"""Three-arm development matrix with a global generation/reporting barrier.

Manifest: development_only=true, blocks=[{task,seed,manifest}], shared_input_bytes.
Each referenced manifest follows run_deficit_structural_repair's explicit NPZ
contract. Its config must be the registered two-cycle pilot configuration.
Preparation hashes files only. No automatic benchmark task/response selection.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent/'hypothesis_mvp')).resolve()
sys.path[:0]=[str(ROOT),str(MAIN)]
import numpy as np
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import run_deficit_structural_repair as single
from scripts.deficit_structural_repair import run_repair_loop
from scripts.structured_prompt_codec import RunInputBudget
from scripts.run_bank_calibration_factorial import source_identity,runtime_identity
from scripts.run_regional_structural_matrix import hash_file,write

SCHEMA='deficit-repair-paired-development-matrix-v1'
ARMS={'local':('local',True),'deficit':('deficit',True),'deficit_static':('deficit',False)}


def prepare(manifest_path,destination):
    manifest_path=single._absolute(manifest_path);destination=single._absolute(destination)
    if destination.exists():raise FileExistsError('freeze exists')
    raw=single._read_json(manifest_path)
    if (set(raw)!={'development_only','blocks','shared_input_bytes'}
            or raw['development_only'] is not True or raw['shared_input_bytes']!=8*1024*1024
            or not isinstance(raw['blocks'],list) or len(raw['blocks'])!=8):
        raise ValueError('explicit eight-block pilot and shared 8 MiB ceiling required')
    blocks=[]
    for row in raw['blocks']:
        if (set(row)!={'task','seed','manifest'} or not isinstance(row['task'],str)
                or not row['task'].strip() or type(row['seed']) is not int):
            raise ValueError('explicit task, seed and development manifest required')
        path=single._absolute(row['manifest'])
        payload=single._manifest_content(single._read_json(path))
        config=single._configuration(payload['config'])
        if (config.seed!=row['seed'] or config.cycles!=2 or config.plans_per_cycle!=4
                or config.execution_slots!=2 or config.selection_slots!=1
                or config.search_mode!='bank_conditional' or config.alpha!=.05
                or config.tested_mixture_count!=48 or config.context_mode!='deficit'
                or config.feedback is not True):
            raise ValueError('pilot budgets, multiplicity or seed mismatch')
        from scripts.predictive_deficit_diagnostics import DeficitConfig
        if config.diagnostic_config!=DeficitConfig():raise ValueError('pilot uses default frozen diagnostic settings')
        if payload['provider']['max_tokens']!=2048:
            raise ValueError('pilot token ceiling is 2048')
        blocks.append({**row,'manifest':str(path),'manifest_sha256':hash_file(path),**payload})
    coordinates={(b['task'],b['seed']) for b in blocks}
    tasks={b['task'] for b in blocks}
    if (len(coordinates)!=8 or len(tasks)!=4
            or any({b['seed'] for b in blocks if b['task']==t}!={3301,3302} for t in tasks)):
        raise ValueError('four tasks each with seeds 3301 and 3302 required')
    if len({digest(b['provider']) for b in blocks})!=1:
        raise ValueError('identical provider contract required')
    freeze={'schema':SCHEMA,'manifest':str(manifest_path),'manifest_sha256':hash_file(manifest_path),
        'blocks':blocks,'arms':ARMS,'shared_input_bytes':raw['shared_input_bytes'],
        'mainline':source_identity(MAIN),'benchmark':source_identity(ROOT),'runtime':runtime_identity(),
        'primary':'deficit_minus_local','secondary':'deficit_minus_deficit_static',
        'bootstrap_seed':20261116,'bootstrap_resamples':10000,
        'confirmation_access_authorized':False,'test_ood_access_authorized':False,
        'failure_policy':'terminal_preserve_all_no_aggregate_primary',
        'claim_boundary':'Historical development mechanism pilot; no confirmation or automatic efficacy claim.'}
    freeze['identity']=digest(freeze);write(destination,freeze);return freeze


def verify(f):
    if (f.get('schema')!=SCHEMA or f.get('identity')!=digest({k:v for k,v in f.items() if k!='identity'})
            or f['arms']!={k:list(v) for k,v in ARMS.items()}
            or f['mainline']!=source_identity(MAIN) or f['benchmark']!=source_identity(ROOT)
            or f['runtime']!=runtime_identity() or f['confirmation_access_authorized'] is not False
            or f['test_ood_access_authorized'] is not False):
        raise ValueError('matrix source/runtime/registration mismatch')
    if hash_file(f['manifest'])!=f['manifest_sha256']:raise ValueError('matrix manifest changed')
    for b in f['blocks']:
        if hash_file(b['manifest'])!=b['manifest_sha256']:raise ValueError('block manifest changed')
        payload=single._manifest_content(single._read_json(b['manifest']))
        if any(b[k]!=v for k,v in payload.items()):raise ValueError('block inputs changed')


def summarize(rows):
    contrasts={}
    for name,reference in [('deficit_minus_local','local'),('deficit_minus_deficit_static','deficit_static')]:
        task_values={}
        for task in sorted({r['task'] for r in rows}):
            values=[]
            for seed in (3301,3302):
                paired={r['arm']:r['reporting_log_score_gain'] for r in rows if r['task']==task and r['seed']==seed}
                values.append(paired['deficit']-paired[reference])
            task_values[task]=float(np.mean(values))
        a=np.array(list(task_values.values()));rng=np.random.default_rng(20261116)
        bootstrap=np.mean(rng.choice(a,size=(10000,len(a)),replace=True),axis=1)
        contrasts[name]={'task_means':task_values,'task_mean':float(np.mean(a)),
            'ci95':np.quantile(bootstrap,[.025,.975]).tolist()}
    return contrasts


def execute(freeze_path,output_root):
    freeze_path=single._absolute(freeze_path);root=single._absolute(output_root)
    f=single._read_json(freeze_path);verify(f)
    root.mkdir(parents=True,exist_ok=False)
    (root/'FREEZE.json').write_bytes(freeze_path.read_bytes())
    budget=RunInputBudget(f['shared_input_bytes'],root/'INPUT_BUDGET_LEDGER')
    pending=[];rows=[];completed=[];coordinate=None
    try:
        for i,b in enumerate(f['blocks']):
            for arm,(mode,feedback) in ARMS.items():
                coordinate={'task':b['task'],'seed':b['seed'],'arm':arm}
                folder=root/f'block_{i:02d}'/arm
                fit_ids,fit=single._load_role(b['data']['fit'],DataRole.DEVELOPMENT)
                config=replace(single._configuration(b['config']),context_mode=mode,feedback=feedback)
                runtime=single._make_runtime(b['provider'],fit.X.shape[1],config.plans_per_cycle,budget)
                ids={'fit':fit_ids,'reporting':tuple(b['data']['reporting']['row_ids'])}
                ids.update({role:[tuple(v['row_ids']) for v in b['data'][role]] for role in single.CYCLE_ROLES})
                opened=set()
                def read_cycle(c,role,block=b,seen=opened):
                    if (c,role) in seen:raise ValueError('repeated role read')
                    seen.add((c,role));return single._load_role(block['data'][role][c],DataRole.VALIDATION)
                def read_report(block=b,seen=opened):
                    if not (root/'GENERATION_FROZEN.json').exists() or len(seen)!=10:
                        raise ValueError('matrix reporting barrier not reached')
                    return single._load_role(block['data']['reporting'],DataRole.VALIDATION)
                capability=run_repair_loop(E0=b['E0'],fit=fit,fit_ids=fit_ids,row_ids=ids,
                    read_cycle=read_cycle,read_reporting=read_report,runtime=runtime,output_root=folder,
                    config=config,defer_reporting=True)
                pending.append((dict(coordinate),capability))
                completed.append({**coordinate,'final_bank_sha256':hash_file(folder/'FINAL_BANK_FROZEN.json')})
        write(root/'GENERATION_FROZEN.json',{'coordinates':completed,'registered_count':24})
        for coordinate,capability in pending:
            result=capability.finalize();rows.append({**coordinate,**result})
        result={'schema':SCHEMA,'protocol_complete':True,'row_count':24,'rows':rows,
            'contrasts':summarize(rows),'shared_reserved_input_bytes':budget.reserved,
            'efficacy_demonstrated':False,'confirmation_accessed':False,'test_ood_accessed':False}
        write(root/'MATRIX_RESULT.json',result);return result
    except Exception as error:
        write(root/'MATRIX_FAILURE.json',{'schema':SCHEMA,'coordinate':coordinate,
            'generation_completed':len(completed),'reporting_completed':len(rows),
            'registered_count':24,'error_type':type(error).__name__,
            'protocol_complete':False,'aggregate_primary':None,'retry_authorized':False})
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',type=Path);p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--output-root',type=Path);a=p.parse_args()
    if a.prepare:
        if a.output_root:p.error('prepare takes no output-root')
        result=prepare(a.prepare,a.freeze);print(json.dumps({'freeze':str(a.freeze),'identity':result['identity']}))
    else:
        if not a.output_root:p.error('output-root required')
        result=execute(a.freeze,a.output_root)
        print(json.dumps({'protocol_complete':result['protocol_complete'],'contrasts':result['contrasts']},indent=2))

if __name__=='__main__':main()
