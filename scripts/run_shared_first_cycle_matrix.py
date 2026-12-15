"""Freeze/execute an explicit development shared-first-cycle experiment.

Input manifest uses {development_only,blocks:[{task,seed,manifest}],shared_input_bytes}.
Block manifests follow the existing explicit development data/provider schema.
No implicit task choice or live provider preflight during preparation.
"""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent/'hypothesis_mvp')).resolve()
sys.path[:0]=[str(ROOT),str(MAIN)]
from scripts import run_deficit_structural_repair as single
from scripts.run_bank_calibration_factorial import source_identity,runtime_identity
from scripts.run_regional_structural_matrix import write,hash_file
from scripts.structured_prompt_codec import RunInputBudget,CODEC,INPUT_BYTE_LIMITS
from scripts.shared_first_cycle_repair import run_shared_matrix
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest

SCHEMA='shared-first-cycle-diagnostic-matrix-freeze-v1'

def inputs(path):
    raw=single._read_json(path)
    if (set(raw)!={'development_only','blocks','shared_input_bytes'} or raw['development_only'] is not True
            or not isinstance(raw['blocks'],list) or not raw['blocks']
            or type(raw['shared_input_bytes']) is not int or raw['shared_input_bytes']<=0):
        raise ValueError('explicit development matrix and shared byte ceiling required')
    rows=[];seen=set()
    for r in raw['blocks']:
        if (set(r)!={'task','seed','manifest'} or not isinstance(r['task'],str) or not r['task']
                or type(r['seed']) is not int or r['seed']<0 or (r['task'],r['seed']) in seen):
            raise ValueError('unique task/seed identities required')
        seen.add((r['task'],r['seed']));p=single._absolute(r['manifest'])
        block=single._manifest_content(single._read_json(p));cfg=single._configuration(block['config'])
        if (cfg.seed!=r['seed'] or cfg.cycles!=2 or not cfg.feedback or cfg.context_mode!='deficit'
                or cfg.bind_diagnostic_targets or cfg.track_diagnostic_evidence
                or cfg.tested_mixture_count!=3*len(raw['blocks'])):
            raise ValueError('shared-prefix config and total admission count mismatch')
        rows.append({**r,'manifest':str(p),'manifest_sha256':hash_file(p),**block})
    # A single matrix varies seeds only; every arm otherwise has one protocol.
    configs=[{k:v for k,v in b['config'].items() if k!='seed'} for b in rows]
    if any(v!=configs[0] for v in configs) or len({digest(b['provider']) for b in rows})!=1:
        raise ValueError('common config/provider required')
    return {'blocks':rows,'shared_input_bytes':raw['shared_input_bytes']}

def prepare(manifest,destination,*,intervention='diagnostic_exposure'):
    manifest=single._absolute(manifest);destination=single._absolute(destination)
    if destination.exists():raise FileExistsError('freeze exists')
    payload=inputs(manifest)
    if intervention not in ('diagnostic_exposure','evidence_tracking'):
        raise ValueError('unknown intervention')
    f={'schema':SCHEMA,'manifest':str(manifest),'manifest_sha256':hash_file(manifest),**payload,
        'mainline':source_identity(MAIN),'benchmark':source_identity(ROOT),'runtime':runtime_identity(),
        'prompt_codec':CODEC,'input_limits':INPUT_BYTE_LIMITS,
        'intervention':intervention,
        'primary':('diagnostic_exposed_minus_masked_after_shared_prefix' if intervention=='diagnostic_exposure'
            else 'evidence_tracking_minus_original_diagnostic_after_shared_prefix'),
        'history_exposure':'masked_in_both_branches','catalog':'same_shared_deployed_Bank',
        'confirmation_access_authorized':False,'test_ood_access_authorized':False,
        'failure_policy':'terminal_preserve_no_reporting_before_global_freeze',
        'maximum_logical_calls':len(payload['blocks'])*3*(1+payload['blocks'][0]['config']['execution_slots']),
        'bootstrap_seed':20261116,'bootstrap_resamples':10000,
        'claim_boundary':'Development paired diagnostic exposure after one shared first cycle; no stale-refresh/full-feedback/confirmation claim.'}
    f['identity']=digest(f);write(destination,f);return f

def verify(f):
    if (f.get('schema')!=SCHEMA or f.get('identity')!=digest({k:v for k,v in f.items() if k!='identity'})
            or f.get('intervention') not in ('diagnostic_exposure','evidence_tracking')
            or f['mainline']!=source_identity(MAIN) or f['benchmark']!=source_identity(ROOT)
            or f['runtime']!=runtime_identity() or f['prompt_codec']!=CODEC or f['input_limits']!=INPUT_BYTE_LIMITS
            or f['confirmation_access_authorized'] is not False or f['test_ood_access_authorized'] is not False
            or hash_file(f['manifest'])!=f['manifest_sha256']):
        raise ValueError('registered source/runtime/protocol changed')
    payload=inputs(f['manifest'])
    if any(f[k]!=v for k,v in payload.items()):raise ValueError('registered inputs changed')

def execute(freeze_path,output_root):
    freeze_path=single._absolute(freeze_path);root=single._absolute(output_root)
    f=single._read_json(freeze_path);verify(f)
    root.mkdir(parents=True,exist_ok=False)
    (root/'FREEZE.json').write_bytes(freeze_path.read_bytes())
    try:
        budget=RunInputBudget(f['shared_input_bytes'],root/'INPUT_BUDGET_LEDGER')
        blocks=[]
        for b in f['blocks']:
            fit_ids,fit=single._load_role(b['data']['fit'],DataRole.DEVELOPMENT)
            ids={'fit':fit_ids,'reporting':tuple(b['data']['reporting']['row_ids'])}
            ids.update({r:[tuple(e['row_ids']) for e in b['data'][r]] for r in single.CYCLE_ROLES})
            def read(c,r,source=b):
                return single._load_role(source['data'][r][c],DataRole.VALIDATION)
            def report(source=b):
                if not (root/'matrix'/'ALL_BRANCHES_FROZEN.json').exists():
                    raise ValueError('global reporting barrier missing')
                return single._load_role(source['data']['reporting'],DataRole.VALIDATION)
            blocks.append({'task':b['task'],'seed':b['seed'],'E0':b['E0'],'fit':fit,'fit_ids':fit_ids,
                'row_ids':ids,'read_cycle':read,'read_reporting':report})
        def factory(i,stage):
            b=f['blocks'][i]
            return single._make_runtime(b['provider'],blocks[i]['fit'].X.shape[1],
                b['config']['plans_per_cycle'],budget)
        result=run_shared_matrix(blocks=blocks,runtime_factory=factory,output_root=root/'matrix',
            config=single._configuration(f['blocks'][0]['config']),intervention=f['intervention'])
        import numpy as np
        means=np.array(list(result['task_means'].values()));rng=np.random.default_rng(f['bootstrap_seed'])
        bootstrap=rng.choice(means,size=(f['bootstrap_resamples'],len(means)),replace=True).mean(axis=1)
        result['task_bootstrap_ci95']=np.quantile(bootstrap,[.025,.975]).tolist()
        result['shared_reserved_input_bytes']=budget.reserved
        write(root/'RESULT.json',result);return result
    except Exception as error:
        write(root/'FAILURE.json',{'error_type':type(error).__name__,'protocol_complete':False,
            'aggregate_primary':None,'retry_authorized':False})
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',type=Path)
    p.add_argument('--freeze',required=True,type=Path);p.add_argument('--output-root',type=Path)
    p.add_argument('--intervention',choices=('diagnostic_exposure','evidence_tracking'),default=None)
    a=p.parse_args()
    if a.prepare:
        if a.output_root:p.error('prepare has no output-root')
        f=prepare(a.prepare,a.freeze,intervention=a.intervention or 'diagnostic_exposure');print(json.dumps({'identity':f['identity'],'freeze':str(a.freeze)}))
    else:
        if a.intervention:p.error('intervention is specified at preparation only')
        if not a.output_root:p.error('output-root required')
        r=execute(a.freeze,a.output_root)
        print(json.dumps({k:r[k] for k in ('protocol_complete','task_mean','task_bootstrap_ci95')},indent=2))
if __name__=='__main__':main()
