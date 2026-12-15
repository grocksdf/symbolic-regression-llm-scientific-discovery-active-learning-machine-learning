"""Explicit retrospective primary-only selection diagnostic on frozen proposals.

Prepare reads completed artifact JSON/hashes only; run reopens the same historic
training/calibration/admission/reporting roles. No provider or engine search.
This is not fresh evidence or a replay of unobserved candidate scores: search
scores are recomputed under the existing declared scorer, and their cost is
reported. Saved reporting outcomes never train the selector.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent/'hypothesis_mvp')).resolve()
sys.path[:0]=[str(ROOT),str(MAIN)]

import numpy as np
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.structural_plan_pool import StructuralPlan
from hypothesis_mvp.discovery.predictive_bank_expansion import ExpansionDesign, FrozenPredictiveMixture
from scripts.run_regional_structural_matrix import hash_file,write
from scripts.run_bank_calibration_factorial import source_identity,runtime_identity,outside_worktrees
from scripts.run_predictive_plan_matrix import coordinate
from scripts.predictive_plan_search import CONTRACT, PRIMARY_ONLY_CONTRACT
from scripts.audit_selector_observed_pool import audit_coordinate

SCHEMA='frozen-pool-primary-only-replay-v1'


def verify_completed_coordinate(root,row):
    """Bind the saved generation -> calibration -> admission -> reporting chain.

    This establishes consistency of completed artifacts, not chronology from
    filesystem timestamps or numerical reconstruction of unretained densities.
    Never trust an aggregate success flag to authorize a response-role reopen.
    """
    root=Path(root)
    inputs={}
    def read(name):
        path=root/name
        inputs[str(path.resolve())]=hash_file(path)
        return json.loads(path.read_bytes())
    audit=audit_coordinate(root,inputs)  # Pool digest, arm hashes, and attempt lineage.
    plan=read('PLAN.json');result=read('RESULT.json')
    if (plan['schema']!=CONTRACT or result['schema']!=CONTRACT
            or plan['seed']!=row['seed'] or plan['task_identity']!=row['family']+'/'+row['task']
            or audit['task_identity']!=plan['task_identity']
            or tuple(plan['modes'])!=('random','thompson')
            or set(result['reports'])!={'random','thompson'}
            or not result['protocol_complete'] or not result['pool_shared']):
        raise ValueError('incomplete or crossed historical coordinate identity')
    design=ExpansionDesign(**plan['design'])
    for mode in ('random','thompson'):
        calibration=read(f'{mode}_CALIBRATION_FROZEN.json')
        admission=read(f'{mode}_ADMISSION_FROZEN.json')
        report=result['reports'][mode]
        mixture=FrozenPredictiveMixture(**calibration['mixture'])
        accepted=admission['passed']
        ratios=np.asarray(admission['region_log_predictive_ratios'],dtype=float)
        global_ratio=admission['global_log_predictive_ratio']
        threshold=math.log(design.tested_mixture_count)-math.log(design.alpha)
        if (calibration['schema']!='frozen-predictive-expansion-v1'
                or digest(calibration['design'])!=design.identity
                or mixture.design_identity!=design.identity
                or calibration['mixture_identity']!=mixture.identity
                or admission['schema']!='frozen-predictive-expansion-admission-v1'
                or admission['mixture_identity']!=mixture.identity
                or admission['tested_mixture_count']!=design.tested_mixture_count
                or admission['log_evidence_threshold']!=threshold
                or len(ratios)!=len(design.eligible_regions) or not np.all(np.isfinite(ratios))
                or not np.isfinite(global_ratio) or type(accepted) is not bool
                or accepted!=bool(global_ratio>threshold and np.min(ratios)>=0)
                or report['schema']!='frozen-predictive-expansion-report-v1'
                or report['decision_identity']!=digest(admission)
                or report['mixture_identity']!=mixture.identity
                or report['mixture_accepted']!=accepted
                or report['deployed_identity']!=(mixture.identity if accepted else mixture.component_ids[0])
                or report['reporting_used_for_selection'] is not False
                or not np.all(np.isfinite(list(report['gains'].values())))
                or report['gains']['engine']!=0.
                or report['gains']['screened_predictive_stacking']!=(
                    report['gains']['predictive_stacking'] if accepted else 0.)):
            raise ValueError('historical calibration/admission/reporting chain mismatch')
        for token in (mixture.calibration_digest,admission['admission_density_digest'],report['reporting_density_digest']):
            if not isinstance(token,str) or len(token)!=64 or any(c not in '0123456789abcdef' for c in token):
                raise ValueError('missing historical role density identity')
    return inputs


def load_collection(path,expected_sha,pool_path,expected_pool_sha):
    if hash_file(path)!=expected_sha or hash_file(pool_path)!=expected_pool_sha:
        raise ValueError('frozen proposal artifacts changed')
    collection=json.loads(Path(path).read_bytes())
    plans=[]
    for raw in collection['plans']:
        value=dict(raw)
        if value.get('site_path') is not None: value['site_path']=tuple(value['site_path'])
        plans.append(StructuralPlan(**value))
    pool=json.loads(Path(pool_path).read_bytes())
    if digest({k:v for k,v in pool.items() if k!='identity'})!=pool['identity']:
        raise ValueError('original pool digest invalid')
    if sorted(p.identity for p in plans)!=pool['source_plan_ids']:
        raise ValueError('collection is not the original source of the frozen pool')
    ids=[p for a in collection['audits'] for p in a['plan_ids']]
    if sorted(ids)!=sorted(p.identity for p in plans if p.source=='llm'):
        raise ValueError('proposal provenance is incomplete')
    return (tuple(plans),collection['audits']),pool


def prepare(source_output,destination):
    source_output=outside_worktrees(source_output)
    path=source_output/'FREEZE.json'
    old=json.loads(path.read_bytes())
    if old.get('schema')!='predictive-plan-retrospective-matrix-v2' or not old.get('retrospective_development'):
        raise ValueError('requires completed retrospective selector source')
    complete_path=source_output/'SUMMARY.json'
    complete=json.loads(complete_path.read_bytes())
    if not complete.get('complete') or complete.get('failure_count')!=0:
        raise ValueError('source selector run is incomplete; no success-subset replay')
    if old.get('proposal_context_contract','legacy')!='legacy':
        raise ValueError('this replay version is for the original training-only proposal pool')
    rows=[]
    for i,row in enumerate(old['coordinates']):
        bank=outside_worktrees(row['bank'])
        if hash_file(bank)!=old['files'][str(bank)]:
            raise ValueError('original engine bank changed')
        collection=source_output/f'coordinate_{i:03d}_proposals'/'COLLECTION_FROZEN.json'
        pool=source_output/f'coordinate_{i:03d}'/'PROPOSAL_POOL_FROZEN.json'
        (_, _),saved=load_collection(collection,hash_file(collection),pool,hash_file(pool))
        if saved['task_identity']!=row['family']+'/'+row['task']:
            raise ValueError('frozen pool task mismatch')
        plan_path=source_output/f'coordinate_{i:03d}'/'PLAN.json'
        plan=json.loads(plan_path.read_bytes())
        if plan['seed']!=row['seed'] or plan['task_identity']!=saved['task_identity']:
            raise ValueError('frozen pool coordinate mismatch')
        completed_artifacts=verify_completed_coordinate(source_output/f'coordinate_{i:03d}',row)
        rows.append({**row,'bank_sha256':hash_file(bank),
                     'collection':str(collection),'collection_sha256':hash_file(collection),
                     'pool':str(pool),'pool_sha256':hash_file(pool),'pool_identity':saved['identity'],
                     'original_plan':str(plan_path),'original_plan_sha256':hash_file(plan_path),
                     'registered_blocks':plan['blocks_per_arm'],
                     'completed_artifact_sha256':completed_artifacts})
    keys=[(r['family'],r['task'],r['seed']) for r in rows]
    if not keys or len(keys)!=len(set(keys)): raise ValueError('empty/duplicate coordinates')
    data=outside_worktrees(old['hdf5'])
    if hash_file(data)!=old['hdf5_sha256']: raise ValueError('original dataset changed')
    f={'schema':SCHEMA,'coordinates':rows,'hdf5':str(data),'hdf5_sha256':hash_file(data),
       'source_output':str(source_output),'source_freeze':str(path),'source_freeze_sha256':hash_file(path),
       'source_summary':str(complete_path),'source_summary_sha256':hash_file(complete_path),
       'mainline':source_identity(MAIN),'benchmark':source_identity(ROOT),'runtime':runtime_identity(),
       'selection_contract':PRIMARY_ONLY_CONTRACT,'proposal_context_contract':'legacy',
       'primary':'thompson_minus_random_primary_only_reporting_log_score',
       'aggregation':'average seeds within task, then equally over all registered tasks',
       'bootstrap_seed':20261113,'bootstrap_resamples':20000,'new_provider_calls':0,
       'retrospective_development':True,'confirmation_access_authorized':False,'test_ood_access_authorized':False,
       'failure_policy':'preserve every failure, no replacement, incomplete means no aggregate primary',
       'claim_boundary':'Retrospective frozen-pool selection diagnostic. Original proposals reused, search scores recomputed. Controls train the policy but cannot enter its candidate Bank. Not full-pool oracle or confirmation.'}
    write(outside_worktrees(destination),f)
    return f


def verify(f):
    if f['schema']!=SCHEMA or f['selection_contract']!=PRIMARY_ONLY_CONTRACT: raise ValueError('unknown replay contract')
    if f['mainline']!=source_identity(MAIN) or f['benchmark']!=source_identity(ROOT): raise ValueError('source changed')
    if f['runtime']!=runtime_identity(): raise ValueError('runtime changed')
    for key in ('hdf5','source_freeze','source_summary'):
        if hash_file(f[key])!=f[key+'_sha256']: raise ValueError('frozen input changed: '+key)
    old=json.loads(Path(f['source_freeze']).read_bytes())
    inherited=old['coordinates']
    if (len(f['coordinates'])!=len(inherited)
            or any(any(row.get(k)!=value for k,value in source_row.items())
                   for row,source_row in zip(f['coordinates'],inherited))
            or str(Path(old['hdf5']).resolve())!=f['hdf5']
            or old['hdf5_sha256']!=f['hdf5_sha256']
            or not f['retrospective_development']
            or f['confirmation_access_authorized'] or f['test_ood_access_authorized']
            or f['proposal_context_contract']!='legacy' or f['new_provider_calls']!=0):
        raise ValueError('historical allocation or replay permissions changed')
    for row in f['coordinates']:
        for key in ('bank','collection','pool','original_plan'):
            if hash_file(row[key])!=row[key+'_sha256']: raise ValueError('coordinate input changed: '+key)
        plan=json.loads(Path(row['original_plan']).read_bytes())
        if (plan['seed']!=row['seed'] or plan['task_identity']!=row['family']+'/'+row['task']
                or plan['blocks_per_arm']!=row['registered_blocks']):
            raise ValueError('historical selection budget or coordinate changed')
        complete=verify_completed_coordinate(Path(row['original_plan']).parent,row)
        if complete!=row['completed_artifact_sha256']:
            raise ValueError('completed historical artifact identity changed')


def summarize(f,rows):
    complete=len(rows)==len(f['coordinates']) and all('result' in r for r in rows)
    result={'schema':SCHEMA,'complete':complete,'row_count':len(rows),'registered_row_count':len(f['coordinates']),
            'failure_count':sum('failure' in r for r in rows),'task_mean_effect':None,'ci95':None,
            'claim_boundary':f['claim_boundary'],'new_provider_calls':0,'retrospective_development':True}
    if not complete: return result
    grouped={}
    for r in rows:
        reports=r['result']['reports']
        gain=lambda arm: reports[arm]['gains']['screened_predictive_stacking']
        grouped.setdefault(r['coordinate']['family']+'/'+r['coordinate']['task'],[]).append(gain('thompson')-gain('random'))
    means={k:float(np.mean(v)) for k,v in grouped.items()};v=np.array(list(means.values()))
    rng=np.random.default_rng(f['bootstrap_seed'])
    result.update(task_means=means,task_mean_effect=float(np.mean(v)),
        ci95=np.quantile(rng.choice(v,(f['bootstrap_resamples'],len(v))).mean(axis=1),[.025,.975]).tolist())
    return result


def execute(f,output):
    verify(f)
    output=outside_worktrees(output);output.mkdir(parents=True,exist_ok=False)
    write(output/'FREEZE.json',f)
    rows=[]
    for i,row in enumerate(f['coordinates']):
        print(f"[{i+1}/{len(f['coordinates'])}] frozen pool {row['task']} seed={row['seed']}",flush=True)
        try:
            proposals,pool=load_collection(row['collection'],row['collection_sha256'],row['pool'],row['pool_sha256'])
            from scripts.run_predictive_plan_matrix import selection_blocks
            if selection_blocks(len(pool['rows']))!=row['registered_blocks']:
                raise ValueError('historical scoring-slot allocation changed')
            result=coordinate(f,row,output/f'coordinate_{i:03d}',frozen_proposals=proposals,
                              expected_pool_identity=row['pool_identity'])
            entry={'coordinate':row,'result':result}
        except Exception as error:
            entry={'coordinate':row,'failure':type(error).__name__,'message':str(error)}
        rows.append(entry);write(output/f'PROGRESS_{i:03d}.json',entry)
    summary=summarize(f,rows);write(output/'SUMMARY.json',summary)
    print(json.dumps(summary,indent=2));return 0 if summary['complete'] else 1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',type=Path);p.add_argument('--source-output',type=Path)
    p.add_argument('--freeze',type=Path);p.add_argument('--output-root',type=Path)
    a=p.parse_args()
    if a.prepare:
        if not a.source_output or a.freeze or a.output_root: p.error('prepare needs only --source-output and --prepare')
        prepare(a.source_output,a.prepare);print('Prepared:',a.prepare);return 0
    if not a.freeze or not a.output_root or a.source_output: p.error('run requires --freeze and --output-root')
    return execute(json.loads(a.freeze.read_bytes()),a.output_root)


if __name__=='__main__': raise SystemExit(main())
