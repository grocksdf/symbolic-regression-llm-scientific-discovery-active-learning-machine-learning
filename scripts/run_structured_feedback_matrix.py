"""Register/run a same-task Run0007-linked retrospective structured loop.

The shared E0 is inherited from the later 53-task development benchmark, NOT
the original Run0007 E arm. All four new arms use identical E0 and reporting.
Historical scores never enter generation, selection or new effect estimates.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent/'hypothesis_mvp')).resolve()
sys.path[:0]=[str(ROOT),str(MAIN)]
import numpy as np
from scripts.run_bank_calibration_factorial import source_identity,runtime_identity,outside_worktrees
from scripts.run_regional_structural_matrix import hash_file,write
from scripts.structured_feedback_loop import run_loop_matrix,ARMS,BACKENDS,CONJUGATE_BACKEND,REFERENCE_BACKEND
from scripts.structured_edit_protocol import PLAN_BUDGET_POLICY,PLAN_FAILURE_POLICY
from scripts import structured_prompt_codec as codec
from hypothesis_mvp.discovery.proposal_runtime import PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS

SCHEMA='run0007-linked-structured-loop-matrix-v1'


def allocation(source_output,audit_scores):
    source_output=outside_worktrees(source_output)
    old=json.loads((source_output/'RUN_FREEZE.json').read_bytes())
    if old.get('confirmation_execution') is not False or len(old['coordinates'])!=106:
        raise ValueError('requires all 106 historical development coordinates')
    records=[json.loads(line) for line in Path(audit_scores).read_text(encoding='utf-8').splitlines() if line.strip()]
    key=lambda r:(r['family'],r['task'],r['seed'])
    if (len(records)!=318 or len({(*key(r),r['arm']) for r in records})!=318
            or any({r['arm'] for r in records if key(r)==k}!={'E','L_no_feedback','L_full'} for k in {key(r) for r in records})
            or {key(r) for r in records}!={key(r) for r in old['coordinates']}
            or len({key(r) for r in old['coordinates']})!=106
            or len({(r['family'],r['task']) for r in old['coordinates']})!=53):
        raise ValueError('complete Run0007 task/seed/arm allocation mismatch')
    data=outside_worktrees(old['hdf5']);data_hash=hash_file(data)
    if any(r['hdf5_sha256']!=data_hash for r in records): raise ValueError('Run0007 dataset changed')
    rows=[]
    for row in old['coordinates']:
        if any(Path(str(row[k])).name!=str(row[k]) for k in ('family','task')):
            raise ValueError('coordinate path traversal')
        bank=source_output/'generation'/row['family']/row['task']/f"seed{row['seed']}"/'SHARED_BLOCK.json'
        shared=json.loads(bank.read_bytes())['shared']
        if shared['task']!=row['task'] or shared['seed']!=row['seed'] or not shared['E0_rows']:
            raise ValueError('shared E0 coordinate mismatch')
        rows.append({**row,'bank':str(bank),'bank_sha256':hash_file(bank)})
    return rows,str(data),data_hash


def prepare(source_output,audit_scores,provider_gate,destination,*,max_total_input_bytes=codec.DEFAULT_RUN_INPUT_BYTES,predictive_backend=CONJUGATE_BACKEND):
    if predictive_backend not in BACKENDS:raise ValueError('unknown predictive backend')
    if type(max_total_input_bytes) is not int or max_total_input_bytes<=0:raise ValueError('positive run input budget required')
    source_output=outside_worktrees(source_output);audit_scores=outside_worktrees(audit_scores)
    gate_path=outside_worktrees(provider_gate);gate=json.loads(gate_path.read_bytes())
    if (gate.get('schema')!='response-free-provider-transport-preflight-v2'
            or gate.get('http_status')!=200 or gate.get('classification')!='transport_2xx'
            or gate.get('openai_completion_contract_valid') is not True
            or gate.get('scientific_data_accessed') is not False):
        raise ValueError('successful response-free provider contract gate required')
    rows,data,data_hash=allocation(source_output,audit_scores)
    env=outside_worktrees(gate['provider_env_path']) if not Path(gate['provider_env_path']).is_relative_to(ROOT) else Path(gate['provider_env_path']).resolve()
    # Credential content is never embedded. Existing .env within benchmark is
    # accepted only as a separately hashed provider input, not a data/output root.
    f={'schema':SCHEMA,'source_output':str(source_output),'audit_scores':str(audit_scores),
       'source_freeze':str(source_output/'RUN_FREEZE.json'),'coordinates':rows,
       'hdf5':data,'hdf5_sha256':data_hash,'provider_gate':str(gate_path),
       'provider_env':str(env),'provider_env_sha256':hash_file(env),'provider_url':gate['base_url'],
       'provider_model':gate['model'],'thinking_type':gate['thinking_type'],'reasoning_effort':gate['reasoning_effort'],
       'mainline':source_identity(MAIN),'benchmark':source_identity(ROOT),'runtime':runtime_identity(),
       'cycles':2,'plans_per_cycle':4,'arms':list(ARMS),'provider_attempts_per_request':2,'max_tokens':16384,
       'plan_budget_policy':PLAN_BUDGET_POLICY,
       'plan_failure_policy':PLAN_FAILURE_POLICY,
       'prompt_codec':codec.CODEC,'input_byte_limits':dict(codec.INPUT_BYTE_LIMITS),
       'fitting_interface':codec.FITTING_INTERFACE,
       'predictive_backend':predictive_backend,
       'reference_core_weight_rule':'equal_unique_fixed_supports_no_structure_evidence' if predictive_backend==REFERENCE_BACKEND else None,
       'reference_unsupported_candidate_policy':'KEEP_BANK_no_retry' if predictive_backend==REFERENCE_BACKEND else None,
       'max_total_input_bytes':max_total_input_bytes,
       'maximum_format_repairs':PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS,
       'retry_empty_content':True,'maximum_provider_attempts':106*len(ARMS)*2*3*2*(1+PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS),
       'maximum_logical_calls':106*len(ARMS)*2*3,'primary':'full_loop_minus_local_static',
       'bootstrap_seed':20261113,'bootstrap_resamples':10000,
       'role_rule':'inherited three_arm_role_indices; original-order equal calibration/admission cycle shards',
       'retrospective_development':True,'historical_E0_reused':False,'later_development_E0_reused':True,
       'historical_scores_used_for_selection':False,'confirmation_access_authorized':False,'test_ood_access_authorized':False,
       'failure_policy':'retain all coordinates; any failure blocks aggregate primary; no retry/replacement',
       'claim_boundary':'Same 53 Run0007 tasks, later shared E0 and new scorer. Controlled new arms only; no direct subtraction from historical +2.994.'}
    for key in ('source_freeze','audit_scores','provider_gate'): f[key+'_sha256']=hash_file(f[key])
    write(outside_worktrees(destination),f);return f


def verify(f):
    if (f['schema']!=SCHEMA or f['arms']!=list(ARMS) or f['cycles']!=2 or f['plans_per_cycle']!=4
            or f.get('plan_budget_policy')!=PLAN_BUDGET_POLICY
            or f.get('plan_failure_policy')!=PLAN_FAILURE_POLICY
            or f.get('prompt_codec')!=codec.CODEC or f.get('input_byte_limits')!=codec.INPUT_BYTE_LIMITS
            or f.get('fitting_interface')!=codec.FITTING_INTERFACE
            or f.get('predictive_backend') not in BACKENDS
            or f.get('reference_core_weight_rule')!=('equal_unique_fixed_supports_no_structure_evidence' if f.get('predictive_backend')==REFERENCE_BACKEND else None)
            or f.get('reference_unsupported_candidate_policy')!=('KEEP_BANK_no_retry' if f.get('predictive_backend')==REFERENCE_BACKEND else None)
            or type(f.get('max_total_input_bytes')) is not int or f['max_total_input_bytes']<=0
            or f.get('maximum_format_repairs')!=PROVIDER_CONTENT_FORMAT_REPAIR_ATTEMPTS
            or not f['retrospective_development'] or f['confirmation_access_authorized'] or f['test_ood_access_authorized']
            or f['provider_attempts_per_request']!=2 or f.get('retry_empty_content') is not True or f['max_tokens']!=16384):
        raise ValueError('unknown structured-loop registration')
    if f['mainline']!=source_identity(MAIN) or f['benchmark']!=source_identity(ROOT) or f['runtime']!=runtime_identity():
        raise ValueError('registered source/runtime changed')
    for key in ('source_freeze','audit_scores','provider_gate','provider_env','hdf5'):
        if hash_file(f[key])!=f[key+'_sha256']: raise ValueError('registered input changed: '+key)
    rows,data,data_hash=allocation(f['source_output'],f['audit_scores'])
    if rows!=f['coordinates'] or data!=f['hdf5'] or data_hash!=f['hdf5_sha256']:
        raise ValueError('historical allocation or E0 changed')
    gate=json.loads(Path(f['provider_gate']).read_bytes())
    if (f['provider_url']!=gate['base_url'] or f['provider_model']!=gate['model']
            or f['thinking_type']!=gate['thinking_type'] or f['reasoning_effort']!=gate['reasoning_effort']
            or f['provider_env']!=str(Path(gate['provider_env_path']).resolve())):
        raise ValueError('provider identity mismatch')


def coordinate(f,row,output,*,input_budget=None):
    import h5py
    from hypothesis_mvp.data.roles import DataRole,RoleDataset
    from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
    from hypothesis_mvp.discovery.proposal_runtime import ProposalRuntime,ProviderSettings,ProviderRoute
    from scripts.provider_transport_preflight import _key
    from scripts.run_gap_candidate_marginal_value import _opened,DATASET_GROUPS,three_arm_role_indices
    key=f"{DATASET_GROUPS[row['family']]}/{row['task']}/train"
    with h5py.File(f['hdf5'],'r') as h:
        ds=h[key];idx=three_arm_role_indices(len(ds),task_name=row['task'],seed=row['seed'])
        fit=RoleDataset(DataRole.DEVELOPMENT,*_opened(ds,idx['discovery_development'],response=True))
        vx,vy=_opened(ds,idx['discovery_validation'],response=True)
    half=len(vx)//2
    left=RoleDataset(DataRole.VALIDATION,vx[:half],vy[:half]);right=RoleDataset(DataRole.VALIDATION,vx[half:],vy[half:])
    ids=lambda a:tuple(str(int(i)) for i in a)
    rows={'fit':ids(idx['discovery_development']),'left':ids(idx['discovery_validation'][:half]),
          'right':ids(idx['discovery_validation'][half:]),'reporting':ids(idx['reporting'])}
    for role,key_role in (('calibration','gap_audit'),('admission','gap_admission')):
        rows[role]=[ids(a) for a in np.array_split(idx[key_role],f['cycles'])]
        if any(len(a)<2 for a in rows[role]): raise ValueError('insufficient independent cycle rows')
    def reader(role,cycle=None):
        selected=rows[role] if cycle is None else rows[role][cycle]
        with h5py.File(f['hdf5'],'r') as h:
            values=_opened(h[key],np.array([int(v) for v in selected]),response=True)
        return selected,RoleDataset(DataRole.VALIDATION,*values)
    settings=ProviderSettings(routes=(ProviderRoute(base_url=f['provider_url'],model=f['provider_model'],
        api_key=_key(Path(f['provider_env']))),),attempts=f['provider_attempts_per_request'],
        retry_empty_content=f['retry_empty_content'],max_tokens=f['max_tokens'],
        thinking_type=f['thinking_type'],reasoning_effort=f['reasoning_effort'])
    runtimes={arm:ProposalRuntime(EquationRuntime(fit.X.shape[1],refit_policy='pcpi-expanded-fixed-inner-v1'),
        fit.X.shape[1],settings,f['plans_per_cycle']) for arm in ARMS}
    if input_budget is None:raise ValueError('shared run input budget required')
    for runtime in runtimes.values():runtime.structured_input_budget=input_budget
    shared=json.loads(Path(row['bank']).read_bytes())['shared']
    return run_loop_matrix(E0=shared['E0_rows'],fit=fit,left=left,right=right,row_ids=rows,
        read_cycle=lambda c,r:reader(r,c),read_reporting=lambda:reader('reporting'),runtimes=runtimes,
        output_root=output,seed=row['seed'],cycles=f['cycles'],plans_per_cycle=f['plans_per_cycle'],predictive_backend=f['predictive_backend'])


def summarize(f,records):
    complete=len(records)==len(f['coordinates']) and all('result' in r for r in records)
    summary={'schema':SCHEMA,'protocol_complete':complete,'row_count':len(records),
             'completed_count':sum('result' in r for r in records),
             'attempted_failure_count':sum('failure' in r and r['failure']!='NotExecutedAfterTerminalFailure' for r in records),
             'not_executed_count':sum(r.get('failure')=='NotExecutedAfterTerminalFailure' for r in records),
             'failure_count':sum('failure' in r for r in records),'primary':None,'contrasts':{},
             'claim_boundary':f['claim_boundary'],'retrospective_development':True}
    if not complete:return summary
    effects={}
    for r in records:
        task=r['coordinate']['family']+'/'+r['coordinate']['task'];result=r['result'];scores=result['scores_relative_to_E0']
        contrasts={**result['contrasts'],'full_loop_minus_local_static':scores['local_feedback_thompson']-scores['local_static_random']}
        for name,value in contrasts.items():effects.setdefault(name,{}).setdefault(task,[]).append(value)
    for name,tasks in effects.items():
        means={t:float(np.mean(v)) for t,v in tasks.items()};v=np.array(list(means.values()))
        rng=np.random.default_rng(f['bootstrap_seed'])
        summary['contrasts'][name]={'task_means':means,'task_mean':float(np.mean(v)),
            'ci95':np.quantile(rng.choice(v,(f['bootstrap_resamples'],len(v))).mean(axis=1),[.025,.975]).tolist()}
    summary['primary']=summary['contrasts'][f['primary']]
    summary['coordinate_compute']=[{'coordinate':r['coordinate'],
        'compute_and_funnel':r['result'].get('compute_and_funnel',{})} for r in records]
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('prepare','source-output','audit-scores','provider-gate','freeze','output-root'):p.add_argument('--'+name,type=Path)
    p.add_argument('--predictive-backend',choices=BACKENDS,default=CONJUGATE_BACKEND)
    a=p.parse_args()
    if a.prepare:
        if not all((a.source_output,a.audit_scores,a.provider_gate)) or a.freeze or a.output_root:p.error('prepare requires source-output, audit-scores, provider-gate')
        f=prepare(a.source_output,a.audit_scores,a.provider_gate,a.prepare,predictive_backend=a.predictive_backend)
        print(json.dumps({'freeze':str(a.prepare),'coordinates':len(f['coordinates']),'maximum_calls':f['maximum_logical_calls']}));return 0
    if not a.freeze or not a.output_root:p.error('run requires freeze and new output-root')
    f=json.loads(a.freeze.read_bytes());verify(f)
    output=outside_worktrees(a.output_root);output.mkdir(parents=True,exist_ok=False);write(output/'FREEZE.json',f)
    input_budget=codec.RunInputBudget(f['max_total_input_bytes'],output/'INPUT_BUDGET_LEDGER')
    records=[]
    for i,row in enumerate(f['coordinates']):
        print(f"[{i+1}/{len(f['coordinates'])}] structured loop {row['task']} seed={row['seed']}",flush=True)
        try: record={'coordinate':row,'result':coordinate(f,row,output/f'coordinate_{i:03d}',input_budget=input_budget)}
        except Exception as e:record={'coordinate':row,'failure':type(e).__name__,'message':str(e)}
        records.append(record);write(output/f'PROGRESS_{i:03d}.json',record)
        if 'failure' in record:
            # Retain all not-run allocations explicitly after an infrastructure or
            # terminal child error; do not burn remaining provider quota.
            for j,pending in enumerate(f['coordinates'][i+1:],start=i+1):
                entry={'coordinate':pending,'failure':'NotExecutedAfterTerminalFailure'}
                records.append(entry);write(output/f'PROGRESS_{j:03d}.json',entry)
            break
    summary=summarize(f,records);write(output/'SUMMARY.json',summary)
    print(json.dumps(summary,indent=2));return 0 if summary['protocol_complete'] else 1


if __name__=='__main__':raise SystemExit(main())
