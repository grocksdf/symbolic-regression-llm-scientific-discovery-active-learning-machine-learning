"""Prepare/execute the historical-development S2 material-obligation matrix."""
import argparse
from dataclasses import asdict
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MAIN=Path(os.environ.get('HYPOTHESIS_MVP_ROOT',ROOT.parent/'hypothesis_mvp')).resolve()
sys.path[:0]=[str(ROOT),str(MAIN)]
from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.config import SymbolicConfig
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.proposal_runtime import ProposalRuntime,ProviderSettings,ProviderRoute,strict_json_loads,ProtocolError
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.symbolic import EngineScheduler
from hypothesis_mvp.symbolic.scheduler import EngineExecutionError
from hypothesis_mvp.discovery.contracts import json_safe
from scripts import run_deficit_structural_repair as io
from scripts.run_regional_structural_matrix import write,hash_file
from scripts.run_bank_calibration_factorial import source_identity,runtime_identity
from scripts.run_formula_discovery_evaluation_matrix import bind_truth,read_truth
from scripts.structured_prompt_codec import INPUT_BYTE_LIMITS,RunInputBudget
from scripts.s2_plan_contract import SCHEMA as PLAN_CONTRACT_V1
from scripts.s2_material_matrix import run_matrix,ROLES
from scripts.structured_feedback_loop import Law,REFERENCE_BACKEND
from scripts.provider_transport_preflight import _key

SCHEMA='s2-material-matrix-freeze-v1'
ENGINE={'engines':['pysr','polynomial_lasso'],'repeats':1,'evaluation_budget':4,
        'max_retries':0,'parallel':False,'max_workers':1,'timeout_s':300.0,
        'symbolic':asdict(SymbolicConfig(expression_contract='pcpi-expanded-fixed-inner-v1',niterations=12,mcts_max_iterations=12))}
ALGORITHM={'predictor':REFERENCE_BACKEND,'fit':'fixed-inner/refitted-outer','plans':4,'execution_slots_per_arm':2,
           'plan_selection':'seeded random','search':'bank_conditional','selection_slots':1,
           'alpha':.05,'tested_mixture_count':32,'feedback':False,'cycles':1,
           'format_repair':False,'provider_attempts':3,'max_tokens':2048,'engine':ENGINE,
           'primary':'Top1 topology_AND_ID_allpoint_accuracy_advisory_minus_required',
           'primary_definition':'topology_AND_allpoint_numeric_accuracy_not_exact_recovery',
           'policy':{'raw_ast_nodes':512,'max_component_terms':32,'relative_tolerance':.1,'relative_denominator_floor':1e-12}}


class NoFormatRepairRuntime(ProposalRuntime):
    """One content response only; inherited transport preserves attempt ledger."""
    record_invalid_output = False

    def complete_json(self,*,system_message,payload):
        self.call_count+=1
        messages,prompt_hash=self._messages(payload,system_message)
        content,telemetry=self._request(messages,prompt_hash)
        try:
            parsed = strict_json_loads(content)
            if not isinstance(parsed,dict):
                raise ProtocolError('root_must_be_object')
        except ProtocolError:
            if not self.record_invalid_output:
                raise
            return None, {**telemetry, 'invalid_output':{
                'reason':'invalid_model_json', 'content_identity':digest(content),
            }}
        return parsed,telemetry


def build_initial_bank(fit,ids,folder,seed):
    symbolic=SymbolicConfig(**ENGINE['symbolic']);symbolic.mcts_random_seed=seed
    options={k:v for k,v in ENGINE.items() if k!='symbolic'}
    workspace=Path(folder)/'engine_workspace';workspace.mkdir()
    previous=Path.cwd()
    try:
        os.chdir(workspace)  # PySR ancillary files stay outside both Git worktrees.
        try:
            engines=EngineScheduler().run(config=symbolic,X_train=fit.X,y_train=fit.y,X_val=fit.X,y_val=fit.y,
                base_seed=seed,**options)
        except EngineExecutionError as error:
            write(Path(folder)/'ENGINE_FAILURE.json',{'error_type':type(error).__name__,
                'run_records':list(error.run_records),'retry_authorized':False,'silent_degradation':False})
            raise
    finally:os.chdir(previous)
    write(Path(folder)/'ENGINE_RUN.json',json_safe(asdict(engines)))
    if engines.failures or engines.isolated_failures:raise ValueError('engine infrastructure failure; no replacement')
    rows=[];rejections=[]
    for result in engines.all_results:
        row={'expression':result.expression,'source':'engine:'+result.engine,'lineage_id':result.lineage_id}
        try:Law([row],fit,ids,backend=REFERENCE_BACKEND)
        except ValueError as error:rejections.append({'engine':result.engine,'reason':str(error)})
        else:rows.append(row)
    rows.append({'expression':'1','source':'registered_constant_anchor'})
    return rows,{'run_records':json_safe(asdict(engines)),'fit_only':True,'candidate_rejections':rejections}


def registered_algorithm(plan_contract=None, *, require_site_expression=False, engine_comparison=False):
    if type(require_site_expression) is not bool or (require_site_expression and plan_contract != PLAN_CONTRACT_V1):
        raise ValueError('site expression verification requires the registered material contract')
    if plan_contract not in (None, PLAN_CONTRACT_V1):
        raise ValueError('unknown S2 plan contract')
    if type(engine_comparison) is not bool:
        raise ValueError('typed Engine-only comparison option required')
    algorithm = dict(ALGORITHM)
    if plan_contract is not None:
        algorithm.update(plan_contract=plan_contract, input_byte_limits=dict(INPUT_BYTE_LIMITS))
    if require_site_expression:
        algorithm['require_site_expression'] = True
    if engine_comparison:
        algorithm.update(engine_comparison=True,
            primary='Top1 topology_AND_ID_allpoint_accuracy_advisory_minus_engine_only',
            secondary_pool='postfreeze_any_joint_success_by_coordinate')
    return algorithm


def prepare(allocation_path,provider_gate,destination,*,continuation_source=None,plan_contract=None,
            require_site_expression=False, engine_comparison=False):
    algorithm = registered_algorithm(plan_contract, require_site_expression=require_site_expression,
                                     engine_comparison=engine_comparison)
    allocation_path=io._absolute(allocation_path);destination=io._absolute(destination)
    if destination.exists():raise FileExistsError('freeze exists')
    allocation=io._read_json(allocation_path)
    if (allocation.get('schema')!='s2-historical-name-shape-allocation-v1' or
        allocation['task_count']!=8 or allocation['block_count']!=16 or
        allocation['seeds']!=[4401,4402] or allocation['fresh_confirmation_authorized'] is not False):raise ValueError('wrong allocation')
    coordinates={(b['task'],b['seed']) for b in allocation['blocks']}
    tasks={t for t,s in coordinates}
    if (len(coordinates)!=16 or len(tasks)!=8 or
        len({t.split('/')[0] for t in tasks})<3 or
        any({s for task,s in coordinates if task==t}!={4401,4402} for t in tasks)):
        raise ValueError('eight paired tasks and family coverage required')
    gate=io._read_json(provider_gate)
    if gate.get('provider_env_sha256')!=hash_file(gate['provider_env_path']):
        raise ValueError('preflight must bind the actual credential file identity')
    provider=io._provider({'provider_env':gate['provider_env_path'],'provider_url':gate['base_url'],
        'provider_model':gate['model'],'reasoning_effort':gate.get('reasoning_effort',''),
        'thinking_type':gate.get('thinking_type',''),'max_tokens':2048,'max_total_input_bytes':8*1024*1024,'provider_gate':str(provider_gate)})
    provider.update(attempts_per_request=3,retry_empty_content=False)
    rows=[];hashes={}
    for record in allocation['blocks']:
        path=Path(record['path'])
        if hash_file(path)!=record['sha256']:raise ValueError('allocation block changed')
        block=io._read_json(path);entries=block['data']
        if set(entries)!=set(ROLES):raise ValueError('explicit eight roles required')
        for e in entries.values():
            if not e['dataset'].endswith('/train'):raise ValueError('train-only development')
            if e['path'] not in hashes:hashes[e['path']]=hash_file(e['path'])
            if hashes[e['path']]!=block['hdf5_sha256']:raise ValueError('HDF5 changed')
            if len(e['indices'])!=len(e['row_ids']) or any(v!=e['dataset']+':'+str(i) for i,v in zip(e['indices'],e['row_ids'])):raise ValueError('physical row identity mismatch')
            e['sha256']=hashes[e['path']]
        flat=[i for e in entries.values() for i in e['row_ids']]
        if len(flat)!=len(set(flat)):raise ValueError('role overlap')
        family,task=block['task'].split('/',1)
        prefix='lsr_transform' if family=='lsr_transform' else 'lsr_synth_'+family
        truth=bind_truth({'path':str(ROOT.parent/'llm-srbench-data/data'/f'{prefix}-00000-of-00001.parquet'),
                          'task':task,'input_symbols':block['input_symbols']})
        rows.append({**block,'truth':truth,'allocation_file':str(path),'allocation_sha256':record['sha256']})
    f={'schema':SCHEMA,'allocation':str(allocation_path),'allocation_sha256':hash_file(allocation_path),
       'blocks':rows,'provider':provider,'algorithm':algorithm,'engine':ENGINE,
       'mainline':source_identity(MAIN),'benchmark':source_identity(ROOT),'runtime':runtime_identity(),
       'confirmation_access_authorized':False,'test_ood_access_authorized':False,
       'retrospective_development':True,'maximum_logical_calls':80,'provider_attempts_max':240,
       'claim_boundary':'Historical development material-obligation mechanism only; separate formula primary and predictive secondary.'}
    if engine_comparison:
        f['claim_boundary'] = ('Historical development shared-E0 paired Top1 comparison. '
                               'Full-pool outcomes are post-freeze diagnostics.')
    if continuation_source is not None:
        from scripts.s2_frozen_recovery import make_reuse_plan
        f['continuation']=make_reuse_plan(continuation_source,rows,algorithm)
        f['claim_boundary']='Exploratory mixed-source development continuation. Inherited and regenerated coordinates reported separately; no original preregistered PASS.'
    f['identity']=digest(f);write(destination,f);return f


def verify(f):
    expected_algorithm = registered_algorithm(f['algorithm'].get('plan_contract'),
        require_site_expression=f['algorithm'].get('require_site_expression', False),
        engine_comparison=f['algorithm'].get('engine_comparison', False))
    if (f.get('schema')!=SCHEMA or f['identity']!=digest({k:v for k,v in f.items() if k!='identity'}) or
        f['algorithm']!=expected_algorithm or f['engine']!=ENGINE or f['mainline']!=source_identity(MAIN) or
        f['benchmark']!=source_identity(ROOT) or f['runtime']!=runtime_identity()):raise ValueError('source/runtime/algorithm changed')
    if f['confirmation_access_authorized'] is not False or f['test_ood_access_authorized'] is not False:raise ValueError('sealed access forbidden')
    if hash_file(f['allocation'])!=f['allocation_sha256']:raise ValueError('allocation changed')
    for block in f['blocks']:
        if hash_file(block['allocation_file'])!=block['allocation_sha256']:raise ValueError('role allocation changed')
    provider=f['provider']
    if hash_file(provider['provider_env'])!=provider['provider_env_sha256'] or hash_file(provider['provider_gate'])!=provider['provider_gate_sha256']:raise ValueError('provider identity changed')
    if 'continuation' in f:
        from scripts.s2_frozen_recovery import make_reuse_plan
        if make_reuse_plan(f['continuation']['source_root'],f['blocks'],expected_algorithm)!=f['continuation']:
            raise ValueError('reused evidence changed')


def execute(freeze_path,output_root):
    f=io._read_json(freeze_path);verify(f);root=io._absolute(output_root)
    if root.exists():raise FileExistsError('new output root required')
    budget=None
    def factory(index,stage):
        nonlocal budget
        if budget is None:
            budget=RunInputBudget(8*1024*1024,root/'INPUT_BUDGET_LEDGER')
            budget.reserved=f.get('continuation',{}).get('inherited_input_reserved_bytes',0)
            if budget.reserved>budget.limit:raise ValueError('inherited input budget already exhausted')
        p=f['provider']
        settings=ProviderSettings(routes=(ProviderRoute(base_url=p['provider_url'],model=p['provider_model'],api_key=_key(Path(p['provider_env']))),),
            attempts=3,retry_empty_content=False,max_tokens=2048,thinking_type=p['thinking_type'],reasoning_effort=p['reasoning_effort'])
        runtime=NoFormatRepairRuntime(EquationRuntime(len(f['blocks'][index]['input_symbols']),refit_policy='pcpi-expanded-fixed-inner-v1'),settings=settings,
                                     n_features=len(f['blocks'][index]['input_symbols']),candidates_per_island=4)
        runtime.record_invalid_output = f['algorithm'].get('engine_comparison', False)
        runtime.structured_input_budget=budget;return runtime
    def reader(index,role):return io._load_role(f['blocks'][index]['data'][role],DataRole.DEVELOPMENT if role=='fit' else DataRole.VALIDATION)
    def builder(index,fit,ids,folder):
        return build_initial_bank(fit,ids,folder,f['blocks'][index]['seed'])
    result=run_matrix(blocks=f['blocks'],read_role=reader,read_truth=lambda i:read_truth(f['blocks'][i]['truth']),
        build_e0=builder,runtime_factory=factory,output_root=root,registration=f,
        reuse={int(k):v for k,v in f['continuation']['reused'].items()} if 'continuation' in f else None,
        initial_reuse={int(k):v for k,v in f['continuation'].get('reused_initial',{}).items()} if 'continuation' in f else None)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',type=Path);p.add_argument('--provider-gate',type=Path)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--output-root',type=Path)
    p.add_argument('--continuation-source',type=Path)
    p.add_argument('--plan-contract',choices=[PLAN_CONTRACT_V1],
                   help='freeze the explicit S2 material commitment protocol at preparation')
    p.add_argument('--require-site-expression', action='store_true',
                   help='freeze the explicit edit destination check at preparation')
    p.add_argument('--engine-comparison', action='store_true',
                   help='freeze the shared-E0 Engine-only control at preparation')
    a=p.parse_args()
    if a.prepare:
        if a.output_root or not a.provider_gate:p.error('prepare requires provider-gate, no output-root')
        print(prepare(a.prepare,a.provider_gate,a.freeze,continuation_source=a.continuation_source,
                      plan_contract=a.plan_contract, require_site_expression=a.require_site_expression,
                      engine_comparison=a.engine_comparison)['identity'])
    else:
        if not a.output_root or a.continuation_source or a.plan_contract or a.require_site_expression or a.engine_comparison:
            p.error('execute takes output-root; plan contract and continuation come only from freeze')
        print(json.dumps(execute(a.freeze,a.output_root)['primary'],indent=2))
if __name__=='__main__':main()
