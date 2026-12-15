import json
from pathlib import Path
import numpy as np
import pytest
from hypothesis_mvp.data.roles import RoleDataset,DataRole
from scripts.s2_material_matrix import run_matrix,ROLES
from scripts.run_s2_material_matrix import NoFormatRepairRuntime
from scripts import run_s2_material_matrix as runner
from hypothesis_mvp.discovery.proposal_runtime import ProviderSettings,ProtocolError
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime


class Provider:
    def __init__(self):self.calls=[]
    def complete_json(self,*,system_message,payload):
        self.calls.append(payload)
        if payload['stage']=='propose':
            result={'plans':[{'parent_index':0,'site_path':[],'materials':[],
                             'operation':op,'rationale':'synthetic plan '+str(i)}
                             for i,op in enumerate(('replace','new_skeleton','add','multiply'))]}
        else:result={'plan_id':payload['plan_id'],'replacement':'x0**2'}
        return result,{'provider_outcomes':[{'provider_http_status':200,'provider_prompt_tokens':5,'provider_completion_tokens':5}]}


class ContractProvider(Provider):
    invalid_operations = ()

    def complete_json(self, **kwargs):
        result, cost = super().complete_json(**kwargs)
        for row in result.get('plans', []):
            row['material_expressions'] = ['x0'] if row['operation'] in self.invalid_operations else []
        return result, cost


def execute(root,shift=0,broken=False,fail_block=None,reuse=None,initial_reuse=None,
            plan_contract=None,provider_type=None,require_site_expression=False,engine_comparison=False,
            fail_calibration_at=None):
    datasets={};blocks=[];providers=[];opened=[]
    for i in range(2):
        roles={}
        for j,role in enumerate(ROLES):
            x=(np.linspace(.2,2,36)+.003*j+.0001*i)[:,None]
            y=3*x[:,0]**2+.01*np.sin(17*x[:,0])+(shift if role=='reporting' else 0)
            ids=tuple(f'b{i}:{role}:{k}' for k in range(len(x)))
            datasets[i,role]=(ids,RoleDataset(DataRole.DEVELOPMENT if role=='fit' else DataRole.VALIDATION,x,y))
            roles[role]={'row_ids':list(ids)}
        blocks.append({'task':'synthetic-task','seed':i,'data':roles,'truth':{'fixture':'same deferred truth'}})
    def read(i,role):
        if i == fail_calibration_at and role == 'calibration':
            raise RuntimeError('synthetic interruption after completed pair')
        if role=='reporting':assert (root/'ALL_GENERATIONS_AND_TOP1_FROZEN.json').exists()
        opened.append((i,role));return datasets[i,role]
    def truth(i):
        assert (root/'ALL_GENERATIONS_AND_TOP1_FROZEN.json').exists()
        return {'expression':'3*x0**2','input_symbols':['x0']}
    def factory(i,stage):
        if reuse is not None and i in reuse:raise AssertionError('provider called for reused coordinate')
        if initial_reuse and i in initial_reuse and stage=='shared_plan':raise AssertionError('shared plan requested twice')
        if initial_reuse and initial_reuse.get(i, {}).get('completed_pair'):
            raise AssertionError('completed pair was requested again')
        class Broken(Provider):
            def complete_json(self,**kwargs):raise RuntimeError('synthetic transport failure')
        provider = provider_type or (ContractProvider if plan_contract else Provider)
        p=Broken() if broken else provider();providers.append(p);return p
    def e0(i,fit,ids,folder):
        assert fit.role is DataRole.DEVELOPMENT
        assert not any(r!='fit' for _,r in opened)
        # The second block may start after block 0's other roles; assert only its own scope.
        return [{'expression':'x0','source':'synthetic_engine'}],{'fit_only':True}
    def scoped_e0(i,fit,ids,folder):
        if reuse is not None and i in reuse:raise AssertionError('E0 refitted for reused coordinate')
        if initial_reuse and i in initial_reuse:raise AssertionError('initial checkpoint refitted')
        if i==fail_block:raise RuntimeError('synthetic interruption after completed block')
        assert [r for block,r in opened if block==i]==['fit']
        return [{'expression':'x0','source':'synthetic_engine'}],{'fit_only':True}
    result=run_matrix(blocks=blocks,read_role=read,read_truth=truth,build_e0=scoped_e0,
        runtime_factory=factory,output_root=root,reuse=reuse,initial_reuse=initial_reuse,
        registration={'algorithm':runner.registered_algorithm(
            plan_contract, require_site_expression=require_site_expression,
            engine_comparison=engine_comparison),'blocks':blocks})
    return result,providers,opened


def test_complete_matrix_fit_only_and_global_barrier(tmp_path):
    result,providers,opened=execute(tmp_path/'one')
    assert result['protocol_complete'] and result['blocks']==2
    assert len(result['formula_rows'])==4 and result['primary']['task_mean_contrast']==0
    assert len(providers)==6 and sum(len(p.calls) for p in providers)==10
    assert len([v for v in opened if v[1]=='reporting'])==2
    assert (tmp_path/'one/block_00/required/ADMISSION_FROZEN.json').exists()


def test_engine_control_shares_starting_pool_and_reporting_barrier(tmp_path):
    result, providers, _ = execute(tmp_path/'compare', engine_comparison=True)
    assert len(result['formula_rows']) == 6
    assert len(result['bank_rows']) == 4
    assert sum(len(p.calls) for p in providers) == 10
    assert result['paired_top1']['advisory']['counts']['llm_only'] == 1
    assert result['paired_pool_oracle']['advisory']['counts']['llm_only'] >= 1
    assert result['pool_oracle_used_for_selection'] is False
    root = tmp_path/'compare'
    barrier = json.loads((root/'ALL_GENERATIONS_AND_TOP1_FROZEN.json').read_bytes())
    for index, coordinate in enumerate(barrier['coordinates']):
        assert set(coordinate['top1']) == {'engine_only','advisory','required'}
        folder = root/f'block_{index:02d}'
        control = json.loads((folder/'engine_only/TOP1_FROZEN.json').read_bytes())
        for arm in ('required','advisory'):
            llm = json.loads((folder/arm/'TOP1_FROZEN.json').read_bytes())
            assert control['pool_identities'].items() <= llm['pool_identities'].items()
            assert control['selection_data_identity'] == llm['selection_data_identity']


def test_paired_outcomes_keep_unresolved_and_reverse_wins():
    from scripts.s2_material_matrix import paired_discovery

    rows = [{'task':'t', 'seed':i, 'arm':arm, 'pass':value}
            for i, values in enumerate([(None, True), (True, False), (False, True)])
            for arm, value in zip(('engine_only','required','advisory'), (values[0], values[1], values[1]))]
    counts = paired_discovery(rows, endpoint='pass')['advisory']['counts']
    assert counts == {'llm_only':1,'engine_only':1,'both_pass':0,'both_fail':0,'unresolved':1}


def test_completed_pair_resume_and_bank_domain_failure(tmp_path, monkeypatch):
    from scripts.s2_frozen_recovery import make_reuse_plan
    from scripts.structured_feedback_loop import Law

    source = tmp_path/'interrupted'
    with pytest.raises(RuntimeError, match='after completed pair'):
        execute(source, engine_comparison=True, fail_calibration_at=1)
    assert not (source/'ALL_GENERATIONS_AND_TOP1_FROZEN.json').exists()
    freeze = json.loads((source/'FREEZE.json').read_bytes())
    plan = make_reuse_plan(source, freeze['blocks'], freeze['algorithm'])
    checkpoint = plan['reused_initial']['1']
    assert checkpoint['completed_pair'] and plan['new_logical_call_ceiling'] == 0

    original = Law.logpdf

    def fail_at_admission(law, data):
        if np.isclose(data.X[0,0], .2151):
            try:
                raise FloatingPointError('divide by zero encountered in divide')
            except FloatingPointError as error:
                raise ValueError('fixed formula undefined on registered domain') from error
        return original(law, data)

    monkeypatch.setattr(Law, 'logpdf', fail_at_admission)
    resumed = tmp_path/'resumed'
    result, providers, _ = execute(resumed, engine_comparison=True,
                                  reuse={0:plan['reused']['0']}, initial_reuse={1:checkpoint})
    assert not providers and result['new_logical_calls'] == 0
    assert len(result['formula_rows']) == 6
    affected = [r for r in result['bank_rows'] if r['seed'] == 1]
    assert all(r['gain'] is None and r['unavailable']['stage'] == 'admission' for r in affected)
    assert not (resumed/'block_01/advisory/ADMISSION_FROZEN.json').exists()


def test_contract_failure_keeps_draw_and_skips_both_arms(tmp_path):
    class Mixed(ContractProvider):
        invalid_operations = ('replace', 'add')

    root = tmp_path/'contract'
    result, providers, _ = execute(root, plan_contract=runner.PLAN_CONTRACT_V1, provider_type=Mixed)
    assert result['plan_contract'] == runner.PLAN_CONTRACT_V1
    # Fixed draws on the four unchanged plan positions: seed 0 selects add/replace,
    # seed 1 selects replace/new_skeleton. Both arms decline every invalid draw.
    assert result['material_contract_rejected_execution_slots'] == 6
    assert sum(len(p.calls) for p in providers) == 4  # two proposals + one execution per arm
    for index in (0, 1):
        folder = root/f'block_{index:02d}'
        paired = json.loads((folder/'pair/PAIR_EXECUTION_FROZEN.json').read_bytes())
        assert len(paired['material_contracts']) == 4 and len(paired['selected_plan_ids']) == 2
        for arm in ('required','advisory'):
            events = json.loads((folder/arm/'GENERATION_FROZEN.json').read_bytes())['events']
            assert [e['plan_id'] for e in events] == paired['selected_plan_ids']
            assert sum(e['status'] == 'material_contract_rejected' for e in events) == 2-index
            for event in events:
                if event['status'] == 'material_contract_rejected':
                    assert event['audit']['provider_attempts'] == event['audit']['logical_calls'] == 0


def test_matrix_site_expression_gate(tmp_path):
    class SiteProvider(ContractProvider):
        def complete_json(self, **kwargs):
            result, cost = super().complete_json(**kwargs)
            if 'plans' in result:
                assert kwargs['payload']['require_site_expression'] is True
                result['plans'][0]['site_expression'] = 'x0**2'
                for row in result['plans'][1:]:
                    row['site_expression'] = 'x0'
            return result, cost

    root = tmp_path / 'destination'
    result, providers, _ = execute(root, plan_contract=runner.PLAN_CONTRACT_V1,
                                   require_site_expression=True, provider_type=SiteProvider)
    assert result['require_site_expression'] is True and result['protocol_complete']
    assert sum(len(provider.calls) for provider in providers) == 10
    for index in range(2):
        record = json.loads((root/f'block_{index:02d}/propose/PLANS_FROZEN.json').read_bytes())
        assert record['audit']['require_site_expression'] is True
        assert len(record['plans']) == 3
        assert record['audit']['rejections'][0]['reason'] == 'echoed site expression disagrees with frozen catalog'


def test_reporting_cannot_change_generation_or_top1(tmp_path):
    execute(tmp_path/'a');execute(tmp_path/'b',shift=1000)
    for block in range(2):
        for arm in ('required','advisory'):
            path=f'block_{block:02d}/{arm}/TOP1_FROZEN.json'
            assert (tmp_path/'a'/path).read_bytes()==(tmp_path/'b'/path).read_bytes()


def test_failure_preserved_and_no_partial_primary(tmp_path):
    with pytest.raises(RuntimeError):execute(tmp_path/'failure',broken=True)
    failure=json.loads((tmp_path/'failure/MATRIX_FAILURE.json').read_bytes())
    assert failure['partial_primary_authorized'] is False
    assert not (tmp_path/'failure/RESULT.json').exists()


def test_no_format_repair_does_not_add_requests(monkeypatch):
    runtime=NoFormatRepairRuntime(EquationRuntime(1),1,ProviderSettings(),4)
    calls=[]
    monkeypatch.setattr(runtime,'_messages',lambda payload,system: ([], 'fixture'))
    def bad(messages,prompt_hash):calls.append(1);return 'not JSON',{}
    monkeypatch.setattr(runtime,'_request',bad)
    with pytest.raises(ProtocolError):runtime.complete_json(system_message='fixture',payload={})
    assert len(calls)==1 and runtime.call_count==1
    runtime.record_invalid_output = True
    raw, telemetry = runtime.complete_json(system_message='fixture',payload={})
    assert raw is None and telemetry['invalid_output']['reason'] == 'invalid_model_json'
    assert len(calls)==2 and runtime.call_count==2


def test_prepare_binds_config_and_allocations_without_reading_arrays(tmp_path,monkeypatch):
    from scripts.run_regional_structural_matrix import hash_file
    data=tmp_path/'fixture.hdf5';data.write_bytes(b'hash-only fixture, not scientific data')
    env=tmp_path/'provider.env';env.write_text('fixture only')
    gate=tmp_path/'gate.json'
    gate.write_text(json.dumps({'provider_env_path':str(env),'base_url':'https://example.invalid',
                               'model':'fixture','reasoning_effort':'low','provider_env_sha256':hash_file(env)}))
    monkeypatch.setattr(runner.io,'_provider',lambda p:{**p,'provider_env_sha256':hash_file(env),
        'provider_gate_sha256':hash_file(gate)})
    monkeypatch.setattr(runner,'bind_truth',lambda value:{**value,'sha256':'not opened'})
    def no_arrays(*args,**kwargs):raise AssertionError('response reader called during preparation')
    monkeypatch.setattr(runner.io,'_load_role',no_arrays)
    blocks=[]
    for i in range(8):
        task=('chem_react','phys_osc','lsr_transform','bio_pop_growth')[i%4]+'/fixture'+str(i)
        for seed in (4401,4402):
            entries={r:{'path':str(data),'dataset':task+'/train','indices':[j],
                'row_ids':[task+'/train:'+str(j)]} for j,r in enumerate(ROLES)}
            b={'task':task,'seed':seed,'hdf5_sha256':hash_file(data),'input_symbols':['x0'],'data':entries}
            p=tmp_path/f'b{len(blocks)}.json';p.write_text(json.dumps(b))
            blocks.append({'task':task,'seed':seed,'path':str(p),'sha256':hash_file(p)})
    allocation=tmp_path/'allocation.json'
    allocation.write_text(json.dumps({'schema':'s2-historical-name-shape-allocation-v1','task_count':8,
        'block_count':16,'seeds':[4401,4402],'fresh_confirmation_authorized':False,'blocks':blocks}))
    f=runner.prepare(allocation,gate,tmp_path/'freeze.json')
    assert f['algorithm']==runner.ALGORITHM and f['maximum_logical_calls']==80
    runner.verify(f)
    strict = runner.prepare(allocation, gate, tmp_path/'contract.json', plan_contract=runner.PLAN_CONTRACT_V1)
    assert strict['identity'] != f['identity']
    assert strict['algorithm']['input_byte_limits'] == {'propose':49152, 'execute':16384}
    assert f['provider'] == strict['provider'] and f['blocks'] == strict['blocks']
    runner.verify(strict)
    site = runner.prepare(allocation, gate, tmp_path/'site.json', plan_contract=runner.PLAN_CONTRACT_V1,
                          require_site_expression=True)
    assert site['identity'] != strict['identity']
    assert site['algorithm'] == {**strict['algorithm'], 'require_site_expression': True}
    runner.verify(site)
    strict['algorithm']['plan_contract'] = 'unregistered'
    strict['identity'] = runner.digest({k:v for k,v in strict.items() if k != 'identity'})
    with pytest.raises(ValueError, match='unknown S2 plan contract'):
        runner.verify(strict)
    f['algorithm']={**f['algorithm'],'feedback':True}
    f['identity']=runner.digest({k:v for k,v in f.items() if k!='identity'})
    with pytest.raises(ValueError):runner.verify(f)


def test_initial_engine_boundary_uses_fit_only_and_external_workspace(tmp_path,monkeypatch):
    from hypothesis_mvp.symbolic.scheduler import MultiEngineResult,EngineResult
    from scripts.run_s2_material_matrix import build_initial_bank
    cwd=Path.cwd();x=np.linspace(.2,2,40)[:,None]
    fit=RoleDataset(DataRole.DEVELOPMENT,x,3*x[:,0]**2+.03*np.sin(17*x[:,0]))
    class Scheduler:
        def run(self,*,engines,config,X_train,y_train,X_val,y_val,repeats,base_seed,max_retries,
                evaluation_budget,parallel,max_workers,timeout_s):
            assert X_train is X_val is fit.X and y_train is y_val is fit.y
            assert Path.cwd()==tmp_path/'engine_workspace'
            assert engines==['pysr','polynomial_lasso'] and max_retries==0
            a=EngineResult('pysr','x0',0.,1.,0.,{});b=EngineResult('polynomial_lasso','x0**2',0.,2.,0.,{})
            return MultiEngineResult(a,(a,b))
    monkeypatch.setattr(runner,'EngineScheduler',Scheduler)
    rows,audit=build_initial_bank(fit,tuple('f'+str(i) for i in range(40)),tmp_path,4401)
    assert len(rows)==3 and audit['fit_only'] and Path.cwd()==cwd


def test_engine_failure_detail_is_saved_before_terminal_error(tmp_path,monkeypatch):
    from hypothesis_mvp.symbolic.scheduler import EngineExecutionError,EngineRunRecord
    x=np.linspace(.2,2,32)[:,None]
    fit=RoleDataset(DataRole.DEVELOPMENT,x,np.sin(x[:,0]))
    cwd=Path.cwd()
    record=EngineRunRecord('polynomial_lasso',0,0,123,'failed',.1,'fixture',
                          error_type='ValueError',error_message='synthetic detail retained')
    class Failed:
        def run(self,**kwargs):raise EngineExecutionError('fixture failure',[record])
    monkeypatch.setattr(runner,'EngineScheduler',Failed)
    with pytest.raises(EngineExecutionError):
        runner.build_initial_bank(fit,tuple('f'+str(i) for i in range(len(x))),tmp_path,123)
    error=json.loads((tmp_path/'ENGINE_FAILURE.json').read_bytes())
    assert error['run_records'][0]['error_message']=='synthetic detail retained'
    assert error['retry_authorized'] is False and not error['silent_degradation']
    assert Path.cwd()==cwd


@pytest.mark.parametrize('mode',[None,runner.PLAN_CONTRACT_V1])
def test_partial_run_recovers_without_repeated_api_or_fitting(tmp_path,mode):
    from scripts.s2_frozen_recovery import make_reuse_plan
    old=tmp_path/'old'
    with pytest.raises(RuntimeError):execute(old,fail_block=1,plan_contract=mode)
    f=json.loads((old/'FREEZE.json').read_bytes())
    other_mode = runner.PLAN_CONTRACT_V1 if mode is None else None
    with pytest.raises(ValueError, match='method/budget changed'):
        make_reuse_plan(old,f['blocks'],runner.registered_algorithm(other_mode))
    plan=make_reuse_plan(old,f['blocks'],runner.registered_algorithm(mode))
    assert list(plan['reused'])==['0'] and len(plan['regenerate'])==1
    result,providers,_=execute(tmp_path/'continuation',reuse={int(k):v for k,v in plan['reused'].items()},plan_contract=mode)
    assert result['protocol_complete'] and result['mixed_source_development']
    assert not result['original_preregistered_pass_authorized']
    assert result['new_logical_calls']==5 and len(providers)==3
    assert len(result['formula_rows'])==4 and len(result['source_strata'])==2
    for arm in ('required','advisory'):
        for name in ('GENERATION_FROZEN.json','TOP1_FROZEN.json','FINAL_BANK_FROZEN.json'):
            assert (old/'block_00'/arm/name).read_bytes()==(tmp_path/'continuation/block_00'/arm/name).read_bytes()


def test_recovery_rejects_corrupt_predictor_and_crossed_roles(tmp_path):
    from scripts.s2_frozen_recovery import restore_law,make_reuse_plan
    old=tmp_path/'old'
    with pytest.raises(RuntimeError):execute(old,fail_block=1)
    f=json.loads((old/'FREEZE.json').read_bytes())
    state=json.loads((old/'block_00/E0_FROZEN.json').read_bytes())['law']
    state['components'][0]['predictor']['residual_sigma']*=2
    with pytest.raises(ValueError):restore_law(state)
    f['blocks'][0]['data']['reporting']['row_ids'][0]='crossed-row'
    with pytest.raises(ValueError):make_reuse_plan(old,f['blocks'],runner.ALGORITHM)


def test_restore_predictive_density_exactly_without_refitting(monkeypatch):
    from scripts.s2_frozen_recovery import restore_law
    from scripts import structured_feedback_loop as loop
    x=np.linspace(.2,2,36)[:,None]
    fit=RoleDataset(DataRole.DEVELOPMENT,x,3*x[:,0]**2+.01*np.sin(17*x[:,0]))
    ids=tuple('f'+str(i) for i in range(len(x)))
    a=loop.Law([{'expression':'x0'}],fit,ids,backend=loop.REFERENCE_BACKEND)
    b=loop.Law([{'expression':'x0**2'}],fit,ids,backend=loop.REFERENCE_BACKEND)
    mixture=loop.Law(children=[a,b],weights=[.3,.7])
    snapshot=json.loads(json.dumps(mixture.snapshot()))
    def no_fit(*args,**kwargs):raise AssertionError('unexpected refit during restore')
    monkeypatch.setattr(loop,'fit_reference_regression',no_fit)
    restored=restore_law(snapshot)
    np.testing.assert_array_equal(restored.logpdf(fit),mixture.logpdf(fit))


@pytest.mark.parametrize('mode',[None,runner.PLAN_CONTRACT_V1])
def test_input_budget_failure_recovers_e0_and_successful_shared_plan(tmp_path,monkeypatch,mode):
    from scripts import structured_prompt_codec as codec
    from scripts.s2_frozen_recovery import make_reuse_plan
    old=tmp_path/'old'
    with monkeypatch.context() as patch:
        original_budget=codec.budget
        def failed_preflight(system, payload):
            actual=original_budget(system, payload)
            return {**actual,'within_limit':False} if payload['stage']=='execute' else actual
        patch.setattr(codec,'budget',failed_preflight)
        with pytest.raises(ValueError,match='input byte budget'):execute(old,plan_contract=mode)
    f=json.loads((old/'FREEZE.json').read_bytes())
    plan=make_reuse_plan(old,f['blocks'],runner.registered_algorithm(mode))
    assert not plan['reused'] and list(plan['reused_initial'])==['0']
    result,providers,_=execute(tmp_path/'restored',reuse={},
        initial_reuse={int(k):v for k,v in plan['reused_initial'].items()},plan_contract=mode)
    assert result['protocol_complete'] and result['new_logical_calls']==9
    assert sum(len(p.calls) for p in providers)==9
    assert (old/'block_00/E0_FROZEN.json').read_bytes()==(tmp_path/'restored/block_00/E0_FROZEN.json').read_bytes()
