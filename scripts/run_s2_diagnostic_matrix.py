"""Prepare and execute the fixed-parent Local versus Bank development comparison."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.discovery.proposal_runtime import ProviderRoute, ProviderSettings
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import run_deficit_structural_repair as io
from scripts.formula_discovery_evaluator import EvaluationPolicy
from scripts.predictive_deficit_diagnostics import DeficitConfig
from scripts.provider_transport_preflight import _key
from scripts.run_bank_calibration_factorial import runtime_identity, source_identity
from scripts.run_formula_discovery_evaluation_matrix import read_truth
from scripts.run_regional_structural_matrix import hash_file, write
from scripts.run_s2_material_matrix import MAIN, ROOT
from scripts.s2_diagnostic_matrix import (
    ARMS, BOOTSTRAP, EXECUTION_SLOTS, INTERFACE_ARMS, MULTIVIEW_ARMS, R2_ARMS, FACTORIAL_ARMS, PLAN_COUNT, PLAN_OPTIONS, ROLES,
    check_execute_envelopes, interface_preflight, prepare_pair, prepare_r2_requests, prepare_factorial_requests, run_matrix,
)
from scripts.s2_diagnostic_recovery import DiagnosticRuntime, POLICY, load_replay, make_replay
from scripts.s2_frozen_recovery import restore_law
from scripts.s2_material_matrix import components
from scripts.structured_feedback_loop import REFERENCE_BACKEND
from scripts.structured_prompt_codec import INPUT_BYTE_LIMITS, RunInputBudget


SCHEMA = 's2-fixed-parent-diagnostic-matrix-freeze-v1'
INTERFACE_SCHEMA = 's2-fixed-parent-generation-interface-freeze-v1'
MULTIVIEW_SCHEMA = 's2-fixed-parent-bank-r1-multiview-freeze-v1'
R2_SCHEMA = 's2-fixed-parent-local-r2-proposal-freeze-v1'
FACTORIAL_SCHEMA = 's2-local-r1-r2-factorial-development-v1'
TASKS = {'bio_pop_growth/BPG10', 'bio_pop_growth/BPG18',
         'lsr_transform/III.17.37_1_0', 'lsr_transform/II.36.38_4_0'}
SEEDS = (4401, 4402)
ALGORITHM = {
    'arms':list(ARMS), 'predictor':REFERENCE_BACKEND, 'fit':'fixed-inner/refitted-outer',
    'parent_rule':'first non-anchor engine row in the inherited frozen E0',
    'plan_slots':PLAN_COUNT, 'execution_slots':EXECUTION_SLOTS, 'plan_options':PLAN_OPTIONS,
    'plan_selection':'seeded permutation of parsed plans; no refill', 'material_policy':'advisory',
    'arm_order':'odd seed Local first, even seed Bank first',
    'primary':'bank_minus_local_new_joint_coverage_with_no_E0_joint_hit',
    'secondary':['new_topology_only_coverage','frozen_selection_Top1_joint_outcomes'],
    'statistics':BOOTSTRAP,
    'analysis_population':'fixed historical development tasks; known reference mappings; no efficacy-based filtering',
    'diagnostic_exposure':'same matched diagnosis-only intervention in plan and execution requests',
    'policy':asdict(EvaluationPolicy()), 'bank_diagnostic':asdict(DeficitConfig()),
    'input_byte_limits':INPUT_BYTE_LIMITS, 'calibration_and_admission':False,'feedback':False,
    'provider_attempts':3,'max_tokens':2048,'max_total_input_bytes':8*1024*1024,
}
INTERFACE_ALGORITHM = {**ALGORITHM,
    'arms':list(INTERFACE_ARMS), 'diagnostic_exposure':'frozen historical Local summary in both arms',
    'primary':'direct_minus_edit_new_joint_coverage_with_no_E0_joint_hit',
    'arm_order':'odd seed edit first, even seed direct first',
    'call_slots_per_arm':{'edit':1+EXECUTION_SLOTS, 'direct':EXECUTION_SLOTS},
    'completion_ceiling_per_arm':(1+EXECUTION_SLOTS)*ALGORITHM['max_tokens'],
    'completion_per_call':{'edit':ALGORITHM['max_tokens'],
        'direct':(1+EXECUTION_SLOTS)*ALGORITHM['max_tokens']//EXECUTION_SLOTS},
    'direct_formula_input_byte_limit':INPUT_BYTE_LIMITS['execute'],
    'direct_budget_policy':'one independent formula per slot; no refill or unused planning call',
    'comparison_scope':'equal candidate slots and total completion ceiling; token allocation, input and actual calls may differ',
}
MULTIVIEW_ALGORITHM = {**ALGORITHM,
    'arms':list(MULTIVIEW_ARMS), 'arm_order':'odd seed Bank first, even seed R1 first',
    'primary':'r1_minus_bank_new_joint_coverage_with_no_E0_joint_hit',
    'secondary':[*ALGORITHM['secondary'], 'new_prefit_topology_coverage_beyond_raw_E0'],
    'diagnostic_exposure':'identical Bank context with r1_multiview added only in R1, in proposal and execution',
    'r1_data_roles':['fit','diagnosis'], 'evidence_release':'bind full report identity before generation',
    'call_slots_per_arm':{arm:1+EXECUTION_SLOTS for arm in MULTIVIEW_ARMS},
}


R2_ALGORITHM = {**ALGORITHM,
    'arms':list(R2_ARMS), 'arm_order':'odd seed Local first, even seed Local+R2 first',
    'primary':'local_r2_minus_local_new_joint_coverage_with_no_E0_joint_hit',
    'secondary':[*ALGORITHM['secondary'], 'new_prefit_topology_coverage_beyond_raw_E0'],
    'diagnostic_exposure':'same Local context; complete frozen R2 preview evidence in treatment proposal only',
    'call_slots_per_arm':{arm:1+EXECUTION_SLOTS for arm in R2_ARMS},
}


FACTORIAL_ALGORITHM = {**ALGORITHM,
    'arms':list(FACTORIAL_ARMS), 'primary':'new fitted topology coverage beyond E0; paired R2 effects at both R1 levels',
    'secondary':['R1 simple effects', 'prefit topology', 'joint recovery', 'Top1 numeric fidelity', 'Bank conditional log-score'],
    'arm_order':'seed-reversed rotating arm order',
    'plan_options':{**PLAN_OPTIONS, 'require_target_subtree':True},
    'plan_selection':'same execution byte eligibility, then seeded permutation of parsed plans; no refill',
    'diagnostic_exposure':'Local in all calls; R1 compact contrast brief and frozen R2 preview only in assigned proposals',
    'call_slots_per_arm':{arm:1+EXECUTION_SLOTS for arm in FACTORIAL_ARMS},
    'bank_scoring':'Top1 if novel; calibrate alpha in [0,0.5] on left; no deployment or admission; read reporting after freeze',
}


def prepare(source, provider_gate, baseline_path, destination):
    source = io._absolute(source)
    gate_path = io._absolute(provider_gate)
    freeze_path = source/'FREEZE.json'
    prior = io._read_json(freeze_path)
    evidence = io._read_json(source/'RESULT.json')
    baseline_path = io._absolute(baseline_path)
    baseline = io._read_json(baseline_path)
    if (baseline.get('schema') != 's0-s1-development-baseline-contract-v1'
            or baseline.get('status') != 'accepted_for_development'
            or hash_file(freeze_path) not in baseline['evidence_sha256'].values()
            or baseline['s0']['engine_schedule'] != prior['engine']
            or baseline['s1']['predictor'] != ALGORITHM['predictor']
            or baseline['s1']['fit'] != ALGORITHM['fit']
            or baseline['s1']['diagnostics'] != ALGORITHM['bank_diagnostic']):
        raise ValueError('accepted S0/S1 baseline identity mismatch')
    if (not evidence.get('protocol_complete') or prior.get('retrospective_development') is not True
            or prior.get('confirmation_access_authorized') is not False
            or prior.get('test_ood_access_authorized') is not False
            or prior['algorithm']['predictor'] != REFERENCE_BACKEND):
        raise ValueError('completed historical reference Bank source required')
    gate = io._read_json(gate_path)
    if gate.get('provider_env_sha256') != hash_file(gate['provider_env_path']):
        raise ValueError('transport preflight must bind the credential file')
    provider = io._provider({'provider_env':gate['provider_env_path'],'provider_url':gate['base_url'],
        'provider_model':gate['model'],'reasoning_effort':gate.get('reasoning_effort',''),
        'thinking_type':gate.get('thinking_type',''),'max_tokens':ALGORITHM['max_tokens'],
        'max_total_input_bytes':ALGORITHM['max_total_input_bytes'],'provider_gate':str(gate_path)})
    provider.update(attempts_per_request=ALGORITHM['provider_attempts'],retry_empty_content=False)
    historical = io._read_json(source/'ALL_GENERATIONS_AND_TOP1_FROZEN.json')['coordinates']
    engine_commitments = {(r['task'],r['seed']):r['top1']['engine_only'] for r in historical}
    blocks = []
    for index, old in enumerate(prior['blocks']):
        if old['task'] not in TASKS or old['seed'] not in SEEDS:
            continue
        folder = source/f'block_{index:02d}'
        bank_path = folder/'E0_FROZEN.json'
        bank = restore_law(io._read_json(bank_path)['law'])
        top1_path = folder/'engine_only/TOP1_FROZEN.json'
        top1 = io._read_json(top1_path)
        top1_hash = hash_file(top1_path)
        if (engine_commitments[old['task'],old['seed']] != top1_hash
                or top1['pool_identities'] != {k:digest(v) for k,v in components(bank).items()}):
            raise ValueError('historical Engine-only pool commitment mismatch')
        parent = next((row for row in bank.rows if row['source'].startswith('engine:')), None)
        if parent is None:
            raise ValueError('registered coordinate has no engine parent')
        roles = {r:old['data'][r] for r in ROLES}
        if any(not entry['dataset'].endswith('/train') for entry in roles.values()):
            raise ValueError('only historical training datasets are eligible')
        block = {'task':old['task'],'seed':old['seed'],'input_symbols':old['input_symbols'],
            'parent':parent,'bank_path':str(bank_path),'bank_sha256':hash_file(bank_path),
            'historical_engine_top1_sha256':top1_hash,'data':roles,'truth':old['truth']}
        _, fit = io._load_role(roles['fit'], DataRole.DEVELOPMENT)
        _, diagnosis = io._load_role(roles['diagnosis'], DataRole.VALIDATION)
        catalog, contexts, _, block['prompt_preflight'] = prepare_pair(block, bank, fit, diagnosis)
        block['all_material_execute_preview_bytes'] = check_execute_envelopes(catalog, contexts)
        blocks.append(block)
    expected = {(task,seed) for task in TASKS for seed in SEEDS}
    if len(blocks) != len(expected) or {(b['task'],b['seed']) for b in blocks} != expected:
        raise ValueError('all registered eligible coordinates required')
    logical = len(blocks)*len(ARMS)*(1+EXECUTION_SLOTS)
    freeze = {'schema':SCHEMA,'retrospective_development':True,
              'confirmation_access_authorized':False,'test_ood_access_authorized':False,
              'source_freeze':str(freeze_path),'source_freeze_sha256':hash_file(freeze_path),
              'baseline_path':str(baseline_path),'baseline_sha256':hash_file(baseline_path),
              'empty_completion_policy':POLICY,
              'algorithm':ALGORITHM,'blocks':blocks,'provider':provider,
              'maximum_logical_calls':logical,'provider_attempts_max':logical*ALGORITHM['provider_attempts'],
              'mainline':source_identity(MAIN),'benchmark':source_identity(ROOT),'runtime':runtime_identity()}
    freeze['identity'] = digest(freeze)
    write(io._absolute(destination), freeze)
    return freeze


def verify(freeze):
    schema = freeze.get('schema')
    expected = {SCHEMA:ALGORITHM, INTERFACE_SCHEMA:INTERFACE_ALGORITHM,
                MULTIVIEW_SCHEMA:MULTIVIEW_ALGORITHM, R2_SCHEMA:R2_ALGORITHM, FACTORIAL_SCHEMA:FACTORIAL_ALGORITHM}.get(schema)
    if (expected is None or freeze['algorithm'] != expected
            or freeze['identity'] != digest({k:v for k,v in freeze.items() if k != 'identity'})
            or freeze['mainline'] != source_identity(MAIN)
            or freeze['benchmark'] != source_identity(ROOT) or freeze['runtime'] != runtime_identity()):
        raise ValueError('source, runtime or algorithm changed')
    if freeze['confirmation_access_authorized'] is not False or freeze['test_ood_access_authorized'] is not False:
        raise ValueError('sealed access forbidden')
    provider = freeze['provider']
    if (hash_file(freeze['source_freeze']) != freeze['source_freeze_sha256']
            or hash_file(freeze['baseline_path']) != freeze['baseline_sha256']
            or hash_file(provider['provider_env']) != provider['provider_env_sha256']
            or hash_file(provider['provider_gate']) != provider['provider_gate_sha256']):
        raise ValueError('source or provider input changed')
    for block in freeze['blocks']:
        if hash_file(block['bank_path']) != block['bank_sha256']:
            raise ValueError('shared frozen E0 changed')
    if freeze.get('empty_completion_policy') != POLICY:
        raise ValueError('unknown completion policy')
    if schema in (R2_SCHEMA, FACTORIAL_SCHEMA):
        for block in freeze['blocks']:
            if hash_file(block['r2_selection_path']) != block['r2_selection_sha256']:
                raise ValueError('R2 selection commitment changed')
            if _r2_evidence(block, block['r2_selection_path'], block['prompt_preflight']['bank_identity']) != block['r2_evidence']:
                raise ValueError('R2 evidence differs from the frozen selection')
    if schema in (INTERFACE_SCHEMA, MULTIVIEW_SCHEMA, R2_SCHEMA, FACTORIAL_SCHEMA):
        kind = {INTERFACE_SCHEMA:'interface', MULTIVIEW_SCHEMA:'multiview', R2_SCHEMA:'r2', FACTORIAL_SCHEMA:'factorial'}[schema]
        original = Path(freeze[f'{kind}_source_freeze'])
        if (('continuation' in freeze and schema != FACTORIAL_SCHEMA) or hash_file(original) != freeze[f'{kind}_source_sha256']):
            raise ValueError(f'{kind} comparison source identity mismatch')
        calls = len(freeze['blocks'])*sum(expected['call_slots_per_arm'].values())
        if (freeze['maximum_logical_calls'] != calls
                or freeze['provider_attempts_max'] != calls*expected['provider_attempts']
                or provider['max_tokens'] != expected['max_tokens']
                or provider['attempts_per_request'] != expected['provider_attempts']):
            raise ValueError(f'{kind} comparison budget mismatch')


def prepare_continuation(original, source, destination):
    original, source = io._absolute(original), io._absolute(source)
    freeze = io._read_json(original)
    if freeze.get('continuation') or freeze['mainline'] != source_identity(MAIN):
        raise ValueError('requires the original freeze and unchanged mainline')
    freeze.update(continuation=make_replay(source, original), empty_completion_policy=POLICY,
                  benchmark=source_identity(ROOT))
    freeze['identity'] = digest({k:v for k,v in freeze.items() if k != 'identity'})
    verify(freeze)
    write(io._absolute(destination), freeze)
    return freeze


def _comparison_source(original, *, require_same_mainline=True):
    original = io._absolute(original)
    old = io._read_json(original)
    if (old.get('schema') != SCHEMA or 'continuation' in old
            or old['retrospective_development'] is not True
            or old['identity'] != digest({k:v for k,v in old.items() if k != 'identity'})
            or {(b['task'],b['seed']) for b in old['blocks']} != {(t,s) for t in TASKS for s in SEEDS}
            or len(old['blocks']) != len(TASKS)*len(SEEDS)
            or (require_same_mainline and old['mainline'] != source_identity(MAIN))):
        raise ValueError('requires original historical diagnostic registration and unchanged mainline')
    return original, old


def prepare_interface(original, destination):
    original, old = _comparison_source(original)
    freeze = {**old, 'schema':INTERFACE_SCHEMA, 'algorithm':INTERFACE_ALGORITHM,
              'empty_completion_policy':POLICY,
              'benchmark':source_identity(ROOT), 'interface_source_freeze':str(original),
              'interface_source_sha256':hash_file(original)}
    for block in freeze['blocks']:
        bank = restore_law(io._read_json(block['bank_path'])['law'])
        _, fit = io._load_role(block['data']['fit'], DataRole.DEVELOPMENT)
        _, diagnosis = io._load_role(block['data']['diagnosis'], DataRole.VALIDATION)
        catalog, contexts, requests, common = prepare_pair(block, bank, fit, diagnosis)
        if common != block['prompt_preflight']:
            raise ValueError('inherited preflight changed')
        block['interface_preflight'] = interface_preflight(catalog, contexts['local'], requests['local'])
    logical = len(freeze['blocks'])*sum(INTERFACE_ALGORITHM['call_slots_per_arm'].values())
    freeze.update(maximum_logical_calls=logical, provider_attempts_max=logical*freeze['provider']['attempts_per_request'])
    freeze['identity'] = digest({k:v for k,v in freeze.items() if k != 'identity'})
    verify(freeze)
    write(io._absolute(destination), freeze)
    return freeze


def prepare_multiview(original, destination):
    """Freeze the exact Bank control and train-side R1 evidence without provider calls."""
    original, old = _comparison_source(original)
    if (old['algorithm'] != ALGORITHM or old['confirmation_access_authorized'] is not False
            or old['test_ood_access_authorized'] is not False):
        raise ValueError('historical scoped Bank comparison required')
    freeze = {**old, 'schema':MULTIVIEW_SCHEMA, 'algorithm':MULTIVIEW_ALGORITHM,
              'empty_completion_policy':POLICY, 'benchmark':source_identity(ROOT),
              'multiview_source_freeze':str(original), 'multiview_source_sha256':hash_file(original)}
    for block in freeze['blocks']:
        if hash_file(block['bank_path']) != block['bank_sha256']:
            raise ValueError('historical Bank changed before R1 preflight')
        for role in ('fit','diagnosis'):
            if not block['data'][role]['dataset'].endswith('/train'):
                raise ValueError('only historical train roles are eligible for R1 preflight')
        bank = restore_law(io._read_json(block['bank_path'])['law'])
        fit_ids, fit = io._load_role(block['data']['fit'], DataRole.DEVELOPMENT)
        diag_ids, diagnosis = io._load_role(block['data']['diagnosis'], DataRole.VALIDATION)
        if any(tuple(ids) != tuple(block['data'][role]['row_ids'])
               for ids,role in ((fit_ids,'fit'),(diag_ids,'diagnosis'))):
            raise ValueError('registered R1 fitting or diagnostic rows changed')
        catalog, contexts, _, commitment = prepare_pair(block, bank, fit, diagnosis, multiview=True)
        original_pair = block['prompt_preflight']
        if commitment['request_identities']['bank'] != original_pair['request_identities']['bank']:
            raise ValueError('Bank control request differs from historical preflight')
        block['prompt_preflight'] = commitment
        block['all_material_execute_preview_bytes'] = check_execute_envelopes(catalog, contexts, multiview=True)
    freeze['identity'] = digest({k:v for k,v in freeze.items() if k != 'identity'})
    verify(freeze)
    write(io._absolute(destination), freeze)
    return freeze


def _r2_evidence(block, path, bank_identity):
    from scripts.run_r2_historical import s2_preview
    from hypothesis_mvp.discovery.r2_structural_analysis import validate_freeze

    frozen = io._read_json(path)
    validate_freeze(frozen)
    if frozen['bank_id'] != bank_identity or frozen['config']['seed'] != block['seed']:
        raise ValueError('R2 evidence coordinate mismatch')
    for role, source_role in (('fit','fit'), ('calibration','left'), ('selection','right')):
        if list(frozen['fit_role_ids'][role]) != list(block['data'][source_role]['row_ids']):
            raise ValueError(f'R2 evidence uses different {role} rows')
    preview = s2_preview(frozen, block['parent']['expression'])
    return json.loads(preview['messages'][1]['content'])['context']['r2_evidence']


def prepare_r2(original, r2_output, destination):
    original, old = _comparison_source(original, require_same_mainline=False)
    r2_output = io._absolute(r2_output)
    freeze = {**old, 'schema':R2_SCHEMA, 'algorithm':R2_ALGORITHM,
              'empty_completion_policy':POLICY, 'benchmark':source_identity(ROOT), 'mainline':source_identity(MAIN),
              'runtime':runtime_identity(), 'r2_source_freeze':str(original), 'r2_source_sha256':hash_file(original)}
    for i, block in enumerate(freeze['blocks']):
        if any(not block['data'][role]['dataset'].endswith('/train') for role in ROLES):
            raise ValueError('R2 comparison requires historical train roles only')
        bank = restore_law(io._read_json(block['bank_path'])['law'])
        _, fit = io._load_role(block['data']['fit'], DataRole.DEVELOPMENT)
        _, diagnosis = io._load_role(block['data']['diagnosis'], DataRole.VALIDATION)
        catalog, contexts, _, common = prepare_pair(block, bank, fit, diagnosis)
        if common != block['prompt_preflight']:
            raise ValueError('Historical Local preflight changed')
        path = r2_output/f'coordinate_{i:04d}'/'SELECTIONS_FROZEN.json'
        evidence = _r2_evidence(block, path, bank.identity)
        _, _, preflight = prepare_r2_requests(catalog, contexts['local'], evidence)
        block.update(r2_selection_path=str(path), r2_selection_sha256=hash_file(path),
                     r2_evidence=evidence, r2_preflight=preflight)
    freeze['identity'] = digest({k:v for k,v in freeze.items() if k != 'identity'})
    verify(freeze)
    write(io._absolute(destination), freeze)
    return freeze


def prepare_factorial(source, destination):
    source = io._absolute(source)
    old = io._read_json(source)
    if (old['schema'] != R2_SCHEMA or not old['retrospective_development']
            or old['identity'] != digest({k:v for k,v in old.items() if k != 'identity'})):
        raise ValueError('Original Local plus R2 development registration required')
    freeze = {**old, 'schema':FACTORIAL_SCHEMA, 'algorithm':FACTORIAL_ALGORITHM,
              'benchmark':source_identity(ROOT), 'mainline':source_identity(MAIN),
              'runtime':runtime_identity(), 'factorial_source_freeze':str(source),
              'factorial_source_sha256':hash_file(source)}
    calls = len(freeze['blocks'])*sum(FACTORIAL_ALGORITHM['call_slots_per_arm'].values())
    freeze.update(maximum_logical_calls=calls, provider_attempts_max=calls*freeze['provider']['attempts_per_request'])
    for block in freeze['blocks']:
        for role in ROLES:
            if not block['data'][role]['dataset'].endswith('/train'):
                raise ValueError('Only historical train roles are permitted')
        bank = restore_law(io._read_json(block['bank_path'])['law'])
        _, fit = io._load_role(block['data']['fit'], DataRole.DEVELOPMENT)
        _, diagnosis = io._load_role(block['data']['diagnosis'], DataRole.VALIDATION)
        catalog, contexts, _, original = prepare_pair(block, bank, fit, diagnosis)
        if original != block['prompt_preflight']:
            raise ValueError('Historical baseline requests changed')
        _, _, commitment, _ = prepare_factorial_requests(
            block, bank, fit, diagnosis, catalog, contexts['local'])
        block['factorial_preflight'] = commitment
    freeze['identity'] = digest({k:v for k,v in freeze.items() if k != 'identity'})
    verify(freeze)
    write(io._absolute(destination), freeze)
    return freeze


def execute(freeze_path, output_root):
    freeze = io._read_json(io._absolute(freeze_path))
    verify(freeze)
    root = io._absolute(output_root)
    continuation = freeze.get('continuation')
    compare_interfaces = freeze['schema'] == INTERFACE_SCHEMA
    replay = load_replay(continuation) if continuation else None
    provider = freeze['provider']
    settings = ProviderSettings(routes=(ProviderRoute(base_url=provider['provider_url'],
        model=provider['provider_model'],api_key=_key(Path(provider['provider_env']))),),
        attempts=provider['attempts_per_request'],retry_empty_content=False,max_tokens=provider['max_tokens'],
        thinking_type=provider['thinking_type'],reasoning_effort=provider['reasoning_effort'])
    blocks = freeze['blocks']
    budget = None

    def factory(index, arm):
        nonlocal budget
        if budget is None:
            budget = RunInputBudget(provider['max_total_input_bytes'],root/'INPUT_BUDGET_LEDGER')
            if continuation:
                budget.reserved = continuation['inherited_input_reserved_bytes']
        width = len(blocks[index]['input_symbols'])
        arm_settings = replace(settings,max_tokens=freeze['algorithm']['completion_per_call'][arm]) if compare_interfaces else settings
        runtime = DiagnosticRuntime(EquationRuntime(width,refit_policy='pcpi-expanded-fixed-inner-v1'),
                                        settings=arm_settings,n_features=width,candidates_per_island=PLAN_COUNT)
        runtime.replay = replay
        runtime.structured_input_budget = budget
        return runtime

    def reader(index, role):
        if role == 'reporting' and replay:
            raise ValueError('reporting requires complete replay of the frozen prefix')
        return io._load_role(blocks[index]['data'][role],
            DataRole.DEVELOPMENT if role=='fit' else DataRole.VALIDATION)

    return run_matrix(blocks=blocks, registration=freeze, output_root=root, runtime_factory=factory,
        load_bank=lambda i:restore_law(io._read_json(blocks[i]['bank_path'])['law']),
        read_truth=lambda i:read_truth(blocks[i]['truth']),
        read_role=reader, compare_interfaces=compare_interfaces, multiview=freeze['schema']==MULTIVIEW_SCHEMA,
        r2=freeze['schema']==R2_SCHEMA, factorial=freeze['schema']==FACTORIAL_SCHEMA)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare',type=Path)
    p.add_argument('--prepare-interface',type=Path)
    p.add_argument('--prepare-multiview',type=Path)
    p.add_argument('--prepare-r2',type=Path)
    p.add_argument('--prepare-factorial',type=Path)
    p.add_argument('--r2-output',type=Path)
    p.add_argument('--continue-from',type=Path)
    p.add_argument('--original-freeze',type=Path)
    p.add_argument('--provider-gate',type=Path)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--output-root',type=Path)
    a = p.parse_args()
    if bool(a.prepare_r2) != bool(a.r2_output):
        p.error('R2 preparation requires both --prepare-r2 and --r2-output')
    if a.prepare_factorial:
        if any((a.prepare_r2,a.prepare_multiview,a.prepare_interface,a.prepare,a.continue_from,
                a.original_freeze,a.provider_gate,a.baseline,a.output_root)):
            p.error('factorial preparation requires only the R2 registration and destination')
        print(prepare_factorial(a.prepare_factorial,a.freeze)['identity'])
    elif a.prepare_r2:
        if any((a.prepare_multiview,a.prepare_interface,a.prepare,a.continue_from,a.original_freeze,
                a.provider_gate,a.baseline,a.output_root)):
            p.error('R2 preparation requires only the Local freeze, R2 output and destination')
        print(prepare_r2(a.prepare_r2,a.r2_output,a.freeze)['identity'])
    elif a.prepare_multiview:
        if any((a.prepare_interface,a.prepare,a.continue_from,a.original_freeze,a.provider_gate,a.baseline,a.output_root)):
            p.error('multiview preparation requires only the historical diagnostic registration and destination freeze')
        print(prepare_multiview(a.prepare_multiview,a.freeze)['identity'])
    elif a.prepare_interface:
        if any((a.prepare,a.continue_from,a.original_freeze,a.provider_gate,a.baseline,a.output_root)):
            p.error('interface preparation requires only the source registration and destination freeze')
        print(prepare_interface(a.prepare_interface,a.freeze)['identity'])
    elif a.continue_from:
        if not a.original_freeze or a.prepare or a.provider_gate or a.baseline or a.output_root:
            p.error('continuation preparation requires the original freeze and interrupted output')
        print(prepare_continuation(a.original_freeze,a.continue_from,a.freeze)['identity'])
    elif a.prepare:
        if not a.provider_gate or not a.baseline or a.output_root:
            p.error('prepare requires provider gate, S0/S1 baseline and no output root')
        print(prepare(a.prepare,a.provider_gate,a.baseline,a.freeze)['identity'])
    else:
        if not a.output_root or a.provider_gate or a.baseline:
            p.error('execution requires output root and uses the frozen provider gate and baseline')
        print(json.dumps(execute(a.freeze,a.output_root)['primary'],indent=2))


if __name__ == '__main__':
    main()
