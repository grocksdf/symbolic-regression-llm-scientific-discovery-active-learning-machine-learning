"""Run the registered two-cycle dynamic discovery comparison on historical tasks."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import h5py
import numpy as np

from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.discovery.proposal_runtime import ProviderInfrastructureError, ProviderRoute, ProviderSettings
from scripts import dynamic_structure_matrix as matrix, structured_edit_protocol as edits
from scripts import structured_prompt_codec as codec
from scripts import run_deficit_structural_repair as io
from scripts.probe_dynamic_structure_archive import BASE, FIVE, REG
from scripts.provider_transport_preflight import _key
from scripts.run_r2_five_arm_matrix import prior
from scripts.run_r2_structural_analysis import file_hash, write
from scripts.run_s2_material_matrix import NoFormatRepairRuntime
from scripts.s2_plan_contract import SCHEMA as PLAN_CONTRACT
from scripts.stacking_diagnostics import StackingNumericalError

SCHEMA = 'dynamic-structure-provider-development-v1'
OPTIONS = dict(plan_contract=PLAN_CONTRACT, require_site_expression=True, require_target_subtree=True)
MAX_CALLS = 120
TOKEN_LIMIT = 2048
INPUT_LIMIT = 40 * (codec.INPUT_BYTE_LIMITS['propose'] + 2 * codec.INPUT_BYTE_LIMITS['execute'])
ALGORITHM = {'arms':matrix.ARMS,'primary':'D-A','secondary':['B-A','C-B','D-C'],
             'rounds':2,'plans':2,'maximum_executions_per_event':2,'attempts_per_request':1,
             'max_tokens':TOKEN_LIMIT,'max_total_input_bytes':INPUT_LIMIT,
             'failure_policy':'invalid model JSON consumes slot; any failed coordinate retained; transport failure stops dispatch',
             'reference_access':False,'reporting_access':False}


class Runtime(NoFormatRepairRuntime):
    record_invalid_output = True


def prepare(allocation, gate):
    a = prior.read(allocation)
    g = prior.read(gate)
    if a['schema'] != 'dynamic-structure-development-allocation-v1' or len(a['blocks']) != 8:
        raise ValueError('Expected frozen 8-coordinate allocation')
    for path, sha in a['source_sha256'].items():
        if file_hash(path) != sha:
            raise ValueError(f'Allocation source changed: {path}')
    provider = io._provider({'provider_env':g['provider_env_path'],'provider_gate':str(gate.resolve()),
        'provider_url':g['base_url'],'provider_model':g['model'],'reasoning_effort':g['reasoning_effort'],
        'thinking_type':g.get('thinking_type',''),'max_tokens':TOKEN_LIMIT,
        'max_total_input_bytes':INPUT_LIMIT})
    if not provider['provider_gate_credential_content_bound']:
        raise ValueError('Transport gate must bind credential file identity')
    provider.update(attempts_per_request=1,retry_empty_content=False)
    paths = [allocation.resolve(),gate.resolve(),Path(__file__),REG/'EVALUATED_STATIC_E2E_BASELINE.json',
             FIVE/'ALL_DECISIONS_FROZEN.json']
    return {'schema':SCHEMA,'algorithm':ALGORITHM,'allocation':str(allocation.resolve()),
            'gate':str(gate.resolve()),'provider':provider,'blocks':a['blocks'],
            'maximum_logical_calls':MAX_CALLS,'provider_attempts_max':MAX_CALLS,
            'inputs':{str(p):file_hash(p) for p in paths},
            'retrospective_development':True,'confirmation_access_authorized':False,
            'test_ood_access_authorized':False}


def source_records(freeze):
    manifest = prior.read(REG/'EVALUATED_STATIC_E2E_BASELINE.json')
    for name, sha in manifest['files'].items():
        if file_hash(name) != sha:
            raise ValueError('Evaluated baseline identity changed')
    allocation = prior.read(freeze['allocation'])
    receipt = prior.read(FIVE/'RESEARCH_SUPERVISOR_RECEIPT.json')
    freeze_path = Path(prior.read(receipt['contract'])['freeze'])
    if file_hash(freeze_path) != allocation['source_sha256'][str(freeze_path)]:
        raise ValueError('Frozen data allocation changed')
    upstream = prior.read(freeze_path)
    historical = prior.read(upstream['source'])
    if (file_hash(upstream['source']) != upstream['inputs'][upstream['source']]
            or file_hash(historical['hdf5']) != historical['hdf5_sha256']):
        raise ValueError('Historical data identity changed')
    return historical['hdf5'], upstream['blocks'], prior.read(BASE/'STACKING_FROZEN.json')['rows'], (
        prior.read(FIVE/'ALL_DECISIONS_FROZEN.json')['decisions'])


def coordinate_inputs(block, records, handle):
    _, upstream, weights, stamps = records
    i = block['source_index']
    b, w = upstream[i], weights[i]
    if len({(r['task'],r['seed']) for r in (block,b,w)}) != 1:
        raise ValueError('Archived coordinate identity differs')
    path = FIVE/f'DECISION_{i:03d}.json'
    if file_hash(path) != stamps[path.name] or file_hash(b['bank_path']) != b['bank_sha256']:
        raise ValueError('Formula or Bank evidence changed')
    if file_hash(block['old_plan']) != block['old_plan_sha256']:
        raise ValueError('Admission role proof changed')
    winner = prior.read(path)['D']['winner']
    roles = block['roles']
    ds = handle[b['dataset']]
    fit = prior.load(ds, roles['fit'],'fit')
    bank = matrix.Law(prior.read(b['bank_path'])['shared']['E0_rows'],fit,
                      tuple(map(str,roles['fit'])),backend=matrix.REFERENCE_BACKEND)
    if bank.identity != b['bank_identity']:
        raise ValueError('Bank fitting identity differs')
    baseline = matrix.CalibratedEngineBank(bank,winner,w['sigma'],w['weights']['static_plus_direct_e2e'])
    return baseline, fit, lambda role: prior.load(ds,roles[role],role)


def summarize(rows):
    comparisons = {}
    for high, low in ('DA','BA','CB','DC'):
        name = f'{high}-{low}'
        tasks = defaultdict(list)
        for row in rows:
            if name in row.get('contrasts',{}):
                tasks[row['task']].append(row['contrasts'][name])
        vals = [float(np.mean(v)) for _,v in sorted(tasks.items()) if len(v)==2]
        rng = np.random.default_rng(20261201)
        comparisons[name] = {'paired_coordinates':sum(map(len,tasks.values())),
            'complete_tasks':len(vals),'task_mean':float(np.mean(vals)) if vals else None,
            'ci95':np.quantile(rng.choice(vals,(10000,len(vals))).mean(axis=1),[.025,.975]).tolist() if len(vals)>1 else None}
    return comparisons


def execute(path, output=None, *, addressed=False):
    freeze = prior.read(path)
    if freeze != json.loads(json.dumps(prepare(Path(freeze['allocation']),Path(freeze['gate'])))):
        raise ValueError('Provider execution freeze changed')
    records = source_records(freeze)
    preview = output is None
    options = ({**OPTIONS,'require_site_expression':False,'use_node_identity':True}
               if addressed else OPTIONS)
    rows = []
    dispatched = 0
    halted = False
    if not preview:
        output.mkdir(exist_ok=False)
        p = freeze['provider']
        settings = ProviderSettings(routes=(ProviderRoute(base_url=p['provider_url'],model=p['provider_model'],
                             api_key=_key(Path(p['provider_env']))),),attempts=1,
                             retry_empty_content=False,max_tokens=TOKEN_LIMIT,
                             thinking_type=p['thinking_type'],reasoning_effort=p['reasoning_effort'])
        budget = codec.RunInputBudget(INPUT_LIMIT,output/'INPUT_BUDGET_LEDGER')

    with h5py.File(records[0],'r') as handle:
        for i,block in enumerate(freeze['blocks']):
            row = {k:block[k] for k in ('task','seed')}
            rows.append(row)
            if halted:
                row['status'] = 'not_executed_transport_stop'
                continue
            baseline,fit,reader = coordinate_inputs(block, records, handle)
            if preview:
                for blind in (True,False):
                    ctx = matrix.local_context(baseline,fit,tuple(map(str,block['roles']['fit'])),blind=blind)
                    cat = edits.build_catalog(baseline.rows,fit.X.shape[1],baseline.identity,0)
                    system,payload = edits.proposal_request(cat,ctx,2,**options)
                    wire,_ = codec.encode(payload)
                    if not codec.budget(system,wire)['within_limit']:
                        raise ValueError('Initial provider prompt exceeds its budget')
                row.update(status='initial_wire_valid')
                continue
            folder = output/f'coordinate_{i:02d}'
            folder.mkdir()
            runtime = Runtime(EquationRuntime(fit.X.shape[1],refit_policy='pcpi-expanded-fixed-inner-v1'),
                              settings=settings,n_features=fit.X.shape[1],candidates_per_island=2)
            runtime.structured_input_budget = budget

            def generate(arm, cycle, context, bank_rows, capacity):
                nonlocal dispatched
                request = folder/f'{arm}_{cycle}_requests'
                request.mkdir()
                catalog = edits.build_catalog(bank_rows,fit.X.shape[1],context['bank_identity'],cycle)
                if dispatched >= MAX_CALLS:
                    raise RuntimeError('Run logical call cap reached')
                dispatched += 1
                plans, audit = edits.propose(runtime,catalog,context,request/'propose',count=capacity,**options)
                chosen = [plan.identity for plan in plans[:capacity]]
                write(request/'SELECTED.json',{'plans':chosen})
                rows_out, costs = [], [audit]
                for slot,plan in enumerate(plans[:capacity]):
                    target = audit['subtree_contracts'][plan.identity]
                    if not (addressed and target['target_status']=='explicit'):
                        if dispatched >= MAX_CALLS:
                            raise RuntimeError('Run logical call cap reached')
                        dispatched += 1
                    candidate,cost = edits.execute(runtime,plan,catalog,context,request/f'execute_{slot}',chosen,
                        material_policy='advisory',
                        material_contract=audit['material_contracts'][plan.identity],
                        subtree_contract=target, deterministic_explicit=addressed)
                    costs.append(cost)
                    if candidate is not None:
                        rows_out.append(candidate)
                return rows_out,{'costs':costs}

            try:
                result = matrix.run_coordinate(baseline=baseline,fit=fit,read_role=reader,
                    roles=block['roles'],generate=generate,seed=block['seed'],
                    publish=lambda label,payload:write(folder/f'{label}.json',payload))
                row.update(status='scored',**result)
            except ProviderInfrastructureError as error:
                row.update(status='transport_failed',reason=str(error))
                halted = True
            except (ValueError,FloatingPointError, OverflowError, np.linalg.LinAlgError,
                    matrix.UnsupportedReferenceRegression, StackingNumericalError) as error:
                row.update(status='coordinate_failed',reason=str(error))
            print(f"[{i+1}/{len(freeze['blocks'])}] {row['task']} {row['status']}",flush=True)
    if preview:
        print({'initial_prompt_previews':len(rows)*2,'api_calls':0})
        return 0
    result = {'rows':rows,'comparisons':summarize(rows),'logical_slots_consumed':dispatched,
              'statuses':dict(Counter(r['status'] for r in rows)),
              'protocol_complete':all(r['status']=='scored' for r in rows),
              'retrospective_development':True}
    write(output/'RESULT.json',result)
    print(result['comparisons'],flush=True)
    return int(not result['protocol_complete'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('freeze','allocation','gate','output-root'):
        parser.add_argument('--'+name,type=Path,required=name=='freeze')
    parser.add_argument('--preflight',action='store_true')
    a = parser.parse_args()
    if a.allocation and a.gate and not (a.output_root or a.preflight):
        write(a.freeze,prepare(a.allocation,a.gate))
    elif a.output_root or a.preflight:
        if a.output_root and a.preflight:
            parser.error('preflight and execution are separate')
        raise SystemExit(execute(a.freeze,a.output_root))
    else:
        parser.error('provide preparation inputs, --preflight or --output-root')
