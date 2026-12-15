"""Prospectively paired legacy and addressed-edit rerun of all dynamic arms."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scripts import run_dynamic_structure_matrix as runner
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.run_formula_discovery_evaluation_matrix import bind_truth, read_truth
from scripts.run_r2_structural_analysis import file_hash, write

SCHEMA = 'dynamic-addressed-edit-paired-development-v1'
VERSIONS = ('legacy','addressed')
EVENTS = {'B':(('B',0),('B',1)), 'C':(('C',0),('C',1)), 'D':(('C',0),('D',1))}
ALGORITHM = {**runner.ALGORITHM,'comparison_versions':VERSIONS,
    'primary':'addressed D-A','paired_protocol_effect':'addressed D minus legacy D',
    'reference_access':True,'reference_timing':'after both complete frozen trajectories, structure assessment only',
    'reporting_access':False,
    'decision':'stop expanding this version if delivery improves alone; require clear positive predictive evidence and new matched structure evidence before expansion'}


def prepare(allocation, gate, truth):
    child = runner.prepare(allocation,gate)
    records = {}
    bank_freeze_path = next(Path(p) for p in runner.prior.read(allocation)['source_sha256']
                            if Path(p).name=='MATRIX_FREEZE.json')
    source_blocks = runner.prior.read(bank_freeze_path)['blocks']
    for block in child['blocks']:
        task = block['task']
        if task in records:
            continue
        family,key = task.split('/')
        if family!='lsr_transform':
            raise ValueError('No registered truth mapping for task family')
        table = pq.read_table(truth,columns=['symbols'],filters=[('name','=',key)])
        if table.num_rows!=1:
            raise ValueError('Reference symbol metadata missing or ambiguous')
        symbols = table['symbols'][0].as_py()[1:]
        if len(symbols)+1!=source_blocks[block['source_index']]['shape'][1]:
            raise ValueError('Reference feature order differs from registered training data')
        records[task] = bind_truth({'path':str(truth.resolve()),'task':key,'input_symbols':symbols})
    return {'schema':SCHEMA,'algorithm':ALGORITHM,'blocks':child['blocks'],
            'child':child,'truth_path':str(truth.resolve()),'truth':records,
            'maximum_logical_calls':2*runner.MAX_CALLS,'provider_attempts_max':2*runner.MAX_CALLS,
            'max_total_input_bytes':2*runner.INPUT_LIMIT,'retrospective_development':True,
            'confirmation_access_authorized':False,'test_ood_access_authorized':False}


def metrics(path, freeze):
    results = runner.prior.read(path/'RESULT.json')
    by_arm = {arm:Counter() for arm in EVENTS}
    costs = Counter()
    rows = []
    for i, row in enumerate(results['rows']):
        folder = path/f'coordinate_{i:02d}'
        assert (folder/'ALL_ARMS_FROZEN.json').is_file()
        truth = read_truth(freeze['truth'][row['task']])
        def evaluate(formula):
            return assess_symbolic(formula, truth['expression'],tuple(truth['input_symbols']),
                                   parameter_bindings=truth.get('parameter_bindings'))
        struct = {}
        initial = runner.prior.read(folder/'INITIAL_BANK.json')['A']
        baseline = [evaluate(form['expression']) for form in initial['catalog_rows']]
        struct['A'] = {'catalog_topology_hit':any(x['topology_match'] is True for x in baseline),
                       'catalog_indeterminate':any(x['topology_match'] is None for x in baseline)}
        for arm,event_set in EVENTS.items():
            count = by_arm[arm]
            unique = {}
            for event_arm, cycle in event_set:
                gen = runner.prior.read(folder/f'{event_arm}_{cycle}_GENERATION.json')
                plan = runner.prior.read(folder/f'{event_arm}_{cycle}_requests/propose/PLANS_FROZEN.json')['audit']
                count.update(plan_slots=plan['requested_count'], valid_plans=plan['valid_count'],
                             formulas_delivered=len(gen['rows']))
                for cost in gen['telemetry']['costs']:
                    for key in ('provider_attempts','prompt_tokens','completion_tokens'):
                        val = cost.get(key)
                        count[key] += val or 0
                        count[key+'_unknown'] += val is None
                        if arm!='D' or cycle!=0:  # shared C/D prefix billed once
                            costs[key] += val or 0
                            costs[key+'_unknown'] += val is None
                trace = runner.prior.read(folder/f'CYCLE_{cycle}_CANDIDATES_FROZEN.json')['arms'][arm]
                for item in trace:
                    if item['status']=='fitted':
                        unique[item['row']['support_id']] = item['row']
            scores = [evaluate(r['expression']) for r in unique.values()]
            count['effective_nonduplicate']+=len(unique)
            count['topology_evaluable']+=sum(x['topology_match'] is not None for x in scores)
            count['topology_hits']+=sum(x['topology_match'] is True for x in scores)
            count['canonical_exact_hits']+=sum(x['canonical_exact'] is True for x in scores)
            count['topology_unknown']+=sum(x['topology_match'] is None for x in scores)
            count['coordinates_with_topology_hit']+=any(x['topology_match'] is True for x in scores)
            has_match = any(x['topology_match'] is True for x in scores)
            new_hit = (False if struct['A']['catalog_topology_hit'] else
                None if struct['A']['catalog_indeterminate'] or (not has_match and any(
                    x['topology_match'] is None for x in scores)) else has_match)
            count['new_topology_coordinates'] += new_hit is True
            count['new_topology_unknown'] += new_hit is None
            struct[arm] = {'effective_nonduplicate':len(unique),'symbolic_assessments':scores,
                           'new_topology_vs_initial_catalog':new_hit}
        previous = initial['identity']
        updates = 0
        for cycle in range(2):
            identity = runner.prior.read(folder/f'D_{cycle}_ADMISSION.json')['deployed_bank']['identity']
            updates += identity!=previous
            previous=identity
        by_arm['D']['actual_bank_updates']+=updates
        rows.append({**row,'structure':struct,'D_updates':updates})
    for count in by_arm.values():
        count['plan_pass_rate'] = count['valid_plans']/count['plan_slots']
        count['formula_delivery_per_slot'] = count['formulas_delivered']/count['plan_slots']
        count['formula_delivery_per_valid_plan'] = (count['formulas_delivered']/count['valid_plans']
                                                     if count['valid_plans'] else None)
        count['structure_hit_rate_evaluable'] = (count['topology_hits']/count['topology_evaluable']
                                                  if count['topology_evaluable'] else None)
    return {'rows':rows,'bank_conditional_scores':results['comparisons'],'by_arm':by_arm,
            'actual_usage_excluding_shared_duplicate':costs}


def paired(old, new):
    rows = defaultdict(list)
    for a,b in zip(old['rows'],new['rows'],strict=True):
        if (a['task'],a['seed'])!=(b['task'],b['seed']) or abs(a['scores']['A']-b['scores']['A'])>1e-10:
            raise ValueError('Pairing or shared baseline score differs')
        rows[a['task']].append({arm:b['scores'][arm]-a['scores'][arm] for arm in EVENTS})
    summary = {}
    for arm in EVENTS:
        tasks = {task:float(np.mean([r[arm] for r in group])) for task,group in sorted(rows.items()) if len(group)==2}
        values = list(tasks.values())
        rng = np.random.default_rng(20261201)
        interval = np.quantile(rng.choice(values,(10000,len(values))).mean(axis=1),[.025,.975]).tolist()
        summary[arm] = {'tasks':len(tasks),'mean':float(np.mean(values)),'ci95':interval,'task_means':tasks}
    return summary


def execute(path, output=None):
    frozen = runner.prior.read(path)
    child = frozen['child']
    if frozen != json.loads(json.dumps(prepare(Path(child['allocation']),Path(child['gate']),Path(frozen['truth_path'])))):
        raise ValueError('Paired protocol freeze changed')
    if output is None:
        setup = path.with_name('CHILD_PROVIDER_FREEZE.json')
        for version in VERSIONS:
            runner.execute(setup, addressed=version=='addressed')
        return 0
    output.mkdir(exist_ok=False)
    setup = output/'CHILD_PROVIDER_FREEZE.json'
    write(setup,child)
    statuses = {}
    for version in VERSIONS:
        statuses[version] = runner.execute(setup,output/version,addressed=version=='addressed')
        if statuses[version]:
            write(output/'RESULT.json', {'protocol_complete':False,'versions':statuses,
                                          'paired_effect_authorized':False})
            return 1
    outcomes = {version:metrics(output/version,frozen) for version in VERSIONS}
    differences = paired(outcomes['legacy'],outcomes['addressed'])
    address = outcomes['addressed']
    legacy = outcomes['legacy']
    go = (address['bank_conditional_scores']['D-A']['ci95'][0] > 0
          and differences['D']['ci95'][0] > 0
          and address['by_arm']['D']['new_topology_coordinates'] > legacy['by_arm']['D']['new_topology_coordinates'])
    write(output/'RESULT.json', {'protocol_complete':True,
          'outcomes':outcomes,'addressed_minus_legacy':differences,
          'development_expansion_gate': 'GO' if go else 'NO_GO',
          'historical_development':True})
    for version,result in outcomes.items():
        print(version, result['bank_conditional_scores'],result['by_arm'],flush=True)
    return 0


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('allocation','gate','truth','freeze','output-root'):
        p.add_argument('--'+name,type=Path,required=name=='freeze')
    p.add_argument('--preflight',action='store_true')
    a = p.parse_args()
    if a.allocation and a.gate and a.truth:
        record = prepare(a.allocation,a.gate,a.truth)
        write(a.freeze,record)
        write(a.freeze.with_name('CHILD_PROVIDER_FREEZE.json'),record['child'])
    elif a.preflight or a.output_root:
        raise SystemExit(execute(a.freeze,a.output_root))
    else:
        p.error('prepare with allocation, gate and truth or specify preflight/execute')
