"""Freeze an outcome-blind small development allocation for the dynamic matrix."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import argparse

from scripts import dynamic_structure_matrix as matrix
from scripts import probe_dynamic_structure_archive as archive
from scripts.run_r2_five_arm_matrix import prior
from scripts.run_r2_structural_analysis import file_hash, write


def prepare(output):
    baseline = archive.REG/'EVALUATED_STATIC_E2E_BASELINE.json'
    for path, digest in prior.read(baseline)['files'].items():
        if file_hash(path) != digest:
            raise ValueError('Frozen baseline identity changed')
    receipt = prior.read(archive.FIVE/'RESEARCH_SUPERVISOR_RECEIPT.json')
    source = Path(prior.read(receipt['contract'])['freeze'])
    replay = prior.read(archive.REG/'REPLAY_CONTRACT.json')
    if file_hash(source) != replay['inputs'][str(source)]:
        raise ValueError('Source allocation changed')
    audit = archive.ROOT/'outputs/dynamic_e2e_baseline_archive_audit_r2_20261201.json'
    weights = prior.read(archive.BASE/'STACKING_FROZEN.json')['rows']
    cohorts = defaultdict(list)
    source_files = {str(p):file_hash(p) for p in (baseline, source, audit,
                                               Path(__file__),Path(matrix.__file__))}
    for i,(block, trace, row) in enumerate(zip(prior.read(source)['blocks'],
            prior.read(audit)['coordinates'],weights,strict=True)):
        if len({(r['task'],r['seed']) for r in (block,trace,row)}) != 1:
            raise ValueError('Coordinate order mismatch')
        if row['status'] != 'calibration_frozen':
            continue
        plan = Path(trace['loop_path']).parent/'PLAN.json'
        old = prior.read(plan)['row_ids']
        idx = block['indices']
        roles = {'fit':idx['fit'],'baseline_calibration':idx['calibration'],
                 'calibration_0':idx['selection'][::2],'calibration_1':idx['selection'][1::2],
                 'admission_0':list(map(int,old['admission'][0])),
                 'admission_1':list(map(int,old['admission'][1])),
                 'diagnosis':idx['diagnosis']}
        flat = sum(roles.values(),[])
        if not all(roles.values()) or len(flat)!=len(set(flat)) or set(flat).intersection(map(int,old['reporting'])):
            raise ValueError('Historical role collision')
        cohorts[block['task']].append({'task':block['task'],'seed':block['seed'],
             'source_index':i,'roles':roles,'old_plan':str(plan),'old_plan_sha256':file_hash(plan)})
    eligible = [task for task,rows in cohorts.items() if len(rows)==2]
    selected = sorted(eligible,key=lambda name:sha256(f'dynamic-dev-20261201:{name}'.encode()).hexdigest())[:4]
    if len(selected)!=4:
        raise ValueError('Need four complete eligible tasks')
    blocks = [row for task in selected for row in cohorts[task]]
    write(output,{'schema':'dynamic-structure-development-allocation-v1',
        'claim':'historical development allocation; provider execution is not registered',
        'source_sha256':source_files,'blocks':blocks,'arms':matrix.ARMS,
        'primary':'D-A','secondary':['B-A','C-B','D-C'],'rounds':2,
        'max_candidates_per_generation':2,'generation_events_per_coordinate':5,
        'historical_reporting_access':False,'confirmation_access':False,
        'allocation_rule':'first four task hashes among tasks with two baseline calibration commitments',
        'task_bootstrap':{'seed':20261201,'draws':10000,'unit':'task with both seeds'},
        'missing_policy':'keep all coordinates; per-contrast report complete pairs and failures'})
    print({'tasks':selected,'coordinates':len(blocks),'eligible_tasks':len(eligible)})


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    prepare(p.parse_args().output)
