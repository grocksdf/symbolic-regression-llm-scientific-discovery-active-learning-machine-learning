"""Frozen, reference-blind development comparison of equal-budget power families."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from scripts.r2_family_coverage import COMMON, POWER_SLOTS, select, write
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_s2_structural_analysis import hash_file


SCHEMA = 'r2-family-coverage-development-v1'
EXCLUDED = ('bio_pop_growth/BPG10', 'bio_pop_growth/BPG18',
            'lsr_transform/II.36.38_4_0', 'lsr_transform/III.17.37_1_0')
ROLES = ('fit', 'left', 'right')
ALGORITHM = {
    'excluded_prior_r2_tasks':list(EXCLUDED),
    'selection':'all other coordinates in the frozen historical source',
    'slots_per_feature':6, 'common_slots':list(COMMON),
    'power_slots':{name:list(slots) for name, slots in POWER_SLOTS.items()},
    'fit_rows':200, 'seeds':[4401, 4402], 'selection_metric':'minimum left MSE',
    'primary':'task mean of seed-wise (integer right MSE - rational right MSE) / their sum',
    'failure_policy':'rejected slots not refilled; any undefined arm score makes primary unavailable',
    'references_used':False, 'llm_calls':0,
}


def read(path):
    return json.loads(Path(path).read_bytes())


def prepare(source):
    source = Path(source).resolve()
    previous = read(source)
    if (previous['confirmation_access_authorized'] or previous['test_ood_access_authorized']
            or previous['retrospective_development'] is not True):
        raise ValueError('historical development source required')
    blocks = [{'task':b['task'], 'seed':b['seed'],
               'roles':{key:b['data'][key] for key in ROLES}}
              for b in previous['blocks'] if b['task'] not in EXCLUDED]
    tasks = {b['task'] for b in blocks}
    keys = {(b['task'], b['seed']) for b in blocks}
    if len(tasks) != 4 or len(blocks) != 8 or keys != {
            (task, seed) for task in tasks for seed in ALGORITHM['seeds']}:
        raise ValueError('expected every remaining historical task and both seeds')
    payload = {'schema':SCHEMA, 'source':str(source), 'source_sha256':hash_file(source),
               'retrospective_development':True, 'confirmation_access_authorized':False,
               'test_ood_access_authorized':False, 'algorithm':ALGORITHM, 'blocks':blocks}
    return {**payload, 'identity':digest(payload)}


def score(chosen, data):
    if chosen is None:
        return {'mse':None, 'reason':'no rankable candidate'}
    try:
        with np.errstate(over='raise', invalid='raise'):
            yhat = design_matrix(data.X, chosen['support']) @ chosen['coefficients']
            return {'mse':float(np.mean((yhat-data.y)**2)), 'reason':None}
    except (ValueError, FloatingPointError) as error:
        return {'mse':None, 'reason':str(error)}


def execute(freeze, output):
    if freeze != prepare(freeze['source']):
        raise ValueError('registration differs from source or fixed configuration')
    output.mkdir(exist_ok=False)
    write(output/'FREEZE.json', freeze)
    pending, row_fingerprints = [], []
    for block in freeze['blocks']:
        ids = [set(block['roles'][role]['row_ids']) for role in ROLES]
        if any(ids[i] & ids[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError('registered roles overlap')
        fit_ids, fit = _load_role(block['roles']['fit'], DataRole.DEVELOPMENT)
        _, left = _load_role(block['roles']['left'], DataRole.VALIDATION)
        if fit.row_fingerprints & left.row_fingerprints:
            raise ValueError('fitting and ranking arrays overlap')
        indices = np.sort(np.random.default_rng(block['seed']).choice(
            len(fit.X), min(ALGORITHM['fit_rows'], len(fit.X)), replace=False))
        arms = {name:select(fit.X[indices], fit.y[indices], left.X, left.y, name) for name in POWER_SLOTS}
        pending.append({'task':block['task'], 'seed':block['seed'],
                        'fit_row_ids':[fit_ids[i] for i in indices], 'arms':arms})
        row_fingerprints.append(fit.row_fingerprints | left.row_fingerprints)
    write(output/'SELECTIONS_FROZEN.json', pending)
    rows, gains = [], defaultdict(list)
    for block, selection, seen in zip(freeze['blocks'], pending, row_fingerprints, strict=True):
        _, right = _load_role(block['roles']['right'], DataRole.VALIDATION)
        if seen & right.row_fingerprints:
            raise ValueError('diagnosis arrays overlap with fitting or ranking')
        scores = {arm:score(result['selected'], right) for arm, result in selection['arms'].items()}
        a, b = (scores[arm]['mse'] for arm in ('integer', 'rational'))
        gain = None if a is None or b is None else (a-b)/(a+b) if a+b else 0.
        gains[block['task']].append(gain)
        rows.append({'task':block['task'], 'seed':block['seed'], 'scores':scores, 'symmetric_gain':gain})
    task_means = {task:None if None in values else float(np.mean(values)) for task, values in gains.items()}
    primary = None if None in task_means.values() else float(np.mean(list(task_means.values())))
    write(output/'RESULT.json', {'protocol_complete':True, 'rows':rows, 'task_means':task_means,
                                 'primary':primary, 'llm_calls':0})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--output-root', type=Path)
    args = parser.parse_args()
    if args.prepare and args.output_root is None:
        write(args.freeze, prepare(args.prepare))
    elif args.prepare is None and args.output_root:
        execute(read(args.freeze), args.output_root)
    else:
        parser.error('use --prepare or --output-root')


if __name__ == '__main__':
    main()
