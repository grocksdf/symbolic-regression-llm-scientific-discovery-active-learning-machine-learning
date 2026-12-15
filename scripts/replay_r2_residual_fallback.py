"""Replay a development-side availability rule over two frozen residual fits."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from hypothesis_mvp.discovery.r2_structural_analysis import validate_freeze
from scripts.run_r2_historical import read
from scripts.run_r2_structural_analysis import file_hash, write


def replay(flattened, offset, output):
    offset_selection = offset/'SELECTIONS_FROZEN.json'
    alternate = read(offset_selection)
    hashes = read(flattened/'ALL_SELECTIONS_FROZEN.json')
    if (len(alternate) != len(hashes)
            or read(offset/'DESIGN.json')['parent_design_sha256'] != file_hash(flattened/'DESIGN.json')):
        raise ValueError('incompatible residual runs')
    decisions = []
    for i, (candidate, checksum) in enumerate(zip(alternate, hashes, strict=True)):
        path = flattened/f'coordinate_{i:04d}'/'SELECTIONS_FROZEN.json'
        if file_hash(path) != checksum:
            raise ValueError('flattened selection changed')
        frozen = read(path)
        validate_freeze(frozen)
        arm = frozen['arms']['e2e_residual']
        if (frozen['config']['seed'] != candidate['seed'] or
                [(r['rank'],r['raw_expression']) for r in arm['records']] !=
                [(r['rank'],r['correction']) for r in candidate['slots']]):
            raise ValueError('candidate slots or seed differ')
        route = ('flattened' if arm['winner_rank'] is not None else
                 'offset' if candidate['winner'] is not None else 'unchanged_bank')
        decisions.append({'task':candidate['task'], 'seed':candidate['seed'], 'route':route,
                          'flattened_freeze_hash':frozen['freeze_hash'],
                          'rank':arm['winner_rank'] if route=='flattened' else
                                 candidate['winner']['rank'] if route=='offset' else None})
    output.mkdir(exist_ok=False)
    commitment = output/'ROUTES_FROZEN.json'
    write(commitment, {'rule':'choose flattened if it has a frozen winner, otherwise offset if it has a frozen winner',
                       'scope':'retrospective rule designed after viewing prior aggregate development results',
                       'offset_selection_sha256':file_hash(offset_selection), 'decisions':decisions})
    prior = read(offset/'RESULT.json')
    if prior['selection_sha256'] != read(commitment)['offset_selection_sha256']:
        raise ValueError('offset scores refer to a different selection')
    scores = {(r['task'],r['seed']):r for r in prior['rows']}
    rows, groups = [], defaultdict(list)
    for i, route in enumerate(decisions):
        historical = read(flattened/f'coordinate_{i:04d}'/'DIAGNOSIS_AND_TOPOLOGY.json')
        key = route['task'], route['seed']
        if (historical['task'],historical['seed']) != key or historical['diagnosis']['freeze_hash'] != route['flattened_freeze_hash']:
            raise ValueError('diagnosis and route identities differ')
        flat = historical['diagnosis']['arms']['e2e_residual']
        alt = scores[key]
        flat_gain = flat.get('fixed_bank_mixture_logscore_gain')
        gain = {'flattened':flat_gain, 'offset':alt['offset_logscore_gain'], 'unchanged_bank':0.}[route['route']]
        mse = {'flattened':flat.get('candidate_mse'), 'offset':alt['offset_mse'],
               'unchanged_bank':alt['bank_mse']}[route['route']]
        # No switch or Bank substitution after a selected candidate fails on diagnosis.
        baseline = flat_gain if flat['winner_rank'] is not None else 0.
        delta = gain-baseline if gain is not None and baseline is not None else None
        groups[key[0]].append(delta)
        rows.append({**route,'candidate_mse':mse,'bank_mse':alt['bank_mse'],'bank_logscore_gain':gain,
                     'flattened_or_bank_logscore_gain':baseline,'paired_delta':delta})
    task_means = {t:None if None in values else mean(values) for t,values in groups.items()}
    write(output/'RESULT.json',{'route_sha256':file_hash(commitment),'rows':rows,'task_means':task_means,
        'task_equal_delta':None if None in task_means.values() else mean(task_means.values()),'llm_calls':0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('flattened','offset','output'):
        parser.add_argument('--'+field, type=Path, required=True)
    args = parser.parse_args()
    replay(args.flattened,args.offset,args.output)
