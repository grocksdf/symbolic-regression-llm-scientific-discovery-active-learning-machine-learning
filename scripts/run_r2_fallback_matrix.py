"""Fixed-route residual comparison on historical tasks outside route development."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from hypothesis_mvp.discovery.r2_structural_analysis import _design, evaluate_frozen, logpdf, mixture
from scripts.audit_r2_residual_offset import select_offsets
from scripts.run_r2_historical import CHECKPOINT, CONFIG, ROLES, prepare_coordinate, read
from scripts.run_r2_structural_analysis import file_hash, make_e2e, write
from scripts.s2_frozen_recovery import restore_law


SCHEMA = 'r2-residual-fallback-development-v1'


def prepare(source, design_source, external, python):
    source, design_source, external, python = (p.resolve() for p in (source, design_source, external, python))
    original, design = read(source), read(design_source)
    if any(f['retrospective_development'] is not True or f['test_ood_access_authorized'] is not False
           or f['confirmation_access_authorized'] is not False for f in (original, design)):
        raise ValueError('requires historical development freezes')
    excluded = {b['task'] for b in design['blocks']}
    blocks = []
    for i, b in enumerate(original['blocks']):
        if b['task'] in excluded:
            continue
        bank_file = source.parent/f'block_{i:02d}'/'E0_FROZEN.json'
        bank = read(bank_file)['law']
        parent = next(row for row in bank['rows'] if row['source'].startswith('engine:'))
        blocks.append({'task':b['task'],'seed':b['seed'],'parent':parent,'input_symbols':b['input_symbols'],
                       'data':{role:b['data'][role] for role in ROLES.values()},
                       'bank_path':str(bank_file),'bank_sha256':file_hash(bank_file)})
    if len(blocks) != 8 or len({b['task'] for b in blocks}) != 4:
        raise ValueError('expected all eight remaining historical coordinates')
    settings = {'python':str(python),'weights':str(external/'model1.pt'),
                'upstream_root':str(external/'symbolicregression-src'),
                'sympytorch_root':str(external/'sympytorch-src'),'trusted_checkpoint':True,'sha256':CHECKPOINT}
    if not all(Path(settings[field]).exists() for field in ('python','weights','upstream_root','sympytorch_root')):
        raise FileNotFoundError('missing local E2E dependency')
    return {'schema':SCHEMA,'source':str(source),'source_sha256':file_hash(source),
            'design_source':str(design_source),'design_source_sha256':file_hash(design_source),
            'historical_development_only':True,'confirmation_access_authorized':False,
            'test_ood_access_authorized':False,'blocks':blocks,'settings':settings,
            'roles':ROLES,'config':asdict(CONFIG),'workers':2,
            'rule':'use flattened winner if frozen; otherwise use offset winner if frozen; otherwise keep Bank',
            'primary':'task-equal difference in conditional log-score gain against flattened-or-Bank',
            'failure_policy':'selected diagnosis failure makes primary unavailable; no outcome-side reroute',
            'llm_calls':0,'reference_access':False,'reporting_access':False}


def execute(freeze, output):
    settings = freeze['settings']
    if freeze != prepare(Path(freeze['source']),Path(freeze['design_source']),
                         Path(settings['weights']).parent,Path(settings['python'])):
        raise ValueError('registration changed')
    if file_hash(Path(settings['weights'])) != CHECKPOINT:
        raise ValueError('checkpoint mismatch')
    output.mkdir(exist_ok=False)
    write(output/'FREEZE.json',freeze)
    e2e = make_e2e(settings,Path(settings['weights']).parent)

    def develop(pair):
        index, block = pair
        folder, dev, load = prepare_coordinate(index,block,output,e2e,arms=('e2e_residual',))
        frozen = read(folder/'SELECTIONS_FROZEN.json')
        residual = frozen['arms']['e2e_residual']
        if residual['status']=='backend_failed':
            raise RuntimeError(residual['error'])
        route = 'flattened' if residual['winner_rank'] is not None else 'unchanged_bank'
        offset = None
        if route == 'unchanged_bank':
            law = restore_law(read(block['bank_path'])['law'])
            offset = select_offsets(residual['records'],dev,law,frozen['config'])
            if offset['winner'] is not None:
                route = 'offset'
        decision = {'task':block['task'],'seed':block['seed'],'route':route,
                    'flat_sha256':file_hash(folder/'SELECTIONS_FROZEN.json'),'offset':offset}
        write(folder/'ROUTE_FROZEN.json',decision)
        return folder,dev,load,decision

    with ThreadPoolExecutor(max_workers=freeze['workers']) as pool:
        pending = list(pool.map(develop,enumerate(freeze['blocks'])))
    routes = output/'ALL_ROUTES_FROZEN.json'
    write(routes,[file_hash(folder/'ROUTE_FROZEN.json') for folder,_,_,_ in pending])
    rows, by_task = [], defaultdict(list)
    for (folder,dev,load,decision), checksum in zip(pending,read(routes),strict=True):
        flat_path = folder/'SELECTIONS_FROZEN.json'
        if file_hash(folder/'ROUTE_FROZEN.json') != checksum or file_hash(flat_path) != decision['flat_sha256']:
            raise ValueError('frozen route changed')
        diagnosis = load('diagnosis')
        flat = evaluate_frozen(read(flat_path),diagnosis,development_blocks=dev)['arms']['e2e_residual']
        route = decision['route']
        base = flat.get('fixed_bank_mixture_logscore_gain') if route=='flattened' else 0.
        gain, error = base, None
        if route=='offset':
            winner = decision['offset']['winner']
            try:
                pred = diagnosis.bank + _design(winner['support'],diagnosis.X) @ winner['coefficients']
                gain = float(np.mean(mixture(diagnosis.logp,logpdf(diagnosis.y,pred,winner['sigma']),
                                             winner['alpha'])-diagnosis.logp))
                if not np.isfinite(gain):
                    raise ValueError('nonfinite offset score')
            except (ValueError,FloatingPointError,OverflowError) as exc:
                gain,error = None,str(exc)
        delta = gain-base if gain is not None and base is not None else None
        by_task[decision['task']].append(delta)
        rows.append({**{k:decision[k] for k in ('task','seed','route')},'baseline_gain':base,
                     'fallback_gain':gain,'delta':delta,'error':error or flat.get('reason')})
    tasks = {k:None if None in v else mean(v) for k,v in by_task.items()}
    write(output/'RESULT.json',{'rows':rows,'task_means':tasks,
                               'primary':None if None in tasks.values() else mean(tasks.values()),'llm_calls':0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','design-source','external','python','freeze','output-root'):
        parser.add_argument('--'+name,type=Path,required=name=='freeze')
    args = parser.parse_args()
    if args.output_root:
        execute(read(args.freeze),args.output_root)
    else:
        if not all((args.source,args.design_source,args.external,args.python)):
            parser.error('creation requires source, design-source, external and python')
        write(args.freeze,prepare(args.source,args.design_source,args.external,args.python))
