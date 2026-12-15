"""Retrospective R2 prediction comparison on the complete Run 0007 allocation."""
import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic

import h5py
import numpy as np

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.r2_predictive_correction import calibrate, predict
from hypothesis_mvp.discovery.r2_structural_analysis import _mse
from scripts.audit_r2_residual_offset import prediction_parts, select_offsets
from scripts.run_r2_historical import CONFIG, read
from scripts.run_r2_predictive_correction import CONFIG as PREDICTIVE, atoms_for, correction_for
from scripts.run_r2_structural_analysis import file_hash, make_e2e, write
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND, RANK_REDUCED_BACKEND


SCHEMA = 'r2-run0007-predictive-development-v1'
REPAIR_SCHEMA = 'r2-run0007-predictive-coverage-repair-v1'
ROLES = ('fit', 'calibration', 'selection', 'diagnosis')
NUMERIC_ERRORS = (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError)
ALGORITHM = {
    'predictive': PREDICTIVE,
    'predictor': REFERENCE_BACKEND,
    'search': asdict(CONFIG),
    'generator': 'Meta E2E on fit X and y minus frozen Bank mean',
    'selection': 'existing offset selection on calibration and selection roles, shared by both paths',
    'roles': ['discovery_development', 'discovery_validation_first_half',
              'discovery_validation_second_half', 'gap_audit'],
    'failure_policy': 'retain all 106; no imputation; complete-pair task subset requires both seeds',
    'bootstrap_seed': 20261126,
    'bootstrap_resamples': 10000,
    'llm_calls': 0,
    'reporting_access': False,
    'reference_access': False,
}


REPAIR_ALGORITHM = {**ALGORITHM,
    'predictor': 'strict reference on E2E failures; identifiable-subspace reference on rank failures',
    'failure_policy': 'retain the seven original failures in a separate supplement; no pooled effect',
    'primary': 'number of the seven coordinates scoring both registered predictive paths',
}


def external_identity(settings):
    files = [Path(settings[k]) for k in ('python', 'weights')]
    for key in ('upstream_root', 'sympytorch_root'):
        root = Path(settings[key])
        sources = sorted(root.rglob('*.py'))
        if not sources:
            raise ValueError(f'No external Python sources under {root}')
        files.extend(sources)
    return {str(path): file_hash(path) for path in files}


def prepare(roles_path, numeric_path, settings_path):
    roles, numeric = read(roles_path), read(numeric_path)
    settings = read(settings_path)['settings']
    if Path(numeric['role_preflight']).resolve() != roles_path.resolve():
        raise ValueError('Bank preflight names a different role allocation')
    by_key = {(r['task'], r['seed']): r for r in numeric['rows']}
    blocks = []
    for row in roles['rows']:
        key = (row['family'] + '/' + row['task'], row['seed'])
        check = by_key.pop(key)
        indices = row['row_indices']
        allowed = [index for role in (*ROLES, 'reporting_exclusion') for index in indices[role]]
        if len(set(allowed)) != len(allowed) or not all(0 <= i < row['shape'][0] for i in allowed):
            raise ValueError('Overlap or invalid development indices')
        if not check['bank_error'] and not check['domain_errors'] and not check['bank_identity']:
            raise ValueError('Missing preflight Bank identity')
        blocks.append({'task': key[0], 'seed': key[1], 'dataset': row['dataset'],
                       'shape': row['shape'], 'indices': {role: indices[role] for role in ROLES},
                       'bank_path': row['engine_commitment'], 'bank_sha256': row['engine_sha256'],
                       'bank_identity': check['bank_identity'],
                       'reason': check['bank_error'] or (str(check['domain_errors']) if check['domain_errors'] else None)})
    if by_key or len(blocks) != 106 or set(Counter(b['task'] for b in blocks).values()) != {2}:
        raise ValueError('Incomplete Run 0007 allocation')
    inputs = {str(p.resolve()): file_hash(p) for p in (roles_path, numeric_path, settings_path)}
    allocation = read(roles['registration'])
    if file_hash(roles['registration']) != roles['registration_sha256']:
        raise ValueError('Role allocation source changed')
    inputs[roles['registration']] = roles['registration_sha256']
    external = external_identity(settings)
    if external[settings['weights']] != settings['sha256'].lower():
        raise ValueError('E2E checkpoint differs')
    return {'schema': SCHEMA, 'algorithm': ALGORITHM, 'inputs': inputs,
            'e2e': settings, 'external_sha256': external, 'hdf5': allocation['hdf5'],
            'hdf5_sha256': roles['hdf5_sha256'], 'blocks': blocks,
            'retrospective_development': True, 'test_ood_access_authorized': False,
            'confirmation_access_authorized': False}


def load(dataset, indices, role):
    order = np.argsort(indices)
    values = np.asarray(dataset[np.asarray(indices)[order], :], dtype=float)[np.argsort(order)]
    return RoleDataset(DataRole.DEVELOPMENT if role == 'fit' else DataRole.VALIDATION,
                       values[:, 1:], values[:, 0])


def develop(block, dataset, engine, solve):
    fit, cal, sel = (load(dataset, block['indices'][role], role) for role in ROLES[:3])
    if (fit.row_fingerprints & cal.row_fingerprints or fit.row_fingerprints & sel.row_fingerprints
            or cal.row_fingerprints & sel.row_fingerprints):
        return {'status': 'role_overlap', 'reason': 'development row fingerprint overlap'}, None
    law = Law(engine, fit, tuple(map(str, block['indices']['fit'])),
              backend=block.get('predictor', REFERENCE_BACKEND))
    if law.identity != block['bank_identity']:
        raise RuntimeError('Reference Bank identity differs from preflight')
    cfg = replace(CONFIG, seed=block['seed'])
    fit_atoms = atoms_for(law, fit)
    indices = np.sort(np.random.default_rng(cfg.seed).choice(
        len(fit.X), size=min(len(fit.X), cfg.max_input_points), replace=False))
    try:
        raw, trace = solve(fit.X[indices], (fit.y - fit_atoms.mean())[indices], cfg)
    except (RuntimeError, TimeoutExpired, OSError) as error:
        return {'status': 'backend_failed', 'reason': str(error)}, None
    records = [{'rank': i, 'status': 'export_rejected' if not r.get('expression') else 'exported',
                'raw_expression': r.get('expression'), 'reason': r.get('error')}
               for i, r in enumerate(raw[:cfg.proposal_cap], 1)]
    offsets = select_offsets(records, (fit, cal, sel), law, asdict(cfg))
    decision = {'offsets': offsets, 'raw': raw, 'backend_trace': trace, 'status': 'abstained',
                'generation_indices': [block['indices']['fit'][i] for i in indices]}
    if offsets['winner'] is None:
        decision['reason'] = 'no scorable offset candidate'
        return decision, None
    try:
        candidate = correction_for({'correction': offsets['winner']}, cal)
        anchor = np.sqrt(_mse(fit.y, fit_atoms.mean()))
        floor = max(float(np.std(fit.y))*PREDICTIVE['sigma_floor_relative'], 1e-12)
        decision['arms'] = calibrate(atoms_for(law, cal), cal.y, candidate,
                                     sigma_anchor=anchor, sigma_floor=floor)
    except NUMERIC_ERRORS as error:
        decision.update(status='calibration_failed', reason=str(error))
        return decision, None
    decision['status'] = 'frozen'
    return decision, (law, fit.row_fingerprints | cal.row_fingerprints | sel.row_fingerprints)


def score(decision, law, data):
    bank = atoms_for(law, data)
    original = law.logpdf(data)
    metrics = {}
    for name, params in decision['arms'].items():
        try:
            active = ((name == 'translated_residual' and params['beta'] != 0)
                      or (name == 'expanded_residual' and params['alpha'] != 0))
            candidate = (correction_for({'correction': decision['offsets']['winner']}, data)
                         if active else np.zeros(len(data.y)))
            mean, density = predict(bank, data.y, candidate, name, params)
            metrics[name] = {'gain': float(np.mean(density-original)), 'mse': _mse(data.y, mean)}
        except NUMERIC_ERRORS as error:
            metrics[name] = {'gain': None, 'mse': None, 'error': str(error)}
    contrasts = {}
    for key, (a, b) in PREDICTIVE['contrasts'].items():
        va, vb = metrics[a]['gain'], metrics[b]['gain']
        contrasts[key] = None if va is None or vb is None else va-vb
    return metrics, contrasts


def summarize(rows):
    by_task = defaultdict(list)
    for row in rows:
        by_task[row['task']].append(row.get('contrasts', {}))
    summaries = {}
    for key in PREDICTIVE['contrasts']:
        task_means = {}
        for task, results in by_task.items():
            values = [r.get(key) for r in results]
            if len(values) == 2 and None not in values:
                task_means[task] = float(np.mean(values))
        sample = np.asarray(list(task_means.values()))
        interval = None
        if len(sample) > 1:
            rng = np.random.default_rng(ALGORITHM['bootstrap_seed'])
            means = rng.choice(sample, (ALGORITHM['bootstrap_resamples'], len(sample))).mean(axis=1)
            interval = np.quantile(means, [.025, .975]).tolist()
        summaries[key] = {
            'complete_pair_tasks': len(sample), 'task_means': task_means,
            'complete_pair_coordinates': sum(r.get(key) is not None for v in by_task.values() for r in v),
            'complete_pair_task_mean': float(np.mean(sample)) if len(sample) else None,
            'complete_pair_task_ci95': interval,
            'positive_tasks': int(np.count_nonzero(sample > 0)),
            'zero_tasks': int(np.count_nonzero(sample == 0)),
            'negative_tasks': int(np.count_nonzero(sample < 0)),
            'leave_one_task_out': ({task: float((sample.sum()-value)/(len(sample)-1))
                                    for task, value in task_means.items()} if len(sample) > 1 else {}),
            'all_task_mean': float(np.mean(sample)) if len(sample) == len(by_task) else None,
        }
    return {'registered_coordinates': len(rows), 'registered_tasks': len(by_task),
            'statuses': dict(Counter(row['status'] for row in rows)), 'contrasts': summaries}


def execute(freeze, output):
    # JSON normalizes tuples in reused settings and arm lists.
    repair = freeze['schema'] == REPAIR_SCHEMA
    expected = REPAIR_ALGORITHM if repair else ALGORITHM
    if (freeze['schema'] not in (SCHEMA, REPAIR_SCHEMA)
            or freeze['algorithm'] != json.loads(json.dumps(expected))):
        raise ValueError('Unknown matrix or altered algorithm')
    if repair:
        keys = [(b['task'], b['seed']) for b in freeze['blocks']]
        if (len(keys) != 7 or len(set(keys)) != 7
                or Counter(b['predictor'] for b in freeze['blocks']) !=
                   {REFERENCE_BACKEND: 3, RANK_REDUCED_BACKEND: 4}):
            raise ValueError('Invalid seven-coordinate repair allocation')
    elif any('predictor' in block for block in freeze['blocks']):
        raise ValueError('Original matrix requires the original strict reference Bank')
    hdf5 = Path(freeze['hdf5'])
    for path, expected in {**freeze['inputs'], **freeze['external_sha256'],
                           str(hdf5): freeze['hdf5_sha256']}.items():
        if file_hash(path) != expected:
            raise ValueError(f'Frozen input changed: {path}')
    for block in freeze['blocks']:
        if file_hash(block['bank_path']) != block['bank_sha256']:
            raise ValueError('Frozen Engine commitment changed')
    solve = make_e2e(freeze['e2e'], Path.cwd())
    output.mkdir(exist_ok=False)
    write(output/'FREEZE.json', freeze)
    pending = []
    with h5py.File(hdf5, 'r') as handle:
        for i, block in enumerate(freeze['blocks']):
            print(f"[{i+1}/{len(freeze['blocks'])}] {block['task']} seed={block['seed']}", flush=True)
            start = monotonic()
            dataset = handle[block['dataset']]
            if list(dataset.shape) != block['shape']:
                raise ValueError('Dataset shape changed')
            if block['reason']:
                decision, state = {'status': 'bank_unsupported', 'reason': block['reason']}, None
            else:
                engine = read(block['bank_path'])['shared']['E0_rows']
                try:
                    decision, state = develop(block, dataset, engine, solve)
                except NUMERIC_ERRORS as error:
                    decision, state = {'status': 'development_failed', 'reason': str(error)}, None
            decision.update(task=block['task'], seed=block['seed'], bank_identity=block['bank_identity'],
                            elapsed_seconds=monotonic()-start)
            path = output/f'DECISION_{i:03d}.json'
            write(path, decision)
            pending.append((block, path, file_hash(path), state))
        barrier = output/'CALIBRATION_FROZEN.json'
        write(barrier, [dict(path=path.name, sha256=checksum) for _,path,checksum,_ in pending])
        checksum = file_hash(barrier)
        if any(file_hash(path) != expected for _,path,expected,_ in pending):
            raise ValueError('Frozen decision changed before evaluation')
        rows = []
        for block, path, expected, state in pending:
            if file_hash(barrier) != checksum or file_hash(path) != expected:
                raise ValueError('Frozen decision changed')
            decision = read(path)
            row = {k: decision[k] for k in ('task','seed','status','elapsed_seconds')}
            if state is not None:
                law, prior = state
                try:
                    data = load(handle[block['dataset']], block['indices']['diagnosis'], 'diagnosis')
                    if prior & data.row_fingerprints:
                        row.update(status='role_overlap', reason='diagnosis row fingerprint overlap')
                    else:
                        metrics, contrasts = score(decision, law, data)
                        row.update(arms=metrics, contrasts=contrasts,
                                   status='scored' if contrasts['translated_minus_expanded'] is not None else 'unscorable')
                except NUMERIC_ERRORS as error:
                    row.update(status='unscorable', reason=str(error))
            else:
                row['reason'] = decision['reason']
            rows.append(row)
    if repair:
        statuses = Counter(row['status'] for row in rows)
        summary = {'registered_coordinates': len(rows), 'scored_coordinates': statuses['scored'],
                   'statuses': dict(statuses), 'historical_matrix_recomputed': False,
                   'pooled_effect_authorized': False}
    else:
        summary = summarize(rows)
    write(output/'RESULT.json', {'summary': summary, 'rows': rows, 'calibration_sha256': checksum,
                                 'llm_calls': 0, 'retrospective_development': True})
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'roles', 'numeric', 'settings', 'output-root'):
        parser.add_argument('--'+field, type=Path, required=field == 'freeze')
    args = parser.parse_args()
    if args.output_root and not any((args.roles, args.numeric, args.settings)):
        execute(read(args.freeze), args.output_root)
    elif not args.output_root and all((args.roles, args.numeric, args.settings)):
        write(args.freeze, prepare(args.roles, args.numeric, args.settings))
    else:
        parser.error('provide either preparation inputs or an output root')
