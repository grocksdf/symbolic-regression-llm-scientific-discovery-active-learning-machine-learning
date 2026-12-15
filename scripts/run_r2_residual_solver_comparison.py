"""Matched Run 0007 comparison of frozen E2E and plain Grammar residual search."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import monotonic

import h5py
import numpy as np

from hypothesis_mvp.discovery.r2_structural_analysis import grammar_backend
from scripts import run_r2_run0007_matrix as prior

SCHEMA = 'r2-run0007-residual-solver-development-v1'
PRIMARY = 'e2e_minus_grammar_expanded_residual'
ALGORITHM = {
    **prior.ALGORITHM,
    'generator': 'existing Grammar versus archived Meta E2E, both on identical fit residual rows',
    'primary': PRIMARY,
    'resource_policy': 'same exported proposal cap; internal search effort reported separately',
}


def prepare(source, results):
    source, results = source.resolve(), results.resolve()
    parent = prior.read(source)
    barrier = results / 'CALIBRATION_FROZEN.json'
    if parent['schema'] != prior.SCHEMA or parent != prior.read(results / 'FREEZE.json'):
        raise ValueError('Historical run freeze mismatch')
    stamps = prior.read(barrier)
    blocks = parent['blocks']
    if sorted(Counter(b['task'] for b in blocks).values()) != [2] * 53:
        raise ValueError('Expected 53 paired historical tasks')
    inputs = {str(p): prior.file_hash(p) for p in (source, barrier)}
    for block, stamp in zip(blocks, stamps, strict=True):
        path = results / stamp['path']
        saved = prior.read(path)
        if (prior.file_hash(path) != stamp['sha256']
                or any(saved[k] != block[k] for k in ('task', 'seed', 'bank_identity'))):
            raise ValueError('Historical decision mismatch')
        inputs[str(path)] = stamp['sha256']
        inputs[block['bank_path']] = block['bank_sha256']
    inputs[parent['hdf5']] = parent['hdf5_sha256']
    return {'schema': SCHEMA, 'algorithm': ALGORITHM, 'source': str(source),
            'historical_results': str(results), 'inputs': inputs, 'blocks': blocks,
            'retrospective_development': True, 'confirmation_access_authorized': False,
            'test_ood_access_authorized': False}


def execute(freeze_path, output):
    freeze = prior.read(freeze_path)
    source, results = (Path(freeze[k]) for k in ('source', 'historical_results'))
    if freeze != json.loads(json.dumps(prepare(source, results))):
        raise ValueError('Comparison freeze changed')
    for path, expected in freeze['inputs'].items():
        if prior.file_hash(path) != expected:
            raise ValueError(f'Frozen input changed: {path}')
    parent = prior.read(source)
    stamps = prior.read(results / 'CALIBRATION_FROZEN.json')
    output.mkdir(exist_ok=False)
    pending, rows = [], []
    with h5py.File(parent['hdf5'], 'r') as handle:
        for i, (block, stamp) in enumerate(zip(freeze['blocks'], stamps, strict=True)):
            saved = prior.read(results / stamp['path'])
            row = {k: block[k] for k in ('task', 'seed')}
            row.update(e2e_status=saved['status'], grammar_status='not_attempted',
                       historical_e2e_seconds=saved['elapsed_seconds'])
            rows.append(row)
            if saved['status'] != 'frozen':
                row['reason'] = saved.get('reason')
                continue
            print(f"[{i + 1}/{len(stamps)}] {row['task']} seed={row['seed']}", flush=True)
            ds = handle[block['dataset']]
            engine = prior.read(block['bank_path'])['shared']['E0_rows']
            start = monotonic()
            try:
                decision, state = prior.develop(block, ds, engine, grammar_backend)
            except prior.NUMERIC_ERRORS as error:
                decision, state = {'status': 'development_failed', 'reason': str(error)}, None
            row.update(grammar_status=decision['status'], grammar_seconds=monotonic()-start,
                       e2e_proposals=len(saved['offsets']['slots']))
            if 'generation_indices' in decision and decision['generation_indices'] != saved['generation_indices']:
                raise RuntimeError('Residual generation rows changed')
            path = output / f'GRAMMAR_{i:03d}.json'
            prior.write(path, decision)
            if state is not None:
                pending.append((row, block, saved, state, path, prior.file_hash(path)))
            else:
                row['reason'] = decision.get('reason')
        barrier = output / 'CALIBRATION_FROZEN.json'
        prior.write(barrier, {'freeze_sha256': prior.file_hash(freeze_path),
                              'rows': rows,
                              'grammar': {p.name: sha for _, _, _, _, p, sha in pending}})
        sha = prior.file_hash(barrier)
        for row, block, saved, (law, seen), path, expected in pending:
            if prior.file_hash(barrier) != sha or prior.file_hash(path) != expected:
                raise RuntimeError('Frozen scoring inputs changed')
            try:
                data = prior.load(handle[block['dataset']], block['indices']['diagnosis'], 'diagnosis')
                if seen & data.row_fingerprints:
                    raise ValueError('Diagnosis role overlaps with development rows')
                scores = {}
                for arm, decision in (('e2e', saved), ('grammar', prior.read(path))):
                    scores[arm] = prior.score(decision, law, data)[0]['expanded_residual']
                row['scores'] = scores
                a, b = (scores[arm]['gain'] for arm in ('e2e', 'grammar'))
                if a is not None and b is not None:
                    row['difference'] = a - b
            except prior.NUMERIC_ERRORS as error:
                row['diagnosis_error'] = str(error)
    task_scores = {}
    for task in sorted({row['task'] for row in rows}):
        paired = [row['difference'] for row in rows if row['task'] == task and 'difference' in row]
        if len(paired) == 2:
            task_scores[task] = float(np.mean(paired))
    values = np.array(list(task_scores.values()))
    ci = None
    if len(values) > 1:
        rng = np.random.default_rng(ALGORITHM['bootstrap_seed'])
        means = rng.choice(values, (ALGORITHM['bootstrap_resamples'], len(values))).mean(axis=1)
        ci = np.quantile(means, [.025, .975]).tolist()
    summary = {'primary': PRIMARY, 'registered_coordinates': len(rows),
               'paired_coordinates': sum('difference' in row for row in rows),
               'complete_tasks': len(values), 'task_means': task_scores,
               'task_mean': float(values.mean()) if len(values) else None, 'ci95': ci,
               'grammar_status': dict(Counter(row['grammar_status'] for row in rows))}
    prior.write(output / 'RESULT.json', {'summary': summary, 'rows': rows,
                                        'calibration_sha256': sha, 'api_calls': 0})
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'source', 'historical-results', 'output-root'):
        parser.add_argument('--' + field, type=Path, required=field == 'freeze')
    args = parser.parse_args()
    if args.output_root and not (args.source or args.historical_results):
        execute(args.freeze, args.output_root)
    elif args.source and args.historical_results and not args.output_root:
        if args.freeze.exists():
            raise FileExistsError(args.freeze)
        prior.write(args.freeze, prepare(args.source, args.historical_results))
    else:
        parser.error('Provide either --output-root or both --source and --historical-results')
