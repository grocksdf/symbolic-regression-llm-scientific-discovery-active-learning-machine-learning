"""Five-arm Run 0007 retrospective predictive comparison."""
import argparse
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import monotonic

import h5py
import numpy as np

from hypothesis_mvp.discovery.r2_structural_analysis import (
    _design, _fit_design, _mse, calibrate_alpha, grammar_backend, logpdf, mixture,
)
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.run_r2_residual_solver_comparison import prepare as paired_freeze, prior

SCHEMA = 'r2-run0007-five-arm-development-v1'
PAIRS = ('ED', 'EC', 'CB', 'EA')
ALGORITHM = {**prior.ALGORITHM, 'primary': 'E-D', 'secondary': ['E-C', 'C-B', 'E-A'],
             'generator': 'A scale only; B/C Grammar direct/residual; D/E E2E direct/residual',
             'failure_policy': 'retain 106 coordinates; task estimates require both seeds per contrast'}


def prepare(source, historical, grammar):
    freeze = paired_freeze(source, historical)
    grammar = grammar.resolve()
    barrier = grammar / 'CALIBRATION_FROZEN.json'
    record = prior.read(barrier)
    parent_contract = grammar / 'RESEARCH_SUPERVISOR_RECEIPT.json'
    receipt = prior.read(parent_contract)
    contract_path = Path(receipt['contract'])
    contract = prior.read(contract_path)
    paired = prior.read(contract['freeze'])
    if (receipt['exit_code'] != 0 or receipt['identity'] != contract['identity']
            or record['freeze_sha256'] != prior.file_hash(contract['freeze'])
            or paired['inputs'] != freeze['inputs'] or paired['blocks'] != freeze['blocks']):
        raise ValueError('Grammar source does not match frozen E2E allocation')
    freeze['inputs'].update({str(p): prior.file_hash(p) for p in (barrier, parent_contract, contract_path, Path(contract['freeze']))})
    for name, digest in record['grammar'].items():
        freeze['inputs'][str(grammar / name)] = digest
    freeze['inputs'].update(prior.read(source)['external_sha256'])
    return {**freeze, 'schema': SCHEMA, 'algorithm': ALGORITHM, 'grammar': str(grammar)}


def direct(solve, fit, cal, sel, law, cfg, indices, anchor, floor):
    raw, trace = solve(fit.X[indices], fit.y[indices], cfg)
    baseline = [law.logpdf(data) for data in (cal, sel)]
    rows, seen = [], set()
    for rank, proposal in enumerate(raw[:cfg.proposal_cap], 1):
        expr = proposal.get('expression')
        row = {'rank': rank, 'expression': expr}
        rows.append(row)
        try:
            if not expr:
                raise ValueError('No exported expression')
            support = tuple(sorted(set(compile_fixed_formula_support(expr, fit.X.shape[1])) | {'intercept'}))
            if support in seen:
                row['status'] = 'duplicate_support'
                continue
            coeff = _fit_design(_design(support, fit.X), fit.y)
            predictions = [_design(support, data.X) @ coeff for data in (cal, sel)]
            sigma = max(np.sqrt(_mse(cal.y, predictions[0])), floor)
            density = [logpdf(data.y, pred, sigma) for data, pred in zip((cal, sel), predictions)]
            alpha = calibrate_alpha(baseline[0], density[0], cfg.alpha_max)
            gain = float(np.mean(mixture(baseline[1], density[1], alpha) - baseline[1]))
            row.update(status='scored', support=support, coefficients=coeff.tolist(),
                       selection_gain=gain, selection_mse=_mse(sel.y, predictions[1]))
            seen.add(support)
        except (SyntaxError, TypeError, *prior.NUMERIC_ERRORS) as error:
            row.update(status='rejected', reason=str(error))
    scored = [row for row in rows if row['status'] == 'scored']
    winner = min(scored, key=lambda r: (-r['selection_gain'], r['selection_mse'], r['rank'])) if scored else None
    result = {'raw': raw, 'backend_trace': trace, 'candidates': rows, 'winner': winner,
              'status': 'frozen' if winner else 'abstained'}
    if winner:
        atoms = prior.atoms_for(law, cal)
        center = _design(winner['support'], cal.X) @ winner['coefficients']
        result['params'] = prior.calibrate(atoms, cal.y, center-atoms.mean(), sigma_anchor=anchor,
                                           sigma_floor=floor)['expanded_residual']
    return result


def execute(path, output):
    freeze = prior.read(path)
    source, history, grammar = (Path(freeze[k]) for k in ('source', 'historical_results', 'grammar'))
    if freeze != json.loads(json.dumps(prepare(source, history, grammar))):
        raise ValueError('Five-arm freeze changed')
    for name, digest in freeze['inputs'].items():
        if prior.file_hash(name) != digest:
            raise ValueError(f'Input identity changed: {name}')
    parent = prior.read(source)
    solve = prior.make_e2e(parent['e2e'], Path.cwd())
    stamps = prior.read(history / 'CALIBRATION_FROZEN.json')
    output.mkdir(exist_ok=False)
    rows, pending = [], []
    with h5py.File(parent['hdf5'], 'r') as handle:
        for i, (block, stamp) in enumerate(zip(freeze['blocks'], stamps, strict=True)):
            row = {k: block[k] for k in ('task', 'seed')}
            rows.append(row)
            print(f"[{i+1}/{len(stamps)}] {row['task']} seed={row['seed']}", flush=True)
            if block['reason']:
                row['failure'] = block['reason']
                continue
            ds = handle[block['dataset']]
            roles = block['indices']
            fit, cal, sel = (prior.load(ds, roles[name], name) for name in prior.ROLES[:3])
            seen = fit.row_fingerprints | cal.row_fingerprints | sel.row_fingerprints
            if any(a.row_fingerprints & b.row_fingerprints for a,b in ((fit,cal),(fit,sel),(cal,sel))):
                row['failure'] = 'development role overlap'
                continue
            law = prior.Law(prior.read(block['bank_path'])['shared']['E0_rows'], fit,
                            tuple(map(str, roles['fit'])), backend=prior.REFERENCE_BACKEND)
            if law.identity != block['bank_identity']:
                raise ValueError('Bank identity changed')
            cfg = prior.replace(prior.CONFIG, seed=block['seed'])
            indices = np.sort(np.random.default_rng(cfg.seed).choice(len(fit.X),
                              min(len(fit.X), cfg.max_input_points), replace=False))
            expected = [roles['fit'][j] for j in indices]
            anchor = np.sqrt(_mse(fit.y, prior.atoms_for(law, fit).mean()))
            floor = max(float(np.std(fit.y))*prior.PREDICTIVE['sigma_floor_relative'], 1e-12)
            decision = {'A': {'status':'frozen', 'params':prior.calibrate(
                prior.atoms_for(law,cal), cal.y, None, sigma_anchor=anchor,
                sigma_floor=floor)['translated_scale']}}
            for label, archived in (('C', grammar/f'GRAMMAR_{i:03d}.json'), ('E', history/stamp['path'])):
                saved = prior.read(archived) if str(archived) in freeze['inputs'] else {'status':'not_attempted'}
                decision[label] = {'status':saved['status'], 'archive':str(archived)}
                if saved['status'] == 'frozen':
                    if saved['generation_indices'] != expected:
                        raise ValueError('Archived search rows differ')
                    decision[label].update(params=saved['arms']['expanded_residual'],
                                           winner=saved['offsets']['winner'])
            for label, backend in (('B', grammar_backend), ('D', solve)):
                start = monotonic()
                try:
                    decision[label] = direct(backend, fit, cal, sel, law, cfg, indices, anchor, floor)
                except (RuntimeError, TimeoutExpired, OSError, *prior.NUMERIC_ERRORS) as error:
                    decision[label] = {'status':'failed', 'reason':str(error)}
                decision[label]['elapsed_seconds'] = monotonic()-start
            row['statuses'] = {arm:d['status'] for arm,d in decision.items()}
            target = output / f'DECISION_{i:03d}.json'
            prior.write(target, decision)
            pending.append((row, block, law, seen, target, prior.file_hash(target)))
        barrier = output / 'ALL_DECISIONS_FROZEN.json'
        prior.write(barrier, {'freeze_sha256':prior.file_hash(path),
                              'decisions': {p.name:s for _,_,_,_,p,s in pending}})
        stamp = prior.file_hash(barrier)
        for row, block, law, seen, target, digest in pending:
            if prior.file_hash(barrier) != stamp or prior.file_hash(target) != digest:
                raise ValueError('Decision changed before diagnosis')
            data = prior.load(handle[block['dataset']], block['indices']['diagnosis'], 'diagnosis')
            if seen & data.row_fingerprints:
                row['failure'] = 'diagnosis role overlap'
                continue
            atoms = prior.atoms_for(law, data)
            scores, errors = {}, {}
            for arm,d in prior.read(target).items():
                if d['status'] != 'frozen':
                    continue
                try:
                    params = d['params']
                    delta = np.zeros(len(data.y))
                    if arm != 'A' and params['alpha'] != 0:
                        if arm in ('B','D'):
                            w = d['winner']
                            delta = _design(w['support'], data.X) @ w['coefficients'] - atoms.mean()
                        else:
                            delta = prior.correction_for({'correction': d['winner']}, data)
                    mean, density = prior.predict(atoms, data.y, delta,
                        'translated_scale' if arm=='A' else 'expanded_residual',params)
                    scores[arm] = {'logscore':float(np.mean(density)), 'mse':_mse(data.y,mean)}
                except prior.NUMERIC_ERRORS as error:
                    errors[arm] = str(error)
            row.update(scores=scores, diagnosis_errors=errors)
    stats = {}
    for a,b in PAIRS:
        tasks = {}
        for row in rows:
            s = row.get('scores', {})
            if a in s and b in s:
                tasks.setdefault(row['task'], []).append(s[a]['logscore']-s[b]['logscore'])
        complete = {k:float(np.mean(v)) for k,v in sorted(tasks.items()) if len(v)==2}
        v = np.array(list(complete.values()))
        draws = np.random.default_rng(ALGORITHM['bootstrap_seed'])
        stats[f'{a}-{b}'] = {'paired_coordinates':sum(map(len,tasks.values())), 'tasks':len(v),
            'mean':float(v.mean()) if len(v) else None, 'task_means':complete,
            'ci95':np.quantile(draws.choice(v,(10000,len(v))).mean(axis=1),[.025,.975]).tolist() if len(v)>1 else None}
    prior.write(output/'RESULT.json', {'comparisons':stats, 'rows':rows, 'api_calls':0,
                                     'decisions_sha256':stamp, 'retrospective_development':True})
    print({k:{a:b for a,b in v.items() if a!='task_means'} for k,v in stats.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze','source','historical','grammar','output-root'):
        parser.add_argument('--'+field,type=Path,required=field=='freeze')
    a = parser.parse_args()
    if a.output_root:
        execute(a.freeze,a.output_root)
    else:
        if a.freeze.exists():
            raise FileExistsError(a.freeze)
        prior.write(a.freeze,prepare(a.source,a.historical,a.grammar))
