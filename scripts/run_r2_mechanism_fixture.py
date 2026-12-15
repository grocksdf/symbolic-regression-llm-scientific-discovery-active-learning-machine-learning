"""Offline controlled near-confounding fixture for Grammar and RESTART-style E2E."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.run_s2_structural_analysis import (
    CANDIDATE_LIMIT, POLICY, DiscoveryConfig, EquationRuntime,
    grammar_candidate, hash_file, rank_candidates, run_e2e,
)


PARENT = 'x0'
SEED = 216
CHECKSUM = '169569a0648ae1a4f1ac2bbb376fa5ebb70ebce4bfcf23d6666323596990ff91'


def mechanism(x, power):
    z = x[:, 0]
    return z + (z - 1) ** power


def write(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'e2e-python', 'e2e-source', 'sympytorch-source', 'mainline', 'checkpoint'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.sha256 = CHECKSUM
    if hash_file(args.checkpoint) != CHECKSUM:
        raise ValueError('unexpected E2E checkpoint')
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    fit = np.linspace(.85, 1.15, 96)[:, None]
    left = np.linspace(.851, 1.149, 95)[:, None]
    probe = np.array([.1, .2, .3, 1.7, 1.8, 1.9])[:, None]
    noise = .04
    # Identical pre-generated noise in corresponding comparisons across worlds.
    fit_noise, left_noise = (rng.normal(0, noise, len(x)) for x in (fit, left))
    separation = mechanism(probe, 2) - mechanism(probe, 3)
    write(args.output/'DESIGN.json', {
        'scope':'synthetic correctness diagnostic', 'seed':SEED, 'parent':PARENT,
        'fit_x':fit[:, 0].tolist(), 'left_x':left[:, 0].tolist(), 'probe_x':probe[:, 0].tolist(),
        'noise_sigma':noise, 'mechanisms':['x0+(x0-1)**2', 'x0+(x0-1)**3'],
        'checkpoint_sha256':CHECKSUM, 'e2e_rank_limit':CANDIDATE_LIMIT,
        'selection':'least MSE on noisy left within each solver; probe rows excluded',
        'probe_rule':'nearest reference prediction vector, ties unresolved; report both MSEs',
        'note':'Grammar exports one selected program, E2E up to ten ranked slots. Selection rows and criterion are shared.',
        'llm_calls':0,
    })
    eq = EquationRuntime(1, refit_policy=POLICY)
    config = DiscoveryConfig(refit_policy=POLICY)
    winners = {}
    for power in (2, 3):
        folder = args.output/f'power_{power}'
        folder.mkdir()
        y_fit, y_left = mechanism(fit, power) + fit_noise, mechanism(left, power) + left_noise
        grammar = grammar_candidate(eq, config, PARENT, fit, y_fit, validate_composed=True)
        write(folder/'GRAMMAR.json', grammar)
        e2e = run_e2e(args, folder, PARENT, fit, y_fit, SEED)
        candidates = [{'origin':'e2e', 'rank':r['rank'], 'expression':r['composed_expression']}
                      for r in e2e['ranked_candidates'][:CANDIDATE_LIMIT] if r['status']=='verified']
        grammar_pool = [{'origin':'grammar', 'expression':grammar['composed_expression']}] if grammar['composed_expression'] else []
        pools = {'parent':[{'origin':'parent', 'expression':PARENT}], 'grammar':grammar_pool, 'e2e':candidates}
        winners[power] = {name:rank_candidates(eq, pool, left, y_left) for name, pool in pools.items()}
    write(args.output/'ALL_SELECTIONS_FROZEN.json', winners)
    rows = []
    for power, methods in winners.items():
        for name, selection in methods.items():
            candidate = selection['selected']
            row = {'world':power, 'method':name, 'selected':candidate, 'nearest_world':None}
            if candidate is not None:
                try:
                    prediction = eq.predict(candidate['expression'], probe)
                    errors = {p:float(np.mean((prediction - mechanism(probe, p)) ** 2)) for p in (2, 3)}
                    if not np.isfinite(list(errors.values())).all():
                        raise ValueError('nonfinite probe error')
                except (ValueError, FloatingPointError, OverflowError) as error:
                    row.update(probe_rejection=str(error))
                else:
                    row.update(probe_predictions=prediction.tolist(), probe_mse=errors,
                               nearest_world=None if errors[2]==errors[3] else min(errors, key=errors.get))
            rows.append(row)
    write(args.output/'RESULT.json', {
        'fit_world_rmse_gap':float(np.sqrt(np.mean((mechanism(fit, 2) - mechanism(fit, 3)) ** 2))),
        'probe_world_rmse_gap':float(np.sqrt(np.mean(separation ** 2))),
        'noise_sigma':noise, 'rows':rows, 'llm_calls':0,
    })


if __name__ == '__main__':
    main()
