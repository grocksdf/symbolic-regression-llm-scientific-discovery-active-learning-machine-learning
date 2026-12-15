"""Compare structure-analysis backends on previously opened development coordinates."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from types import SimpleNamespace

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.contracts import DiscoveryConfig
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.discovery.exploration_runtime import ExplorationRuntime
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.formula_discovery_evaluator import assess_symbolic, numeric_fidelity
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_formula_discovery_evaluation_matrix import read_truth
from scripts.run_regional_structural_matrix import write
from scripts.s2_frozen_recovery import restore_law


BACKENDS = ('grammar', 'grammar_composed', 'e2e', 'hybrid', 'hybrid_composed')
COHORTS = {
    'population': ('bio_pop_growth/BPG10', 'bio_pop_growth/BPG18'),
    'transformed': ('lsr_transform/III.17.37_1_0', 'lsr_transform/II.36.38_4_0'),
}
MAX_INPUT_ROWS = 200
CANDIDATE_LIMIT = 10
POLICY = 'pcpi-expanded-fixed-inner-v1'


def hash_file(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def score(eq, expression, x, y):
    try:
        compile_fixed_formula_support(expression, x.shape[1])
        prediction = eq.predict(expression, x)
        if prediction.shape != y.shape or not np.all(np.isfinite(prediction)):
            raise ValueError('nonfinite or misaligned prediction')
        with np.errstate(over='raise', invalid='raise'):
            return float(np.mean((prediction-y)**2)), None
    except (ValueError, SyntaxError, FloatingPointError, OverflowError) as error:
        return None, str(error)


def rank_candidates(eq, candidates, x, y):
    ranked = []
    for candidate in candidates:
        mse, reason = score(eq, candidate['expression'], x, y)
        ranked.append({**candidate, 'selection_mse':mse, 'selection_rejection':reason})
    valid = [candidate for candidate in ranked if candidate['selection_mse'] is not None]
    winner = min(valid, key=lambda row:(row['selection_mse'], row['expression'])) if valid else None
    return {'scores':ranked, 'selected':winner}


class ComposedGrammar(ExplorationRuntime):
    """Check derived terms in the original feature space after parent substitution."""

    def __init__(self, runtime, config, parent):
        super().__init__(runtime, config)
        self.parent = parent

    def _admissible_grammar_expression(self, expression, n_features):
        if re.search(r'\by_hat\b', expression):
            try:
                expression = self.runtime.materialize_exploration(expression, self.parent)
            except (ValueError, SyntaxError, OverflowError, RecursionError):
                return False
        return super()._admissible_grammar_expression(expression, n_features)


def grammar_candidate(eq, config, parent, x, y, *, validate_composed=False):
    started = time.perf_counter()
    dag = eq.dag(parent)
    metrics = SimpleNamespace(val_nmse=1., val_p99=1., val_strict=1., as_dict=lambda: {})
    # The runtime compares to its cross-fold refitted parent. The metrics fields
    # are diagnostic-only here and never read from a ranking or evaluation split.
    runtime = ComposedGrammar(eq, config, dag) if validate_composed else ExplorationRuntime(eq, config)
    program = runtime.solve(x, y, eq.predict(parent, x), dag, metrics)
    audit = program.as_audit_dict()
    audit['validation_order'] = 'after_parent_substitution' if validate_composed else 'legacy'
    try:
        audit['composed_expression'] = eq.materialize_exploration(program.expression, dag)
    except (ValueError, SyntaxError) as error:
        audit.update(composed_expression=None, export_rejection=str(error))
    audit['elapsed_seconds'] = time.perf_counter()-started
    return audit


def run_e2e(args, folder, parent, x, y, seed):
    fit_input = folder/'E2E_FIT_INPUT.npz'
    output = folder/'E2E_TREES.json'
    np.savez(fit_input, x=x, y=y, parent=np.asarray(parent))
    env = {**os.environ, 'PYTHONPATH':os.pathsep.join(
        [str(args.e2e_source), str(args.sympytorch_source), str(args.mainline)])}
    cmd = [str(args.e2e_python), '-B', '-m', 'scripts.e2e_analysis_adapter',
           '--checkpoint', str(args.checkpoint), '--sha256', args.sha256, '--device', 'cpu',
           '--fit-input', str(fit_input), '--seed', str(seed), '--all-trees', '--output', str(output)]
    started = time.perf_counter()
    with (folder/'E2E_WORKER_LOG.txt').open('xb') as log:
        subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], env=env,
                       check=True, timeout=300, stdout=log, stderr=subprocess.STDOUT)
    report = json.loads(output.read_bytes())
    return {**report['cases']['analysis'], 'process_seconds':time.perf_counter()-started,
            'checkpoint_sha256':report['checkpoint_sha256'], 'packages':report['packages']}


def run(args):
    source = args.source
    if not (source/'ALL_GENERATIONS_AND_TOP1_FROZEN.json').is_file() or not (source/'RESULT.json').is_file():
        raise ValueError('completed historical development source required')
    source_freeze = source/'FREEZE.json'
    frozen = json.loads(source_freeze.read_bytes())
    known = COHORTS[args.cohort]
    coordinates = [(index, block) for index, block in enumerate(frozen['blocks'])
                   if block['task'] in known and block['seed'] in (4401, 4402)]
    if {(b['task'], b['seed']) for _, b in coordinates} != {(task, seed) for task in known for seed in (4401, 4402)} or len(coordinates) != 4:
        raise ValueError('expected all four historical pilot coordinates')
    config = DiscoveryConfig(refit_policy=POLICY)
    use_grammar = args.backend != 'e2e'
    grammar_arm = 'grammar_composed' if args.backend in ('grammar_composed', 'hybrid_composed') else 'grammar'
    use_e2e = args.backend in ('e2e', 'hybrid', 'hybrid_composed')
    if use_e2e and hash_file(args.checkpoint) != args.sha256.lower():
        raise ValueError('E2E checkpoint hash differs from requested identity')
    worker_sources = {}
    if use_e2e:
        for name, path in [('e2e', args.e2e_source), ('sympytorch', args.sympytorch_source)]:
            worker_sources[name] = subprocess.check_output(
                ['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output/'DESIGN.json', {
        'scope':'retrospective_development_pilot', 'source_freeze_sha256':hash_file(source_freeze),
        'backend':args.backend,'cohort':args.cohort,'coordinate_ids':[(b['task'], b['seed']) for _, b in coordinates],
        'roles':{'solver':'fit','ranking':'left','diagnostic_evaluation':'right'},
        'candidate_limit':CANDIDATE_LIMIT, 'input_row_limit':MAX_INPUT_ROWS,
        'parent_rule':'lowest raw engine expression MSE on shared fit subsample; expression tie break',
        'ranking_rule':'same bounded compiler and raw formula MSE; expression tie break',
        'selection_rule':'at most one grammar result, first ten E2E ranks, hybrid one grammar plus first nine E2E',
        'grammar_config':asdict(config), 'worker_source_commits':worker_sources,
        'checkpoint_sha256':args.sha256 if use_e2e else None, 'llm_calls':0,
        'reporting_accessed':False, 'bank_admission_performed':False})
    pending = []
    for index, block in coordinates:
        folder = args.output/f'block_{index:02d}'
        folder.mkdir()
        fit_ids, fit = _load_role(block['data']['fit'], DataRole.DEVELOPMENT)
        left_ids, left = _load_role(block['data']['left'], DataRole.VALIDATION)
        if set(fit_ids) & set(left_ids) or fit.row_fingerprints & left.row_fingerprints:
            raise ValueError('fitting and ranking roles overlap')
        spec = source/f'block_{index:02d}'/'E0_FROZEN.json'
        law = restore_law(json.loads(spec.read_bytes())['law'])
        if law.fit_identity != digest({'data':fit.fingerprint,'row_ids':tuple(fit_ids)}):
            raise ValueError('parent provenance differs from the declared fit role')
        eq = EquationRuntime(fit.X.shape[1], refit_policy=POLICY)
        seed = block['seed']
        subset = np.sort(np.random.default_rng(seed).choice(len(fit.X), min(len(fit.X), MAX_INPUT_ROWS), replace=False))
        x, y = fit.X[subset], fit.y[subset]
        options = [{'origin':row['source'], 'expression':row['expression']} for row in law.rows
                   if row['source'].startswith('engine:')]
        parent_record = rank_candidates(eq, options, x, y)
        if parent_record['selected'] is None:
            raise ValueError('no valid frozen engine parent on fitting sample')
        parent = parent_record['selected']['expression']
        write(folder/'PARENT_FROZEN.json', {'parent':parent_record, 'source_sha256':hash_file(spec),
                                        'fit_row_ids':[fit_ids[i] for i in subset]})
        grammar, e2e = [], []
        if use_grammar:
            audit = grammar_candidate(eq, config, parent, x, y,
                                      validate_composed=grammar_arm == 'grammar_composed')
            write(folder/'GRAMMAR.json', audit)
            if audit['composed_expression'] is not None:
                grammar = [{'origin':grammar_arm,'expression':audit['composed_expression']}]
        if use_e2e:
            audit = run_e2e(args, folder, parent, x, y, seed)
            if audit['sample_indices'] != list(range(len(x))):
                raise ValueError('E2E fitting rows differ from Grammar')
            e2e = [{'origin':'e2e','rank':row['rank'],'expression':row['composed_expression']}
                   for row in audit['ranked_candidates'][:CANDIDATE_LIMIT] if row['status']=='verified']
            write(folder/'E2E_COST.json', {'process_seconds':audit['process_seconds'],
                                          'analysis_seconds':audit['elapsed_seconds'],
                                          'trees_audited':len(audit['ranked_candidates'])})
        pools = {}
        if use_grammar:
            pools[grammar_arm] = grammar
        if use_e2e:
            pools['e2e'] = e2e
        if args.backend in ('hybrid', 'hybrid_composed'):
            # A fixed slot allocation preserves failures rather than refilling
            # with a later rank after inspecting candidate outcomes.
            pools[args.backend] = grammar + [row for row in e2e if row['rank'] < CANDIDATE_LIMIT]
        selections = {arm:rank_candidates(eq, pool, left.X, left.y) for arm, pool in pools.items()}
        path = folder/'SELECTION_FROZEN.json'
        write(path, selections)
        pending.append((block, path, hash_file(path), fit, fit_ids, left, left_ids, parent))
    write(args.output/'ALL_SELECTIONS_FROZEN.json', {p.parent.name:h for _,p,h,*_ in pending})
    rows = []
    for block, path, checksum, fit, fit_ids, left, left_ids, parent in pending:
        if hash_file(path) != checksum:
            raise ValueError('frozen selection changed')
        right_ids, right = _load_role(block['data']['right'], DataRole.VALIDATION)
        if (set(right_ids) & (set(fit_ids) | set(left_ids))
                or right.row_fingerprints & (fit.row_fingerprints | left.row_fingerprints)):
            raise ValueError('diagnostic evaluation overlaps fitting or ranking')
        truth = read_truth(block['truth'])
        eq = EquationRuntime(right.X.shape[1], refit_policy=POLICY)
        baseline_mse, baseline_error = score(eq, parent, right.X, right.y)
        for arm, selection in json.loads(path.read_bytes()).items():
            audit = []
            for candidate in selection['scores']:
                expression = candidate['expression']
                mse, reason = score(eq, expression, right.X, right.y)
                symbolic = assess_symbolic(expression, truth['expression'], tuple(truth['input_symbols']),
                                           parameter_bindings=truth.get('parameter_bindings'))
                numeric = (numeric_fidelity(eq.predict(expression, right.X), right.y)
                           if mse is not None else {'all_point_accuracy':0})
                topology = symbolic.get('topology_match')
                joint = False if numeric['all_point_accuracy']==0 or topology is False else topology
                audit.append({**candidate, 'diagnostic_mse':mse, 'diagnostic_rejection':reason,
                              'topology_match':topology, 'canonical_exact':symbolic.get('canonical_exact'),
                              'all_point_accuracy':numeric['all_point_accuracy'], 'joint':joint})
            chosen = next((item for item in audit if all(item[k] == v for k,v in selection['selected'].items())),
                          None) if selection['selected'] is not None else None
            rows.append({'task':block['task'],'seed':block['seed'],'backend':arm,
                         'parent_diagnostic_mse':baseline_mse,'parent_diagnostic_rejection':baseline_error,
                         'selected':chosen,'candidate_diagnostics':audit})
    result = {'rows':rows, 'coordinate_count':len(pending), 'llm_calls':0,
              'reporting_accessed':False,'independent_confirmation':False}
    write(args.output/'RESULT.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=BACKENDS, default='hybrid_composed',
                        help='structure-analysis backend (default: hybrid_composed)')
    parser.add_argument('--cohort', choices=COHORTS, default='population')
    for name in ('source','output','mainline','e2e-python','e2e-source','sympytorch-source','checkpoint'):
        parser.add_argument('--'+name, type=lambda value:Path(value).resolve())
    parser.add_argument('--sha256')
    args = parser.parse_args()
    required = ['source','output']
    if args.backend in ('e2e', 'hybrid', 'hybrid_composed'):
        required += ['mainline','e2e_python','e2e_source','sympytorch_source','checkpoint','sha256']
    if any(getattr(args, name) is None for name in required):
        parser.error('missing source, output or E2E runtime configuration')
    result = run(args)
    print(f"Completed {result['coordinate_count']} development coordinates. Results: {args.output/'RESULT.json'}")


if __name__ == '__main__':
    main()
