"""Forensic scan of frozen E2E trees and recorded Grammar traces."""
from collections import Counter
import json
from pathlib import Path

import sympy as sp

from hypothesis_mvp.discovery.formula_recovery import FormulaNotEvaluable, _parse
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.run_formula_discovery_evaluation_matrix import read_truth
from scripts.run_s2_structural_analysis import hash_file


def read(path):
    return json.loads(path.read_bytes())


def cube_root_of_x1(expression, symbols):
    """Recognize direct positive-domain powers and exp(log(x1)/3)."""
    term, _ = _parse(expression, symbols, truth=False, max_ast_nodes=512)
    x = sp.Symbol('x1')
    for node in sp.preorder_traversal(term):
        if node.is_Pow and node.base == x and node.exp.is_Rational and abs(node.exp - sp.Rational(1, 3)) <= sp.Rational(1,1000000):
            return True
        if node.func is sp.exp:
            coefficient, operand = node.args[0].as_coeff_Mul()
            if operand == sp.log(x) and abs(coefficient - sp.Rational(1, 3)) <= sp.Rational(1,1000000):
                return True
    return False


def audit(source, run, grammar_replay, output):
    freeze_path = source/'FREEZE.json'
    freeze = read(freeze_path)
    rows = []
    for base in run:
        design = read(base/'DESIGN.json')
        if design['source_freeze_sha256'] != hash_file(freeze_path):
            raise ValueError('archive does not match data freeze')
        selection_hashes = read(base/'ALL_SELECTIONS_FROZEN.json')
        for name, checksum in selection_hashes.items():
            block = freeze['blocks'][int(name.split('_')[1])]
            truth = read_truth(block['truth'])
            symbols = tuple(truth['input_symbols'])
            selection = base/name/'SELECTION_FROZEN.json'
            if hash_file(selection) != checksum:
                raise ValueError('selection commitment mismatch')
            analysis = read(base/name/'E2E_TREES.json')['cases']['analysis']
            grammar_source = base/name/'GRAMMAR.json'
            if base.name.endswith('pilot_20261122'):
                grammar_source = grammar_replay/name/'GRAMMAR.json'
            grammar = read(grammar_source)
            beam = {item if isinstance(item, str) else item['expression']
                    for step in grammar['search_trace'] for item in step.get('beam', ())}
            selected = read(selection)['e2e']
            selected_rank = selected['selected']['rank'] if selected['selected'] else None
            ranked = {item['rank']:item for item in selected['scores']}
            is_bpg10 = block['task'].endswith('/BPG10')

            def inspect(expression):
                if expression is None:
                    return {'topology':None, 'bpg10_direct_root':None}
                topology = assess_symbolic(expression, truth['expression'], symbols,
                    parameter_bindings=truth.get('parameter_bindings'))['topology_match']
                try:
                    root_hit = cube_root_of_x1(expression, symbols) if is_bpg10 else None
                except FormulaNotEvaluable:
                    root_hit = None
                return {'topology':topology, 'bpg10_direct_root':root_hit}

            trees = [{'rank':tree['rank'], 'status':tree['status'], 'reason':tree.get('reason'),
                      'in_prefix':tree['rank'] <= design['candidate_limit'],
                      'ranking_mse':ranked.get(tree['rank'], {}).get('selection_mse'),
                      'selected':tree['rank']==selected_rank,
                      **inspect(tree['composed_expression'])} for tree in analysis['ranked_candidates']]
            rows.append({'task':block['task'], 'seed':block['seed'], 'trees':trees,
                         'tree_rejections':dict(Counter(tree['reason'] for tree in trees if tree['reason'])),
                         'grammar_inventory':grammar['grammar_summary'],
                         'distinct_recorded_grammar_beam_terms':len(beam),
                         'grammar_beam_direct_root_hits':sorted(
                             expression for expression in beam
                             if is_bpg10 and cube_root_of_x1(expression, (*symbols, 'y_hat'))),
                         'grammar_selected':inspect(grammar.get('composed_expression')),
                         'grammar_trace_is_exhaustive':False})
    support = compile_fixed_formula_support('x1 + x1**(1/3)', 2)
    with output.open('x', encoding='utf-8') as handle:
        json.dump({'positive_domain_bpg10_root_proxy_compiles':bool(support),
                   'bpg10_root_match_scope':'direct x1 power or exp(log(x1)/3), exponent tolerance 1e-6',
                   'llm_calls':0, 'rows':rows}, handle, indent=2)
