"""Replay frozen E2E winners as executable, falsifiable development hypotheses."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_s2_structural_analysis import POLICY, hash_file, score


def read(path):
    return json.loads(path.read_bytes())


def prepare(source, freeze, run):
    design = read(run/'DESIGN.json')
    if design['source_freeze_sha256'] != hash_file(source/'FREEZE.json'):
        raise ValueError('historical split freeze differs')
    selections = read(run/'ALL_SELECTIONS_FROZEN.json')
    rows = []
    for folder_name, checksum in sorted(selections.items()):
        folder = run/folder_name
        block = freeze['blocks'][int(folder_name.split('_')[1])]
        if [block['task'], block['seed']] not in design['coordinate_ids']:
            raise ValueError('coordinate is outside the source design')
        selection_file = folder/'SELECTION_FROZEN.json'
        if hash_file(selection_file) != checksum:
            raise ValueError('historical selection file differs from freeze')
        parent_record = read(folder/'PARENT_FROZEN.json')
        if parent_record['source_sha256'] != hash_file(source/folder_name/'E0_FROZEN.json'):
            raise ValueError('historical parent source differs')
        parent = parent_record['parent']['selected']['expression']
        chosen = read(selection_file)['e2e']['selected']
        tree_audit = read(folder/'E2E_TREES.json')
        if tree_audit['checkpoint_sha256'].lower() != design['checkpoint_sha256'].lower():
            raise ValueError('historical worker checkpoint differs from design')
        all_trees = tree_audit['cases']['analysis']['ranked_candidates']
        row = {'task':block['task'], 'seed':block['seed'], 'parent':parent,
               'audited_trees':len(all_trees), 'verified_trees':sum(t['status']=='verified' for t in all_trees),
               'selection_sha256':checksum, 'rank':None, 'left_pass':False}
        if chosen is not None:
            tree, = [t for t in all_trees if t['rank'] == chosen['rank']]
            if tree['status'] != 'verified' or tree['composed_expression'] != chosen['expression']:
                raise ValueError('candidate does not match verified E2E tree')
            fit_ids = set(block['data']['fit']['row_ids'])
            left_ids, left = _load_role(block['data']['left'], DataRole.VALIDATION)
            if not set(parent_record['fit_row_ids']) <= fit_ids or fit_ids & set(left_ids):
                raise ValueError('invalid fitting/ranking row lineage')
            eq = EquationRuntime(left.X.shape[1], refit_policy=POLICY)
            candidate_mse, candidate_error = score(eq, chosen['expression'], left.X, left.y)
            parent_mse, parent_error = score(eq, parent, left.X, left.y)
            if candidate_mse is None or not np.isclose(candidate_mse, chosen['selection_mse'], rtol=1e-10, atol=0):
                raise ValueError('chosen expression did not replay against the frozen split')
            names = {node.id for node in ast.walk(ast.parse(tree['correction_expression'], mode='eval'))
                     if isinstance(node, ast.Name)}
            row.update(rank=tree['rank'], correction_expression=tree['correction_expression'],
                       executable_expression=chosen['expression'], uses_parent_prediction='y_hat' in names,
                       parent_left_mse=parent_mse, candidate_left_mse=candidate_mse,
                       parent_left_error=parent_error, candidate_left_error=candidate_error,
                       left_pass=parent_mse is not None and candidate_mse < parent_mse)
        rows.append(row)
    return rows


def report(run, rows):
    archived = {(r['task'], r['seed']):r for r in read(run/'RESULT.json')['rows'] if r['backend']=='e2e'}
    for row in rows:
        historical = archived[row['task'], row['seed']]
        candidate = historical['selected']
        if candidate and (candidate['rank'] != row['rank']
                          or candidate['expression'] != row['executable_expression']):
            raise ValueError('diagnostic outcome does not match frozen candidate')
        base = historical['parent_diagnostic_mse']
        value = None if candidate is None else candidate['diagnostic_mse']
        row.update(parent_right_mse=base, candidate_right_mse=value,
                   right_pass=base is not None and value is not None and value < base,
                   archived_topology_match=None if candidate is None else candidate['topology_match'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze = read(args.source/'FREEZE.json')
    groups = [(run, prepare(args.source, freeze, run)) for run in args.runs]
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/'LEFT_HYPOTHESES_FROZEN.json').open('x', encoding='utf-8') as handle:
        json.dump([row for _, rows in groups for row in rows], handle, indent=2, allow_nan=False)
    for run, rows in groups:
        report(run, rows)
    all_rows = [row for _, rows in groups for row in rows]
    with (args.output/'RESULT.json').open('x', encoding='utf-8') as handle:
        json.dump({'scope':'historical development replay', 'llm_calls':0,
                   'left_rule':'same frozen E2E winner has strictly lower MSE than frozen parent',
                   'right_falsifier':'candidate fails if archived diagnostic MSE does not decrease',
                   'rows':all_rows}, handle, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
