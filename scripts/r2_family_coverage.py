"""Equal-slot operator coverage regression with frozen fitting and ranking roles."""
import argparse
import json
from pathlib import Path

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_s2_structural_analysis import hash_file


POWER_SLOTS = {'integer': ('2', '3', '4'), 'rational': ('1/2', '1/3', '1/4')}
COMMON = ('log({x})', 'sin({x})', 'tanh({x})')


def candidate_slots(width, arm):
    for axis in range(width):
        variable = f'x{axis}'
        for template in COMMON:
            yield 'shared', template.format(x=variable)
        for exponent in POWER_SLOTS[arm]:
            yield 'power', f'{variable}**({exponent})'


def select(fit_x, fit_y, left_x, left_y, arm):
    linear = ' + '.join(f'x{i}' for i in range(fit_x.shape[1]))
    rows = []
    for family, term in candidate_slots(fit_x.shape[1], arm):
        row = {'family':family, 'term':term}
        try:
            support = compile_fixed_formula_support(f'{linear} + {term}', fit_x.shape[1])
            matrix = design_matrix(fit_x, support)
            left = design_matrix(left_x, support)
            coefficient = np.linalg.lstsq(matrix, fit_y, rcond=None)[0]
            with np.errstate(over='raise', invalid='raise'):
                mse = float(np.mean((left @ coefficient - left_y) ** 2))
            row.update(status='scored', support=list(support), coefficients=coefficient.tolist(), left_mse=mse)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            row.update(status='rejected', reason=str(error))
        rows.append(row)
    scored = [row for row in rows if row['status']=='scored']
    return {'slots':rows, 'selected':min(scored, key=lambda r:(r['left_mse'], r['term'])) if scored else None}


def write(path, data):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'pilot', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    freeze_file = args.source/'FREEZE.json'
    freeze = json.loads(freeze_file.read_bytes())
    pilot = json.loads((args.pilot/'DESIGN.json').read_bytes())
    if hash_file(freeze_file) != pilot['source_freeze_sha256']:
        raise ValueError('pilot and source freeze do not match')
    args.output.mkdir(exist_ok=False)
    write(args.output/'DESIGN.json', {'scope':'known BPG10 coverage regression', 'power_slots':POWER_SLOTS,
                                     'common_slots':COMMON, 'source_freeze_sha256':hash_file(freeze_file),
                                     'fit':'archived 200 fitting rows; linear terms plus one slot',
                                     'selection':'minimum left MSE; rejected slots never refilled'})
    pending = []
    for i, block in enumerate(freeze['blocks']):
        if block['task'].split('/')[-1] != 'BPG10' or block['seed'] not in (4401, 4402):
            continue
        folder = args.pilot/f'block_{i:02d}'
        fit_path = folder/'E2E_FIT_INPUT.npz'
        fit_rows = json.loads((folder/'PARENT_FROZEN.json').read_bytes())['fit_row_ids']
        left_ids, left = _load_role(block['data']['left'], DataRole.VALIDATION)
        if not set(fit_rows) <= set(block['data']['fit']['row_ids']) or set(fit_rows) & set(left_ids):
            raise ValueError('fitting and ranking rows must be frozen and disjoint')
        with np.load(fit_path, allow_pickle=False) as fit:
            if len(fit['x']) != len(fit_rows):
                raise ValueError('fitting artifact differs from recorded row count')
            arms = {arm:select(fit['x'], fit['y'], left.X, left.y, arm) for arm in POWER_SLOTS}
        pending.append((block, {'seed':block['seed'], 'fit_sha256':hash_file(fit_path), 'arms':arms}))
    if len(pending) != 2:
        raise ValueError('expected both archived BPG10 coordinates')
    write(args.output/'SELECTIONS_FROZEN.json', [row for _, row in pending])
    results = []
    for block, selection in pending:
        ids, right = _load_role(block['data']['right'], DataRole.VALIDATION)
        if set(ids) & (set(block['data']['fit']['row_ids']) | set(block['data']['left']['row_ids'])):
            raise ValueError('diagnostic rows overlap with fit or ranking')
        for arm, result in selection['arms'].items():
            chosen = result['selected']
            diagnostic_mse = None
            if chosen:
                try:
                    predicted = design_matrix(right.X, chosen['support']) @ chosen['coefficients']
                    with np.errstate(over='raise', invalid='raise'):
                        diagnostic_mse = float(np.mean((predicted-right.y)**2))
                except (ValueError, FloatingPointError):
                    pass
            results.append({'seed':selection['seed'], 'arm':arm, 'slots':len(result['slots']),
                            'scored':sum(r['status']=='scored' for r in result['slots']),
                            'selected':chosen, 'right_mse':diagnostic_mse})
    write(args.output/'RESULT.json', {'rows':results,'llm_api_calls':0})


if __name__ == '__main__':
    main()
