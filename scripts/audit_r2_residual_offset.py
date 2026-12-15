"""Replay the frozen residual slots as corrections to an immutable Bank."""
import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.r2_structural_analysis import (
    _design, _fit_design, _mse, calibrate_alpha, logpdf, mixture, validate_freeze,
)
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_r2_historical import read
from scripts.run_r2_structural_analysis import file_hash, write
from scripts.s2_frozen_recovery import restore_law


def prediction_parts(law, data):
    atoms = law.atoms(data.X)
    mean = np.column_stack([a[0] for a in atoms]) @ np.exp([a[3] for a in atoms])
    return mean, law.logpdf(data)


def select_offsets(records, datasets, law, cfg):
    fit, cal, sel = datasets
    fit_mean, _ = prediction_parts(law, fit)
    cal_mean, cal_logp = prediction_parts(law, cal)
    sel_mean, sel_logp = prediction_parts(law, sel)
    floor = max(float(np.std(fit.y)) * cfg['noise_floor_relative'], 1e-12)
    output, seen = [], set()
    for record in records:
        row = {'rank':record['rank'], 'old_status':record['status'], 'old_reason':record.get('reason'),
               'correction':record['raw_expression']}
        output.append(row)
        if record['status'] in ('export_rejected','not_evaluated_budget'):
            row.update(status='ineligible', reason=record.get('reason'))
            continue
        try:
            support = tuple(sorted(set(compile_fixed_formula_support(row['correction'],fit.X.shape[1])) | {'intercept'}))
            if support in seen:
                row.update(status='duplicate_support')
                continue
            coeff = _fit_design(_design(support,fit.X),fit.y-fit_mean)
            cal_prediction = cal_mean + _design(support,cal.X) @ coeff
            sel_prediction = sel_mean + _design(support,sel.X) @ coeff
            sigma = max(np.sqrt(_mse(cal.y,cal_prediction)), floor)
            alpha = calibrate_alpha(cal_logp,logpdf(cal.y,cal_prediction,sigma),cfg['alpha_max'])
            gain = float(np.mean(mixture(sel_logp,logpdf(sel.y,sel_prediction,sigma),alpha)-sel_logp))
            row.update(status='scored',support=list(support),coefficients=coeff.tolist(),
                       sigma=float(sigma),alpha=alpha,selection_gain=gain,
                       selection_mse=_mse(sel.y,sel_prediction))
            seen.add(support)
        except (ValueError, TypeError, SyntaxError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
            row.update(status='rejected',reason=str(error))
    scored = [r for r in output if r['status']=='scored']
    return {'slots':output,'winner':min(scored,key=lambda r:(-r['selection_gain'],r['selection_mse'],r['rank'])) if scored else None}


def execute(source, historical, output):
    start = monotonic()
    source_frozen = read(source)
    design = read(historical/'DESIGN.json')
    hashes = read(historical/'ALL_SELECTIONS_FROZEN.json')
    if (file_hash(source) != design['source_sha256'] or len(hashes) != len(source_frozen['blocks'])
            or source_frozen['confirmation_access_authorized'] or source_frozen['test_ood_access_authorized']):
        raise ValueError('frozen historical design mismatch')
    output.mkdir(exist_ok=False)
    write(output/'DESIGN.json',{'parent_design_sha256':file_hash(historical/'DESIGN.json'),
        'slots':'same residual E2E outputs and ranks; no new proposals',
        'fit':'regress y minus frozen Bank mean on correction support',
        'selection':'same calibration/selection roles and candidate mixture scoring',
        'diagnosis':'read only after all offset winners freeze', 'single_formula_topology_claim':False,'llm_calls':0})
    pending = []
    for i,(block,checksum) in enumerate(zip(source_frozen['blocks'],hashes,strict=True)):
        folder = historical/f'coordinate_{i:04d}'
        saved = folder/'SELECTIONS_FROZEN.json'
        if file_hash(saved) != checksum or file_hash(block['bank_path']) != block['bank_sha256']:
            raise ValueError('candidate or Bank artifact changed')
        frozen = read(saved)
        validate_freeze(frozen)
        law = restore_law(read(block['bank_path'])['law'])
        if law.identity != frozen['bank_id']:
            raise ValueError('Bank identity changed')
        datasets = []
        seen = set()
        for name in ('fit','calibration','selection'):
            ids,data = _load_role(block['data'][design['roles'][name]],
                                  DataRole.DEVELOPMENT if name=='fit' else DataRole.VALIDATION)
            if list(ids) != frozen['fit_role_ids'][name] or seen & data.row_fingerprints:
                raise ValueError('role lineage or isolation mismatch')
            seen.update(data.row_fingerprints)
            datasets.append(data)
        arms = select_offsets(frozen['arms']['e2e_residual']['records'],datasets,law,frozen['config'])
        pending.append((block,folder,law,seen,{'task':block['task'],'seed':block['seed'],**arms}))
    selected = output/'SELECTIONS_FROZEN.json'
    write(selected,[r[-1] for r in pending])
    checksum = file_hash(selected)
    rows = []
    for block,folder,law,seen,row in pending:
        if file_hash(selected) != checksum:
            raise ValueError('offset selection changed before diagnosis')
        _,data = _load_role(block['data'][design['roles']['diagnosis']],DataRole.VALIDATION)
        if seen & data.row_fingerprints:
            raise ValueError('diagnosis overlaps selection or fit')
        mean,logp = prediction_parts(law,data)
        baseline = read(folder/'DIAGNOSIS_AND_TOPOLOGY.json')['diagnosis']['arms']['e2e_residual']
        winner = row['winner']
        result = {'task':row['task'],'seed':row['seed'],'rank':winner['rank'] if winner else None,
                  'scored_slots':sum(r['status']=='scored' for r in row['slots']),
                  'bank_mse':_mse(data.y,mean),'flattened_mse':baseline.get('candidate_mse'),
                  'flattened_logscore_gain':baseline.get('fixed_bank_mixture_logscore_gain'),
                  'offset_mse':None,'offset_logscore_gain':None}
        if winner:
            try:
                p = mean + _design(winner['support'],data.X) @ winner['coefficients']
                gain = float(np.mean(mixture(logp,logpdf(data.y,p,winner['sigma']),winner['alpha'])-logp))
                result.update(offset_mse=_mse(data.y,p),offset_logscore_gain=gain,alpha=winner['alpha'])
            except (ValueError,FloatingPointError,OverflowError) as error:
                result['diagnosis_failure'] = str(error)
        rows.append(result)
    write(output/'RESULT.json',{'rows':rows,'selection_sha256':checksum,'llm_calls':0,
                                'elapsed_seconds':monotonic()-start})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('source','historical','output'):
        parser.add_argument('--'+field,type=Path,required=True)
    args = parser.parse_args()
    execute(args.source,args.historical,args.output)
