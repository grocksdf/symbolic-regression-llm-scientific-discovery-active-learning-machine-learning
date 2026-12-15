"""Compare independent R2 residual density models on registered development roles."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.r2_predictive_correction import (
    ALPHA_CAP, ARMS, SCALE_GRID, SHIFT_GRID, StudentBank, calibrate, predict,
)
from hypothesis_mvp.discovery.r2_structural_analysis import _design, _mse
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_r2_historical import read
from scripts.run_r2_scale_contrast import SCHEMA as PRIOR_SCHEMA, prepare as prepare_prior
from scripts.run_r2_structural_analysis import file_hash, write
from scripts.s2_frozen_recovery import restore_law


SCHEMA = 'r2-predictive-correction-development-v1'
CONTRASTS = {
    'translated_minus_expanded': ['translated_residual','expanded_residual'],
    'translated_center_increment': ['translated_residual','translated_scale'],
    'expanded_center_increment': ['expanded_residual','expanded_scale'],
}
CONFIG = {
    'arms':list(ARMS), 'scale_grid':list(SCALE_GRID), 'shift_grid':list(SHIFT_GRID),
    'alpha_cap':ALPHA_CAP, 'sigma_floor_relative':1e-6,
    'expanded_sigma_anchor':'Bank mean fit RMSE',
    'translated_scale_anchor':'native Student-t scale for each Bank atom',
    'ties':'retain no-op or scale-only on ties, otherwise first registered candidate',
    'original_mixture_masses_frozen':True, 'degrees_frozen':True,
    'role_contract':{'anchor':'fit', 'calibration':'left', 'diagnosis':'diagnosis'},
    'primary':'translated_minus_expanded task-equal diagnostic mean log-score',
    'contrasts':CONTRASTS, 'missing':'undefined pair makes whole contrast unavailable',
    'llm_calls':0, 'reference_access':False, 'reporting_access':False,
}


def prepare(prior):
    path = Path(prior).resolve()
    frozen = read(path)
    if frozen.get('schema') != PRIOR_SCHEMA or frozen != prepare_prior(
            *(frozen[k] for k in ('source','offsets','excluded'))):
        raise ValueError('expected original scale contrast freeze and matching input files')
    return {'schema':SCHEMA,'prior':str(path),'prior_sha256':file_hash(path),'blocks':frozen['blocks'],
            'algorithm':CONFIG,'confirmation_access_authorized':False,
            'test_ood_access_authorized':False,'retrospective_development':True}


def atoms_for(law, data):
    atoms = StudentBank.from_atoms(law.atoms(data.X))
    reference = law.logpdf(data)
    reconstructed = atoms.density(data.y,np.zeros(len(data.y)),scale_multiplier=1.)
    if not np.allclose(reconstructed,reference,rtol=1e-10,atol=1e-10):
        raise ValueError('Student-t atoms fail frozen Bank density equivalence check')
    return atoms


def correction_for(block, data):
    item = block['correction']
    if item is None:
        return None
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        return _design(item['support'],data.X) @ item['coefficients']


def execute(freeze, output):
    if freeze != prepare(freeze['prior']):
        raise ValueError('predictive correction registration differs from frozen inputs')
    output.mkdir(exist_ok=False)
    write(output/'FREEZE.json',freeze)
    pending = []
    for b in freeze['blocks']:
        if file_hash(Path(b['bank_path'])) != b['bank_sha256']:
            raise ValueError('Bank file changed')
        law = restore_law(read(b['bank_path'])['law'])
        fit_ids,fit = _load_role(b['roles']['fit'],DataRole.DEVELOPMENT)
        cal_ids,cal = _load_role(b['roles']['left'],DataRole.VALIDATION)
        if law.fit_identity != digest({'data':fit.fingerprint,'row_ids':fit_ids}):
            raise ValueError('Bank fitting lineage differs')
        if set(fit_ids)&set(cal_ids) or fit.row_fingerprints&cal.row_fingerprints:
            raise ValueError('calibration overlaps fitting')
        anchor = np.sqrt(_mse(fit.y,atoms_for(law,fit).mean()))
        floor = max(float(np.std(fit.y))*CONFIG['sigma_floor_relative'],1e-12)
        try:
            correction = correction_for(b,cal)
            correction_error = None if correction is not None else 'no frozen residual candidate'
        except (ValueError,FloatingPointError,OverflowError) as error:
            correction, correction_error = None, str(error)
        arms = calibrate(atoms_for(law,cal),cal.y,correction,sigma_anchor=anchor,sigma_floor=floor)
        record = {'task':b['task'],'seed':b['seed'],'bank_identity':law.identity,'arms':arms,
                  'correction_available':b['correction'] is not None,
                  'correction_calibration_error':correction_error,
                  'correction_identity':digest(b['correction']),
                  'sigma_anchor':float(anchor),'sigma_floor':floor}
        pending.append((b,law,set(fit_ids)|set(cal_ids),fit.row_fingerprints|cal.row_fingerprints,record))

    commit = output/'CALIBRATION_FROZEN.json'
    write(commit,[r[-1] for r in pending])
    checksum = file_hash(commit)
    rows = []
    for b,law,previous_ids,previous_rows,record in pending:
        if file_hash(commit) != checksum:
            raise ValueError('calibration commitment changed')
        ids,diagnosis = _load_role(b['roles']['diagnosis'],DataRole.VALIDATION)
        if previous_ids & set(ids) or previous_rows & diagnosis.row_fingerprints:
            raise ValueError('diagnosis overlaps fitting or calibration')
        bank = atoms_for(law,diagnosis)
        original = law.logpdf(diagnosis)
        try:
            correction = correction_for(b,diagnosis)
        except (ValueError,FloatingPointError,OverflowError) as error:
            correction, correction_error = None, str(error)
        metrics = {}
        for name, params in record['arms'].items():
            if params is None:
                metrics[name] = {'logscore_gain':None,'mse':None,'error':record['correction_calibration_error']}
                continue
            # Calibration can select an exact no-op. It then does not depend
            # on whether the correction is defined on this evaluation domain.
            uses_correction = (name=='translated_residual' and params['beta']!=0
                               or name=='expanded_residual' and params['alpha']!=0)
            if uses_correction and correction is None:
                metrics[name] = {'logscore_gain':None,'mse':None,'error':correction_error}
                continue
            try:
                pred, density = predict(bank,diagnosis.y,correction if uses_correction else np.zeros(len(ids)),
                                        name,params)
                metrics[name] = {'logscore_gain':float(np.mean(density-original)),
                                 'mse':_mse(diagnosis.y,pred),'error':None}
            except (ValueError,FloatingPointError,OverflowError) as error:
                metrics[name] = {'logscore_gain':None,'mse':None,'error':str(error)}
        rows.append({'task':b['task'],'seed':b['seed'],'arms':metrics})
    contrasts = {}
    for name,(candidate,reference) in CONTRASTS.items():
        task_values = defaultdict(list)
        for row in rows:
            a,b = (row['arms'][key]['logscore_gain'] for key in (candidate,reference))
            delta = None if a is None or b is None else a-b
            row.setdefault('contrasts',{})[name] = delta
            task_values[row['task']].append(delta)
        tasks = {k:None if None in v else mean(v) for k,v in task_values.items()}
        contrasts[name] = {'task_means':tasks, 'task_equal_mean':
                           None if None in tasks.values() else mean(tasks.values()),
                           'matched_coordinates':sum(r['contrasts'][name] is not None for r in rows)}
    write(output/'RESULT.json',{
        'rows':rows,'contrasts':contrasts,'calibration_sha256':checksum,
        'primary':contrasts['translated_minus_expanded']['task_equal_mean'],'llm_calls':0,
        'claim_boundary':'historical development predictive comparison; no symbolic recovery or independent confirmation',
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',type=Path)
    parser.add_argument('--freeze',type=Path,required=True)
    parser.add_argument('--output-root',type=Path)
    args = parser.parse_args()
    if args.prepare and args.output_root is None:
        write(args.freeze,prepare(args.prepare))
    elif args.prepare is None and args.output_root:
        execute(read(args.freeze),args.output_root)
    else:
        parser.error('choose preparation or execution')
