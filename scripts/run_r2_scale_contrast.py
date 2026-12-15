"""Registered historical comparison of scale-only and corrected-center mixtures."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.r2_structural_analysis import _design, _mse, calibrate_alpha, logpdf, mixture
from scripts.audit_r2_residual_offset import prediction_parts
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_r2_historical import read
from scripts.run_r2_structural_analysis import file_hash, write
from scripts.s2_frozen_recovery import restore_law


SCHEMA = 'r2-scale-contrast-development-v1'
GRID = (.25, .5, .75, 1., 1.5, 2., 4.)
ROLES = {'fit':'fit', 'calibration':'left', 'diagnosis':'diagnosis'}
CONFIG = {'grid':list(GRID), 'floor_relative':1e-6, 'alpha_cap':.5, 'roles':ROLES,
          'primary':'task-equal diagnosis log-score of corrected center minus Bank center',
          'tie_break':'first registered scale; alpha zero allowed',
          'missing':'undefined paired score makes primary unavailable', 'llm_calls':0}


def prepare(source, offsets, excluded):
    source, offsets, excluded = (Path(x).resolve() for x in (source,offsets,excluded))
    historical = read(source)
    banned = {b['task'] for b in read(excluded)['blocks']}
    proposals = {(r['task'],r['seed']):r['winner'] for r in read(offsets)}
    blocks = []
    if historical['confirmation_access_authorized'] or historical['test_ood_access_authorized']:
        raise ValueError('only development data permitted')
    for b in historical['blocks']:
        key = b['task'],b['seed']
        if b['task'] not in banned:
            ids = [set(b['data'][r]['row_ids']) for r in ('fit','left','right','diagnosis')]
            if sum(map(len,ids)) != len(set.union(*ids)):
                raise ValueError('correction fitting, calibration, selection or diagnosis roles overlap')
            blocks.append({**{k:b[k] for k in ('task','seed','bank_path','bank_sha256')},
                           'roles':{r:b['data'][r] for r in ROLES.values()},'correction':proposals[key]})
    if len(blocks)!=8 or len({b['task'] for b in blocks})!=4:
        raise ValueError('expected eight historical coordinates outside scale diagnosis')
    return {'schema':SCHEMA,'source':str(source),'offsets':str(offsets),'excluded':str(excluded),
            'hashes':[file_hash(x) for x in (source,offsets,excluded)],'blocks':blocks,
            'algorithm':CONFIG,'confirmation_access_authorized':False,
            'test_ood_access_authorized':False,'retrospective_development':True}


def choose(y, center, log_bank, scale, floor):
    candidates = []
    for multiplier in GRID:
        sigma = max(floor, float(scale*multiplier))
        candidate = logpdf(y,center,sigma)
        alpha = calibrate_alpha(log_bank,candidate,CONFIG['alpha_cap'])
        gain = float(np.mean(mixture(log_bank,candidate,alpha)-log_bank))
        candidates.append({'sigma':sigma,'alpha':alpha,'calibration_gain':gain})
    return max(candidates,key=lambda row:row['calibration_gain'])


def execute(freeze, output):
    if freeze != prepare(*(freeze[k] for k in ('source','offsets','excluded'))):
        raise ValueError('source, configuration or correction commitment differs')
    output.mkdir(exist_ok=False)
    write(output/'FREEZE.json',freeze)
    pending = []
    for b in freeze['blocks']:
        if file_hash(Path(b['bank_path'])) != b['bank_sha256']:
            raise ValueError('Bank file changed')
        law = restore_law(read(b['bank_path'])['law'])
        ids,fit = _load_role(b['roles']['fit'],DataRole.DEVELOPMENT)
        cal_ids,cal = _load_role(b['roles']['left'],DataRole.VALIDATION)
        from hypothesis_mvp.discovery.region_site_attribution import digest
        if law.fit_identity!=digest({'data':fit.fingerprint,'row_ids':ids}):
            raise ValueError('Bank fitting lineage differs')
        seen = fit.row_fingerprints | cal.row_fingerprints
        if set(ids)&set(cal_ids) or fit.row_fingerprints&cal.row_fingerprints:
            raise ValueError('calibration overlaps fit')
        p_fit,_ = prediction_parts(law,fit)
        center,logb = prediction_parts(law,cal)
        scale = np.sqrt(_mse(fit.y,p_fit))
        floor = max(float(np.std(fit.y))*CONFIG['floor_relative'],1e-12)
        correction = b['correction']
        arms = {'bank_center':choose(cal.y,center,logb,scale,floor), 'corrected_center':None}
        if correction:
            value = center + _design(correction['support'],cal.X)@correction['coefficients']
            arms['corrected_center'] = choose(cal.y,value,logb,scale,floor)
        pending.append((b,law,seen,set(ids)|set(cal_ids),arms))
    commit = output/'CALIBRATION_FROZEN.json'
    write(commit,[{'task':b['task'],'seed':b['seed'],'arms':arms} for b,_,_,_,arms in pending])
    checksum = file_hash(commit)
    groups, rows = defaultdict(list), []
    for b,law,seen,prior_ids,arms in pending:
        if file_hash(commit)!=checksum:
            raise ValueError('calibration commitment changed')
        ids,data = _load_role(b['roles']['diagnosis'],DataRole.VALIDATION)
        if seen&data.row_fingerprints or prior_ids&set(ids):
            raise ValueError('diagnosis overlaps development roles')
        center, logb = prediction_parts(law,data)
        scores,errors = {},{}
        for name,cfg in arms.items():
            scores[name] = None
            if cfg is None:
                continue
            try:
                with np.errstate(over='raise',invalid='raise',divide='raise'):
                    value = center
                    if name=='corrected_center':
                        c = b['correction']
                        value = center+_design(c['support'],data.X)@c['coefficients']
                    scores[name] = float(np.mean(mixture(logb,logpdf(data.y,value,cfg['sigma']),cfg['alpha'])-logb))
            except (ValueError,FloatingPointError,OverflowError) as error:
                errors[name] = str(error)
        a,c = scores.values()
        delta = None if a is None or c is None else c-a
        groups[b['task']].append(delta)
        rows.append({'task':b['task'],'seed':b['seed'],'scores':scores,'delta':delta,'errors':errors})
    tasks = {t:None if None in v else mean(v) for t,v in groups.items()}
    write(output/'RESULT.json',{'rows':rows,'task_means':tasks,'calibration_sha256':checksum,
                                'primary':None if None in tasks.values() else mean(tasks.values()),'llm_calls':0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','offsets','excluded','freeze','output-root'):
        parser.add_argument('--'+name,type=Path,required=name=='freeze')
    args = parser.parse_args()
    if args.output_root:
        execute(read(args.freeze),args.output_root)
    else:
        if not all((args.source,args.offsets,args.excluded)):
            parser.error('preparation requires --source, --offsets and --excluded')
        write(args.freeze,prepare(args.source,args.offsets,args.excluded))
