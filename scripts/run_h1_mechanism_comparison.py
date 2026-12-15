"""Frozen artificial H1 mechanism comparison on distinct polynomial fixtures."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from hypothesis_mvp.discovery.structural_identifiability import (
    Candidate, H1Input, H1Policy, analyze, freeze_candidate_identity, pcpi_reference_view,
)
from hypothesis_mvp.data.roles import AcquisitionCovariates, DataRole, RoleDataset, covariate_fingerprint
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.run_r2_structural_analysis import file_hash, write

CASES = {
    'same_support': ('1+x0**3','4+2*x0**3',.2,1.,True),
    'limited_domain': ('1+x0**3','1+x0',.4,.55,True),
    'separated_domain': ('1+x0**3','1+x0',.15,2.,True),
    'missing_structure': ('1+x0**3','1+x0',.12,1.2,False),
}
SEEDS = list(range(81301,81333))


def freeze():
    import hypothesis_mvp.discovery.structural_identifiability as h1
    return {'schema':'h1-polynomial-mechanism-v1','cases':CASES,'seeds':SEEDS,
            'refit_rows':96,'check_rows':64,'action_rows':81,'comparison_budget':4,
            'primary':'method-specific false separation, false merge and abstention counts',
            'oracle':'four largest absolute standardized gaps of noiseless refit projections',
            'sources':{str(Path(p).resolve()):file_hash(p) for p in (__file__,h1.__file__)},
            'scientific_query_authorized':False,'real_confirmation':False}


def run(output):
    totals, rows = {}, []
    for scenario,(left,right,sigma,span,covered) in CASES.items():
        tally = totals.setdefault(scenario,Counter())
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            f = rng.uniform(-span,span,(96,1))
            c = rng.uniform(-span,span,(64,1))
            a = np.linspace(-span,span,81)[:,None]
            power = 3 if covered else 2
            mean = lambda x: 1.+x[:,0]**power
            candidates = tuple(Candidate(f'c{i}',e,'registered_synthetic') for i,e in enumerate((left,right)))
            fit = RoleDataset(DataRole.DEVELOPMENT,f,mean(f)+rng.normal(0,sigma,len(f)))
            check = RoleDataset(DataRole.VALIDATION,c,mean(c)+rng.normal(0,sigma,len(c)))
            data = H1Input(fit,check,AcquisitionCovariates(DataRole.ACQUISITION_POOL,a,covariate_fingerprint(a)),
                tuple(f'f{i}' for i in range(len(f))),tuple(f'c{i}' for i in range(len(c))),
                tuple(f'a{i}' for i in range(len(a))),tuple(i%3 for i in range(len(f))),
                freeze_candidate_identity(candidates))
            policy = H1Policy(4,sigma,'registered synthetic Gaussian','fixed_design_known_noise')
            h1 = analyze(candidates,data,policy)
            pred = []
            for model in candidates:
                support = compile_fixed_formula_support(model.expression,1)
                beta = np.linalg.lstsq(design_matrix(f,support),mean(f),rcond=None)[0]
                pred.append(design_matrix(a,support)@beta)
            gap = float(np.linalg.norm(np.sort(np.abs(pred[0]-pred[1])/sigma)[-4:]))
            truth = 'above_resolution' if gap>1 else 'below_resolution'
            pcpi = pcpi_reference_view(candidates,data,policy,NormalInverseGammaPrior())
            by_id = {alias['candidate_id']:s['class_id'] for s in pcpi['structures'] for alias in s['aliases']}
            p, = h1['pairs']
            methods = {'point':p.get('point_estimate_action_resolution','unknown'),
                       'PCPI':'below_resolution' if by_id['c0']==by_id['c1'] else 'above_resolution',
                       'H1':p['action_budget_resolution']}
            for name,status in methods.items():
                outcome = ('correct' if status==truth else 'abstain' if status in ('unknown','unresolved')
                           else 'false_separation' if status=='above_resolution' else 'false_merge')
                tally[f'{name}_{outcome}'] += 1
            tally['oracle_above']+=truth=='above_resolution'
            tally['H1_all_rejected']+=h1['adequacy_status']=='all_tested_rejected'
            tally['H1_true_support_rejected']+=covered and h1['candidates'][0]['adequacy']['status']=='rejected'
            rows.append({'scenario':scenario,'seed':seed,'oracle_gap':gap,'classifications':methods,
                         'adequacy':[r['adequacy'] for r in h1['candidates']]})
    write(output/'RESULT.json',{'summary':totals,'rows':rows,'api_calls':0,'real_confirmation':False})
    print(totals)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',required=True,type=Path)
    p.add_argument('--output-root',type=Path)
    a=p.parse_args()
    frozen=json.loads(json.dumps(freeze()))
    if a.output_root is None:
        write(a.freeze,frozen)
    else:
        if json.loads(a.freeze.read_bytes())!=frozen:
            raise ValueError('Frozen mechanism contract changed')
        a.output_root.mkdir(exist_ok=False)
        run(a.output_root)
