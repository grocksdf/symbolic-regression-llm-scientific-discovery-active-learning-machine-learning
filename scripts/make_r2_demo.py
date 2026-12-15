"""Generate a small SYNTHETIC smoke matrix. Never label it benchmark evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def create(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=False);coords=[]
    for task in ('synthetic_square','synthetic_cube_root'):
        for seed in (4401,4402):
            rng=np.random.default_rng(seed);x=np.sort(rng.uniform(.2,5.,200));p=x.copy()
            y=x+(x*x if task.endswith('square') else x**(1/3));logp=-.5*(y-p)**2-.5*np.log(2*np.pi)
            mask=np.arange(len(x))%4!=0;coord={'id':f'{task}/{seed}','task':task,'seed':seed,'bank_id':f'synthetic/{task}/{seed}','bank_expression':'x0','parent_expression':'x0'}
            for role,m in [('fit',mask),('diagnosis',~mask)]:
                file=root/f'{task}_{seed}_{role}.npz'
                np.savez(file,X=x[m,None],y=y[m],bank_prediction=p[m],parent_prediction=p[m],bank_logpdf=logp[m],sample_ids=np.array([f'{task}:{seed}:{i}' for i in np.flatnonzero(m)]))
                coord[role]={'path':file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
            coords.append(coord)
    m={'data_provenance':'frozen_development_only','bank_prediction_provenance':'synthetic known frozen predictor; no learned Bank, no scientific benchmark',
       'comparison_baseline':'legacy_parent','arms':['legacy_parent','grammar_integer','grammar_fractional','grammar_mixed','grammar_direct','grammar_parent','grammar_residual'],
       'coordinates':coords,'config':{'proposal_cap':32,'grammar_attempt_cap':192,'top_k':4}}
    path=root/'MATRIX.json';path.write_text(json.dumps(m,indent=2),encoding='utf8');return path

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();print(create(a.output))
