"""Synthetic correctness/demo matrix only, deliberately not benchmark evidence."""
from pathlib import Path
import argparse,json
import numpy as np
if __package__:
    from .run_r2_structural_analysis import file_hash, write
else:
    from run_r2_structural_analysis import file_hash, write
from hypothesis_mvp.discovery.r2_structural_analysis import logpdf


def make_demo(output):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);coords=[]
    # Both simple grammar-contained truths and a noisy, conflicting regime.
    for task in ('square','cube_root','regional_tradeoff'):
        for seed in (4401,4402):
            rng=np.random.default_rng(seed);folder=out/f'{task}_{seed}';folder.mkdir()
            c={'id':f'{task}/{seed}','task':task,'seed':seed,'bank_id':f'demo:{task}:{seed}','parent_expression':'x0','bank_expression':'x0'}
            for role,n in [('fit',180),('calibration',60),('selection',60),('diagnosis',80)]:
                X=rng.uniform(.3,4.,(n,1));x=X[:,0];p=x.copy()
                if task=='square':y=x+x*x;sigma=4.
                elif task=='cube_root':y=x+x**(1/3);sigma=1.5
                else:
                    # Deliberately non-single-family and noisy. Model adequacy not truth recovery.
                    y=x+np.where(x<2.2,1.5*np.sin(2*x),.35*x**2)+rng.normal(0,.08,n);sigma=.35
                lp=logpdf(y,p,sigma)
                path=folder/f'{role}.npz';np.savez(path,X=X,y=y,bank_prediction=p,parent_prediction=p,bank_logpdf=lp,sample_ids=np.asarray([f'{task}:{seed}:{role}:{i}' for i in range(n)]))
                c[role]={'path':str(path.relative_to(out)),'sha256':file_hash(path)}
            coords.append(c)
    spec={'description':'six synthetic coordinates; not historical or independent confirmation','data_provenance':'frozen_development_only','bank_prediction_provenance':'synthetic known Gaussian bank; y values are simulated',
          'config':{'proposal_cap':16,'grammar_attempt_cap':96,'beam_width':4,'grammar_depth':2,'max_input_points':96},'bcsc_settings':{'backend':'grammar','r2_arm':'grammar_parent','max_templates':3},'coordinates':coords}
    write(out/'MATRIX.json',spec);return out/'MATRIX.json'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);print(make_demo(p.parse_args().output))
