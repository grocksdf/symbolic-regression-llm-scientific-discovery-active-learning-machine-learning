"""Paired full-matrix replay of saved E2E trees with unchanged downstream policy."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json
import re
import math

import h5py
import numpy as np

from scripts.e2e_archived_tree import archived_tree,native_prediction
from scripts.r2_e2e_worker import export_tree
from scripts.run_r2_five_arm_matrix import direct,prior

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'registrations/r2_five_arm_run0007_20261130/MATRIX_FREEZE.json'
RUN=ROOT/'outputs/r2_five_arm_run0007_20261130'
SCHEMA='e2e-archived-export-replay-development-v1'
ALGORITHM={'primary':'repaired_minus_legacy_expanded_logscore','cohort':106,
 'intervention':'tan lowered to sin/cos, no compiler language extension',
 'candidate_cap':10,'fit_calibration_selection':'unchanged five-arm direct procedure',
 'failure_policy':'full registered cohort retained; no reranking raw proposals before cap',
 'archive_recovery':'no log/sqrt unless original use_abs semantics bound; unadaptable rows remain rejected',
 'response_roles':'fit,calibration,selection,diagnosis; decisions all frozen before diagnosis',
 'llm_calls':0,'new_generation':False,'reporting_access':False,'reference_access':False,
 'bootstrap_seed':20261202,'bootstrap_resamples':10000}


def prepare():
    source=prior.read(SOURCE)
    paths={str(SOURCE):prior.file_hash(SOURCE)}
    barrier=RUN/'ALL_DECISIONS_FROZEN.json'
    stamps=prior.read(barrier)
    if stamps['freeze_sha256']!=paths[str(SOURCE)]:raise ValueError('Original matrix differs')
    paths[str(barrier)]=prior.file_hash(barrier)
    paths[str(RUN/'RESULT.json')]=prior.file_hash(RUN/'RESULT.json')
    parent=prior.read(source['source'])
    paths[source['source']]=source['inputs'][source['source']]
    paths[parent['hdf5']]=parent['hdf5_sha256']
    for b in source['blocks']:paths[b['bank_path']]=b['bank_sha256']
    for name,sha in stamps['decisions'].items():paths[str(RUN/name)]=sha
    for path,sha in paths.items():
        if prior.file_hash(path)!=sha:raise ValueError('Frozen input differs')
    return {'schema':SCHEMA,'algorithm':ALGORITHM,'blocks':source['blocks'],'inputs':paths,
        'hdf5':parent['hdf5'],'retrospective_development':True,
        'confirmation_access_authorized':False,'test_ood_access_authorized':False}


def repair(raw, datasets, width):
    rows=[]
    for source in raw[:10]:
        row=dict(source)
        if source.get('expression'):
            row['recovery']='historically_exported'
            rows.append(row)
            continue
        row['recovery']='unresolved'
        try:
            fmap=source['feature_map']
            if (len(fmap)!=len(set(fmap)) or any(type(i) is not int or not 0<=i<width for i in fmap)):
                raise ValueError('Invalid saved feature order')
            tree=archived_tree(source['raw_tree'],use_abs=source.get('export_semantics',{}).get('use_abs'))
            expression=export_tree(tree,width,fmap)
            # Compile before numerical evaluation; preserve all current guards.
            from hypothesis_mvp.discovery.r2_structural_analysis import evaluate
            from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
            compile_fixed_formula_support(expression,width)
            for data in datasets:
                original=native_prediction(tree,data.X,fmap)
                compiled=evaluate(expression,data.X)
                if not np.isfinite(original).all() or not np.allclose(original,compiled,rtol=1e-7,atol=1e-9):
                    raise ValueError('Archived native-expression prediction mismatch or undefined domain')
            row.update(expression=expression,recovery='verified_tan_lowering')
        except (ValueError,KeyError,TypeError,SyntaxError,OverflowError,RecursionError,
                FloatingPointError,RuntimeError,NotImplementedError) as error:
            row['recovery_reason']=str(error)
        rows.append(row)
    return rows


def execute(freeze_path,output):
    freeze=prior.read(freeze_path)
    if freeze!=json.loads(json.dumps(prepare())):raise ValueError('Replay freeze changed')
    output.mkdir(exist_ok=False)
    decisions=[]
    historic=prior.read(RUN/'RESULT.json')['rows']
    with h5py.File(freeze['hdf5'],'r') as h:
        for i,b in enumerate(freeze['blocks']):
            meta={k:b[k] for k in ('task','seed')}
            if b['reason']:
                meta.update(status='bank_unsupported',reason=b['reason'])
                decisions.append((meta,None));continue
            ds=h[b['dataset']]
            fit,cal,sel=(prior.load(ds,b['indices'][k],k) for k in prior.ROLES[:3])
            law=prior.Law(prior.read(b['bank_path'])['shared']['E0_rows'],fit,
                         tuple(map(str,b['indices']['fit'])),backend=prior.REFERENCE_BACKEND)
            if law.identity!=b['bank_identity']:raise ValueError('Shared Bank differs')
            source=prior.read(RUN/f'DECISION_{i:03d}.json')['D']
            raw=source.get('raw',[])
            repaired=repair(raw,(fit,cal,sel),fit.X.shape[1])
            cfg=prior.replace(prior.CONFIG,seed=b['seed'])
            idx=np.sort(np.random.default_rng(cfg.seed).choice(len(fit.X),min(len(fit.X),cfg.max_input_points),replace=False))
            anchor=np.sqrt(np.mean((fit.y-prior.atoms_for(law,fit).mean())**2))
            floor=max(float(np.std(fit.y))*prior.PREDICTIVE['sigma_floor_relative'],1e-12)
            plans={}
            for name,candidates in (('legacy',raw),('repaired',repaired)):
                try:
                    plans[name]=direct(lambda x,y,c:(candidates,{'replay':True}),fit,cal,sel,law,cfg,idx,anchor,floor)
                except prior.NUMERIC_ERRORS as error:
                    plans[name]={'status':'failed','reason':str(error)}
            path=output/f'DECISION_{i:03d}.json'
            prior.write(path,plans)
            meta.update(status='decisions_frozen',decisions=str(path),sha256=prior.file_hash(path),
                        repairs=dict(Counter(r['recovery'] for r in repaired)))
            decisions.append((meta,(law,b)))
            print(f'[{i+1}/106] {b["task"]}',flush=True)
        barrier=output/'ALL_DECISIONS_FROZEN.json'
        prior.write(barrier,{'contract_sha256':prior.file_hash(freeze_path),'rows':[m for m,_ in decisions]})
        checksum=prior.file_hash(barrier)
        for meta,state in decisions:
            if state is None:continue
            if prior.file_hash(barrier)!=checksum or prior.file_hash(meta['decisions'])!=meta['sha256']:
                raise ValueError('Decisions changed')
            law,b=state
            data=prior.load(h[b['dataset']],b['indices']['diagnosis'],'diagnosis')
            scores={}
            for name,plan in prior.read(meta['decisions']).items():
                if plan['status']!='frozen':continue
                try:
                    atoms=prior.atoms_for(law,data);params=plan['params']
                    w=plan['winner']
                    from hypothesis_mvp.discovery.r2_structural_analysis import _design
                    delta=_design(w['support'],data.X)@w['coefficients']-atoms.mean() if params['alpha']!=0 else np.zeros(len(data.y))
                    mean,density=prior.predict(atoms,data.y,delta,'expanded_residual',params)
                    scores[name]={'logscore':float(density.mean()),'mse':float(np.mean((data.y-mean)**2))}
                except prior.NUMERIC_ERRORS as error:
                    meta.setdefault('score_errors',{})[name]=str(error)
            meta['scores']=scores
            prior_row=next(r for r in historic if (r['task'],r['seed'])==(meta['task'],meta['seed']))
            old_score=prior_row.get('scores',{}).get('D')
            if old_score and 'legacy' in scores and not np.isclose(
                    old_score['logscore'],scores['legacy']['logscore'],rtol=0.,atol=1e-8):
                raise ValueError('Legacy arm failed to reproduce frozen five-arm score')
        bytask=defaultdict(list)
        for meta,_ in decisions:
            s=meta.get('scores',{})
            if len(s)==2:bytask[meta['task']].append(s['repaired']['logscore']-s['legacy']['logscore'])
        tasks={k:float(np.mean(v)) for k,v in sorted(bytask.items()) if len(v)==2}
        v=list(tasks.values());rng=np.random.default_rng(20261202)
        result={'rows':[m for m,_ in decisions],'task_means':tasks,'complete_tasks':len(v),
                'mean':float(np.mean(v)) if v else None,'ci95':np.quantile(rng.choice(v,(10000,len(v))).mean(axis=1),[.025,.975]).tolist() if len(v)>1 else None,
                'decision_barrier_sha256':checksum,'api_calls':0,'new_generation':False}
        prior.write(output/'RESULT.json',result)
        print({k:v for k,v in result.items() if k not in ('rows','task_means')},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--prepare',action='store_true')
    p.add_argument('--output-root',type=Path)
    a=p.parse_args()
    if a.prepare:prior.write(a.freeze,prepare())
    elif a.output_root:execute(a.freeze,a.output_root)
    else:p.error('Preparation or output required')
