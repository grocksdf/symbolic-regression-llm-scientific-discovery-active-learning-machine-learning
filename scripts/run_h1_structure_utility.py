"""Frozen-pool H1 utility evaluation; no search, distance recomputation or API."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import h5py
import numpy as np

from hypothesis_mvp.discovery.structural_identifiability import _fit, H1Policy
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support, decode_fixed_formula_term
from scripts.formula_discovery_evaluator import assess_symbolic
from scripts.run_r2_run0007_matrix import load, read
from scripts.run_r2_structural_analysis import file_hash, write

ROOT=Path(__file__).resolve().parents[2]
H=ROOT/'outputs/h1_run0007_development_20261202'
LLM=ROOT/'outputs/h1_llm_archive_coverage_20261202/RESULT.json'
SOURCE=ROOT/'registrations/r2_five_arm_run0007_20261130/MATRIX_FREEZE.json'
TRUTH=ROOT/'llm-srbench-data/data/lsr_transform-00000-of-00001.parquet'
SCHEMA='h1-frozen-pool-utility-development-v1'
METHODS=('point_distance','PCPI','H1_descriptive')
COVERAGE=(.1,.25,.5,.75,1.)
ALGORITHM={'primary':'missing-verified-topology prioritization precision at matched coverage',
 'methods':METHODS,'coverage':COVERAGE,'noise':'unknown; no calibrated identifiability decisions',
 'selection':'diagnosis MSE diagnostic Top1 and Top3, not deployed selection',
 'cohort':106,'distance_recomputed':False,'new_generation':False,
 'reference_access':'after candidates, coefficients and priority features frozen',
 'reporting_access':False,'confirmation_access':False,'llm_calls':0,
 'ranking_direction':'higher priority first; missing features abstain',
 'ranking_features':{'point_distance':'negative median full-fit pair RMS divided by fit target SD',
 'PCPI':'normalized entropy over archived operational class masses',
 'H1_descriptive':'median relative cross-fold RMS range; zero full-range denominator gives zero'},
 'failure_policy':'retain every row, export failure, unsupported offset and unknown label',
 'data_roles':['fit prefix max10000','historical diagnosis'],'topk':[1,3],
 'decision':'utility assessment only; H2 and generation not authorized'}


def prepare():
    paths=[H/'DIAGNOSIS_FROZEN.json',H/'CANDIDATES_FROZEN.json',H/'REFERENCE_COVERAGE.json',
           H/'SUMMARY.json',LLM,SOURCE,TRUTH,Path(__file__)]
    f=read(SOURCE)
    paths.append(Path(f['source']) if 'source' in f else SOURCE)
    # The source is the five-arm freeze, whose original data freeze is separate.
    parent=read(f['source'])
    paths.extend([Path(f['source']),Path(parent['hdf5'])])
    report=read(H/'SUMMARY.json')
    if file_hash(H/'DIAGNOSIS_FROZEN.json')!=report['diagnosis_sha256']:
        raise ValueError('H1 diagnosis changed')
    llm=read(LLM)
    inventory=LLM.with_name('LLM_INVENTORY_FROZEN.json')
    if file_hash(inventory)!=llm['inventory_sha256']:
        raise ValueError('LLM inventory changed')
    paths.append(inventory)
    for row in llm['rows']:
        for event in row['events']:
            artifact=Path(event['artifact'])
            if file_hash(artifact)!=event['sha256']:
                raise ValueError('LLM lineage artifact changed')
            paths.append(artifact)
    return {'schema':SCHEMA,'algorithm':ALGORITHM,'inputs':{str(p):file_hash(p) for p in paths},
       'blocks':f['blocks'],'hdf5':parent['hdf5'],'retrospective_development':True,
       'confirmation_access_authorized':False,'test_ood_access_authorized':False}


def priorities(h1,pcpi,scale):
    pairs=[p for p in h1.get('pairs',[]) if 'raw_check_mean_gap' in p]
    point=None
    if pairs and scale>0:
        point=-float(np.median([p['raw_check_mean_gap']['full_fit_rms']/scale for p in pairs]))
    spreads=[]
    for p in pairs:
        d=p['raw_check_mean_gap']
        lo,hi=d['refit_min_rms'],d['refit_max_rms']
        spreads.append((hi-lo)/hi if hi>0 else 0.)
    hscore=float(np.median(spreads)) if spreads else None
    classes=pcpi.get('operational_classes')
    entropy=None
    if classes:
        probs=np.array([c['probability'] for c in classes])
        positive=probs[probs>0]
        entropy=float(-np.sum(positive*np.log(positive))/np.log(len(classes))) if len(classes)>1 else 0.
    return dict(zip(METHODS,(point,entropy,hscore)))


def coverage_curve(rows):
    common=[r for r in rows if all(r['priorities'][m] is not None for m in METHODS)]
    curves={}
    for method in METHODS:
        order=sorted(common,key=lambda r:(-r['priorities'][method],r['task'],r['seed']))
        points=[]
        for c in COVERAGE:
            k=max(1,math.ceil(c*len(common))) if common else 0
            chosen=order[:k]
            known=[r for r in chosen if r['missing_topology_label'] is not None]
            errors=sum(not r['missing_topology_label'] for r in known)
            points.append({'requested_coverage':c,'decisions':k,'registered_coordinates':len(rows),
                'actual_registered_coverage':k/len(rows) if rows else 0.,
                'labelled_decisions':len(known),'unknown_labels':k-len(known),
                'false_gap_count':errors,'false_gap_rate_labelled':errors/len(known) if known else None,
                'false_gap_rate_bounds':[errors/k,(errors+k-len(known))/k] if k else [None,None]})
        curves[method]=points
    return {'common_feature_coordinates':len(common),'native_feature_coverage':{
        m:sum(r['priorities'][m] is not None for r in rows) for m in METHODS},
        'curves':curves,'prediction':'every selected row is flagged for further structure search',
        'interpretation':'predictive dispersion and fold sensitivity are heuristic priorities; no noise-calibrated discrimination'}


def pool_bounds(assessments):
    if any(a['topology_match'] is True for a in assessments):return [1,1]
    return [0, int(any(a['topology_match'] is None for a in assessments))]


def execute(path,output):
    frozen=read(path)
    if frozen!=json.loads(json.dumps(prepare())):raise ValueError('Utility contract changed')
    output.mkdir(exist_ok=False)
    hrows=read(H/'DIAGNOSIS_FROZEN.json')['rows']
    pools=read(H/'CANDIDATES_FROZEN.json')
    llm=read(LLM)['rows']
    pending=[]
    with h5py.File(frozen['hdf5'],'r') as handle:
        for i,(block,h,pool,l) in enumerate(zip(frozen['blocks'],hrows,pools,llm,strict=True)):
            if len({(r['task'],r['seed']) for r in (block,h,pool,l)})!=1:
                raise ValueError('Coordinate identities differ')
            ds=handle[block['dataset']]
            idx=block['indices']
            fit=load(ds,idx['fit'][:10000],'fit')
            check=load(ds,idx['diagnosis'][:10000],'diagnosis')
            if fit.row_fingerprints & check.row_fingerprints:raise ValueError('Historical roles overlap')
            entries=[]
            for r in pool['inventory']:
                entries.append({**r,'lineage':'frozen_engine_or_direct'})
            for event in l['events']:
                c=event['candidate']
                entries.append({'candidate_id':f"LLM:{event['arm']}:{event['cycle']}:{event['plan_id']}",
                    'expression':c['expression'] if c else None,'source':event['arm'],
                    'state':'eligible' if c and event['slot_role']=='primary' else
                            'control_only' if c else 'export_rejected',
                    'artifact':event['artifact'],'artifact_sha256':event['sha256']})
            fitted=[]
            for entry in entries:
                row=dict(entry)
                fitted.append(row)
                if entry['state']!='eligible':continue
                try:
                    terms=compile_fixed_formula_support(entry['expression'],fit.X.shape[1])
                    a,b=(design_matrix(data.X,terms) for data in (fit,check))
                    model=_fit(a,fit.y,b,np.empty((0,len(terms))),H1Policy(1,None,'unknown').max_condition)
                    beta=model.beta/model.scale
                    expression='+'.join(f'({float(v)!r})*({ "1" if t=="intercept" else decode_fixed_formula_term(t,fit.X.shape[1])})'
                                        for t,v in zip(terms,beta,strict=True))
                    mse=float(np.mean((check.y-model.check@model.beta)**2))
                    if not np.isfinite(mse):raise ValueError('Nonfinite diagnostic MSE')
                    row.update(fit_status='fitted',support=terms,coefficients=beta.tolist(),
                               fitted_expression=expression,diagnosis_mse=mse)
                except (ValueError,TypeError,SyntaxError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as error:
                    row.update(fit_status='unknown',reason=str(error))
            scores=priorities(h.get('h1',{}),h.get('pcpi',{}),float(np.std(fit.y)))
            target=output/f'coordinate_{i:03d}_FROZEN.json'
            write(target,{'task':block['task'],'seed':block['seed'],'priorities':scores,'candidates':fitted})
            pending.append({'task':block['task'],'seed':block['seed'],'path':str(target),'sha256':file_hash(target)})
        barrier=output/'ALL_DIAGNOSTICS_FROZEN.json'
        write(barrier,{'contract_sha256':file_hash(path),'coordinates':pending})
    barrier_sha=file_hash(barrier)
    import pyarrow.parquet as pq
    rows=[]
    for p in pending:
        if file_hash(barrier)!=barrier_sha or file_hash(p['path'])!=p['sha256']:
            raise ValueError('Frozen candidates changed')
        d=read(p['path'])
        ref=pq.read_table(TRUTH,columns=['symbols','expression'],filters=[('name','=',p['task'].split('/')[1])]).to_pylist()
        if len(ref)!=1:raise ValueError('Reference mapping not unique')
        r=ref[0];evaluated=[]
        for c in d['candidates']:
            if c.get('fit_status')=='fitted':
                q=assess_symbolic(c['fitted_expression'],r['expression'],tuple(r['symbols'][1:]))
                evaluated.append({**c,'assessment':q})
        bounds=pool_bounds([c['assessment'] for c in evaluated])
        # Any unadapted eligible candidate prevents a certified "missing" label.
        unknown_fit=any(c['state']=='eligible' and c.get('fit_status')!='fitted' for c in d['candidates'])
        if unknown_fit and bounds[0]==0:bounds=[0,1]
        label=False if bounds[0] else True if bounds[1]==0 else None
        ordered=sorted(evaluated,key=lambda c:(c['diagnosis_mse'],c['candidate_id']))
        unique={}
        for candidate in ordered:
            unique.setdefault(tuple(candidate['support']),candidate)
        ordered=list(unique.values())
        rows.append({'task':p['task'],'seed':p['seed'],'priorities':d['priorities'],
            'fitted_pool_topology_bounds':bounds,'missing_topology_label':label,
            'topk':{str(k):pool_bounds([c['assessment'] for c in ordered[:k]]) for k in (1,3)},
            'candidate_states':dict(Counter(c.get('fit_status',c['state']) for c in d['candidates'])),
            'unique_fitted_supports':len(ordered),
            'candidates':evaluated,'numerical_endpoint':'historical diagnosis MSE; no probabilistic noise claim'})
    write(output/'RESULT.json',{'rows':rows,'matched_coverage':coverage_curve(rows),
        'pool_bounds':[sum(r['fitted_pool_topology_bounds'][i] for r in rows) for i in (0,1)],
        'api_calls':0,'distance_recomputed':False,'diagnosis_commitment_sha256':barrier_sha,
        'historical_benchmark_only':True,'real_measurement_confirmation':False})
    print(coverage_curve(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',type=Path,required=True);p.add_argument('--prepare',action='store_true')
    p.add_argument('--output-root',type=Path)
    a=p.parse_args()
    if a.prepare:write(a.freeze,prepare())
    elif a.output_root:execute(a.freeze,a.output_root)
    else:p.error('Choose prepare or execution')
