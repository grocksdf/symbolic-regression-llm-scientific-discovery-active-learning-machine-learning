"""Fixed-composition 2x2x2 predictive mechanism diagnostic, zero provider calls.

All hybrids are normalized Student-t forecasts, not new Bayesian posteriors.
The same saved D weights are used everywhere: no restacking, scale search,
candidate generation, prior tuning, or result-based arm selection occurs.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_bank_calibration_factorial as parent
import numpy as np
from hypothesis_mvp.discovery.pcpi_adapter import freeze_expanded_formula_model,EXPANDED_FORMULA_POLICY
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from scripts.predictive_scale_calibration import array_identity,scaled_logpdf,scaled_cdf,pit_summary
from scripts.stacking_diagnostics import mixture_log_density
from scripts.reference_regression_predictive import fit_reference_regression

SCHEMA='fixed-bank-location-noise-uncertainty-ablation-v1'
ARMS=tuple(f'{location}_{noise}_u{uncertainty}' for location in ('plugin','bayes')
           for noise in ('residual','posterior') for uncertainty in (0,1))
CONTRACT={'schema':SCHEMA,'arms':list(ARMS),'weights':'saved_D_bayes_calibrated_fixed_for_all_arms',
    'family':'student_t_with_saved_component_df_for_all_arms','scale_multiplier':1.,
    'reporting':'mean_logscore_rmse_pit_and_central_coverage',
    'primary':'diagnostic_factorial_contrasts_no_pass_threshold',
    'interpretation':'Fixed-composition hybrids, not Bayesian posterior or efficacy evidence.',
    'provider_calls':0,'scale_fitting':False,'restacking':False,
    'confirmation_authorized':False,'test_ood_authorized':False}
REFERENCE_CONTRACT={**CONTRACT,'schema':'fixed-bank-reference-regression-comparison-v1',
    'arms':['plugin_normal','conjugate_student','reference_student'],
    'family':'plugin_Normal_current_NIG_Student_reference_Student',
    'primary':'reference_minus_conjugate_and_reference_minus_plugin_descriptive',
    'interpretation':'Fixed-composition historical predictive comparison; reference improper prior cannot supply structure evidence.'}


def read(path):return json.loads(Path(path).read_bytes())
def publish(path,value):parent.write(Path(path),value)


def prepare(source_output,destination,*,method='factorial'):
    if method not in ('factorial','reference'):raise ValueError('unknown explicit predictive method')
    root=parent.outside_worktrees(source_output);summary=read(root/'SUMMARY.json');old=read(root/'FREEZE.json')
    if (not summary.get('complete') or summary.get('failure_count')!=0
            or not summary.get('registered_coordinate_identity_match')
            or old.get('schema')!='bank-calibration-factorial-freeze-v1'
            or not old['retrospective_development'] or old['confirmation_access_authorized'] or old['test_ood_access_authorized']):
        raise ValueError('completed retrospective calibration run required')
    coordinates=old['coordinates']
    if not coordinates or len({(c['family'],c['task'],c['seed']) for c in coordinates})!=len(coordinates):
        raise ValueError('unique inherited coordinates required')
    files={name:parent.hash_file(root/name) for name in ('SUMMARY.json','FREEZE.json','ALL_PREDICTORS_FROZEN.json')}
    barrier={name.replace('\\','/'):value for name,value in read(root/'ALL_PREDICTORS_FROZEN.json')['predictors'].items()}
    for i,c in enumerate(coordinates):
        name=f'coordinate_{i:03d}/PREDICTORS_FROZEN.json';record=read(root/name)
        if record['coordinate']!=c or parent.hash_file(root/name)!=barrier.get(name):
            raise ValueError('saved predictor coordinate/hash mismatch')
        files[name]=parent.hash_file(root/name)
        check_roles(record)
    f={'contract':CONTRACT if method=='factorial' else REFERENCE_CONTRACT,'source_output':str(root),'source_files':files,'coordinates':coordinates,
        'hdf5':str(parent.outside_worktrees(old['hdf5'])),'hdf5_sha256':old['hdf5_sha256'],
        'mainline':parent.source_identity(parent.MAIN),'benchmark':parent.source_identity(ROOT),
        'runtime':parent.runtime_identity(),'bootstrap_seed':20261115,'bootstrap_resamples':20000,
        'failure_policy':'any_failed_coordinate_blocks_aggregate; no_retry_or_replacement'}
    if parent.hash_file(f['hdf5'])!=f['hdf5_sha256']:raise ValueError('dataset changed')
    publish(parent.outside_worktrees(destination),f)
    return f


def check_roles(record):
    groups=record['role_row_ids']
    if set(groups)!={'fit','scale','stack','report'}:raise ValueError('complete historical role allocation required')
    flat=[]
    for ids in groups.values():
        if not ids or any(type(i) is not int or i<0 for i in ids):raise ValueError('invalid row identities')
        flat.extend(ids)
    if len(set(flat))!=len(flat):raise ValueError('historical roles overlap')


def verify(f):
    if f['contract'] not in (CONTRACT,REFERENCE_CONTRACT) or f['failure_policy']!='any_failed_coordinate_blocks_aggregate; no_retry_or_replacement':
        raise ValueError('unknown component-ablation contract')
    if (f['mainline']!=parent.source_identity(parent.MAIN) or f['benchmark']!=parent.source_identity(ROOT)
            or f['runtime']!=parent.runtime_identity()):raise ValueError('registered source/runtime changed')
    root=parent.outside_worktrees(f['source_output']);old=read(root/'FREEZE.json')
    expected={'SUMMARY.json','FREEZE.json','ALL_PREDICTORS_FROZEN.json'}|{f'coordinate_{i:03d}/PREDICTORS_FROZEN.json' for i in range(len(old['coordinates']))}
    if set(f['source_files'])!=expected:raise ValueError('incomplete inherited source commitments')
    for name,h in f['source_files'].items():
        if parent.hash_file(root/name)!=h:raise ValueError('historical source changed')
    if f['coordinates']!=old['coordinates'] or f['hdf5']!=old['hdf5'] or f['hdf5_sha256']!=old['hdf5_sha256']:
        raise ValueError('inherited coordinate/data allocation changed')
    if f['bootstrap_seed']!=20261115 or f['bootstrap_resamples']!=20000:raise ValueError('analysis plan changed')
    if parent.hash_file(f['hdf5'])!=f['hdf5_sha256']:raise ValueError('dataset changed')


def component_forecasts(model,x,*,reference=None):
    support,engine,posterior,coefficients,scaling,sigma=model
    bayes,scale2,df=engine.predictive_location_scale(posterior.members[0],x)
    cp=engine.conditional_parameters(posterior.members[0]);noise2=cp.noise_scale/cp.noise_shape
    plugin=(design_matrix(x,support)/scaling)@coefficients
    if reference is not None:
        loc,scale,reference_df=reference.location_scale(design_matrix(x,support))
        return {'plugin_normal':(plugin,np.full(len(x),sigma),None),
                'conjugate_student':(bayes,np.sqrt(scale2),float(df)),
                'reference_student':(loc,scale,float(reference_df))}
    multiplier=np.sqrt(scale2/noise2)
    if not np.all(np.isfinite(multiplier)) or np.any(multiplier<1):raise FloatingPointError('invalid uncertainty multiplier')
    result={}
    for arm in ARMS:
        loc,noise,unc=arm.split('_');base=np.full(len(x),sigma if noise=='residual' else np.sqrt(noise2))
        result[arm]=(plugin if loc=='plugin' else bayes,base*multiplier if unc=='u1' else base,float(df))
    return result


def state_identity(state):
    models=[]
    for support,engine,posterior,coefficients,scaling,sigma in state['models']:
        models.append({'support':support,'bank':asdict(engine.bank),'posterior':asdict(posterior),
            'power':engine.likelihood_power,'preconditioner':asdict(engine.design_preconditioner) if engine.design_preconditioner else None,
            'coefficients':coefficients,'scaling':scaling,'sigma':sigma})
    return digest(json.loads(json.dumps({'models':models,'weights':state['weights'],'report_ids':state['report_ids'],
        'reference_models':[r.snapshot() for r in state.get('references',[])],
        'coordinate':state['coordinate']},
        default=lambda a:np.asarray(a).tolist(),allow_nan=False)))


def prepare_coordinate(f,i,folder):
    import h5py
    from scripts.run_gap_candidate_marginal_value import _opened,DATASET_GROUPS,three_arm_role_indices
    c=f['coordinates'][i];record=read(Path(f['source_output'])/f'coordinate_{i:03d}'/'PREDICTORS_FROZEN.json')
    if record['coordinate']!=c:raise ValueError('coordinate mismatch')
    check_roles(record)
    with h5py.File(f['hdf5'],'r') as h:
        ds=h[f"{DATASET_GROUPS[c['family']]}/{c['task']}/train"]
        registered=three_arm_role_indices(len(ds),task_name=c['task'],seed=c['seed'])
        if (record['role_row_ids']['fit']!=list(map(int,registered['discovery_development']))
                or record['role_row_ids']['report']!=list(map(int,registered['reporting']))):raise ValueError('fit/report splitter mismatch')
        x,y=_opened(ds,record['role_row_ids']['fit'],response=True)
    if array_identity(x)!=record['fit_inputs_sha256'] or array_identity(y)!=record['fit_responses_sha256']:
        raise ValueError('fitting inputs changed')
    models=[];references=[]
    for component in record['components']:
        frozen=freeze_expanded_formula_model([component['bank_row']],n_features=x.shape[1],
            prior=NormalInverseGammaPrior(**record['prior']),exploration_identity=digest(component['bank_row']),
            coefficient_policy=EXPANDED_FORMULA_POLICY,minimum_supports=1)
        if frozen.stable_hash!=component['bayes_model_identity']:raise ValueError('historical model identity mismatch')
        engine=frozen.engine(frozen.stable_hash);posterior=engine.fit_batch(x,y);cp=engine.conditional_parameters(posterior.members[0])
        if digest({'mean':cp.mean.tolist(),'covariance_factor':cp.covariance_factor.tolist(),
                   'noise_shape':cp.noise_shape,'noise_scale':cp.noise_scale})!=digest(component['bayes_conditional']):
            raise ValueError('historical conditional posterior mismatch')
        models.append((tuple(component['support']),engine,posterior,np.asarray(component['plugin_coefficients']),
                       np.asarray(component['plugin_feature_scaling']),component['plugin_training_sigma']))
        if f['contract']==REFERENCE_CONTRACT:
            references.append(fit_reference_regression(design_matrix(x,component['support']),y))
    weights=np.asarray(record['weights']['D_bayes_calibrated'])
    if len(weights)!=len(models) or np.any(weights<0) or abs(weights.sum()-1)>1e-12:raise ValueError('invalid inherited weights')
    state={'models':models,'weights':weights,'report_ids':tuple(record['role_row_ids']['report']),
           'coordinate':json.loads(json.dumps(c)),'references':references}
    state['identity']=state_identity(state)
    folder.mkdir(parents=True,exist_ok=False)
    publish(folder/'PREDICTORS_FROZEN.json',{'coordinate':c,'state_identity':state['identity'],
        'saved_predictors_sha256':f['source_files'][f'coordinate_{i:03d}/PREDICTORS_FROZEN.json'],
        'arms':f['contract']['arms'],'shared_weights':weights.tolist(),'reporting_opened':False,
        'reference_models':[r.snapshot() for r in references]})
    return state


def report_coordinate(f,i,state):
    if state['identity']!=state_identity(state) or state['coordinate']!=f['coordinates'][i]:
        raise ValueError('frozen predictor state changed or coordinate mismatch')
    import h5py
    from scripts.run_gap_candidate_marginal_value import _opened,DATASET_GROUPS
    c=f['coordinates'][i]
    with h5py.File(f['hdf5'],'r') as h:
        x,y=_opened(h[f"{DATASET_GROUPS[c['family']]}/{c['task']}/train"],state['report_ids'],response=True)
    forecast=[component_forecasts(m,x,reference=state['references'][j] if state['references'] else None)
              for j,m in enumerate(state['models'])];results={}
    for arm in f['contract']['arms']:
        densities=[];cdf=[];locations=[]
        for component in forecast:
            loc,scale,df=component[arm]
            family='normal' if df is None else 'student_t'
            densities.append(scaled_logpdf(y,loc,scale,family=family,df=df))
            cdf.append(scaled_cdf(y,loc,scale,family=family,df=df));locations.append(loc)
        weights=state['weights']
        results[arm]={'logscore':float(np.mean(mixture_log_density(np.column_stack(densities),weights))),
            'rmse':float(np.linalg.norm(y-np.column_stack(locations)@weights)/np.sqrt(len(y))),
            'pit':pit_summary(np.column_stack(cdf)@weights)}
    if f['contract']==REFERENCE_CONTRACT:
        return {'arms':results,'contrasts':{
            'reference_minus_conjugate':results['reference_student']['logscore']-results['conjugate_student']['logscore'],
            'reference_minus_plugin':results['reference_student']['logscore']-results['plugin_normal']['logscore']},
            'test_ood_accessed':False,'confirmation_accessed':False}
    contrasts={}
    for noise in ('residual','posterior'):
        for u in (0,1):contrasts[f'location_at_{noise}_u{u}']=results[f'bayes_{noise}_u{u}']['logscore']-results[f'plugin_{noise}_u{u}']['logscore']
    for loc in ('plugin','bayes'):
        for u in (0,1):contrasts[f'noise_at_{loc}_u{u}']=results[f'{loc}_posterior_u{u}']['logscore']-results[f'{loc}_residual_u{u}']['logscore']
        for noise in ('residual','posterior'):contrasts[f'uncertainty_at_{loc}_{noise}']=results[f'{loc}_{noise}_u1']['logscore']-results[f'{loc}_{noise}_u0']['logscore']
    return {'arms':results,'contrasts':contrasts,'test_ood_accessed':False,'confirmation_accessed':False}


def summarize(f,rows):
    complete=[r['coordinate'] for r in rows]==f['coordinates'] and all('result' in r for r in rows)
    result={'schema':f.get('contract',CONTRACT)['schema'],'complete':complete,'row_count':len(rows),'failure_count':sum('failure' in r for r in rows),
        'contrasts':{},'provider_calls':0,'retrospective_development':True,'formal_pass_authorized':False}
    if not complete:return result
    for name in rows[0]['result']['contrasts']:
        tasks={}
        for row in rows:tasks.setdefault(row['coordinate']['family']+'/'+row['coordinate']['task'],[]).append(row['result']['contrasts'][name])
        means={k:float(np.mean(v)) for k,v in tasks.items()};values=np.asarray(list(means.values()))
        samples=np.random.default_rng(f['bootstrap_seed']).choice(values,(f['bootstrap_resamples'],len(values))).mean(axis=1)
        result['contrasts'][name]={'task_means':means,'task_mean':float(values.mean()),
            'descriptive_ci95':np.quantile(samples,[.025,.975]).tolist(),'multiple_comparison_adjusted':False}
    return result


def execute(f,output):
    verify(f);output=parent.outside_worktrees(output);output.mkdir(parents=True,exist_ok=False);publish(output/'FREEZE.json',f)
    prepared=[];rows=[];paths=[]
    for i,c in enumerate(f['coordinates']):
        print(f"prepare [{i+1}/{len(f['coordinates'])}] {c['task']} {c['seed']}",flush=True)
        try:
            prepared.append(prepare_coordinate(f,i,output/f'coordinate_{i:03d}'))
            paths.append(output/f'coordinate_{i:03d}'/'PREDICTORS_FROZEN.json');rows.append({'coordinate':c})
        except Exception as e:prepared.append(None);rows.append({'coordinate':c,'failure':type(e).__name__,'message':str(e),'stage':'fit'})
    if any(s is None for s in prepared):
        publish(output/'FAILURES.json',rows);publish(output/'SUMMARY.json',summarize(f,rows));return 1
    hashes={str(p.relative_to(output)):parent.hash_file(p) for p in paths}
    publish(output/'ALL_PREDICTORS_FROZEN.json',{'files':hashes,'reporting_opened':False})
    for i,(c,state,path) in enumerate(zip(f['coordinates'],prepared,paths,strict=True)):
        try:
            if parent.hash_file(path)!=hashes[str(path.relative_to(output))]:raise ValueError('frozen predictor file changed')
            rows[i]={'coordinate':c,'result':report_coordinate(f,i,state)}
        except Exception as e:rows[i]={'coordinate':c,'failure':type(e).__name__,'message':str(e),'stage':'report'}
        publish(output/f'coordinate_{i:03d}'/'RESULT.json',rows[i])
    summary=summarize(f,rows);publish(output/'SUMMARY.json',summary);print(json.dumps(summary,indent=2))
    return int(not summary['complete'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=('factorial','reference'),default='factorial')
    for name in ('prepare','source-output','freeze','output-root'):parser.add_argument('--'+name,type=Path)
    a=parser.parse_args()
    if a.prepare:
        if not a.source_output or a.freeze or a.output_root:parser.error('prepare needs source-output only')
        f=prepare(a.source_output,a.prepare,method=a.method);print('Prepared',a.prepare,'coordinates',len(f['coordinates']));return 0
    if not a.freeze or not a.output_root or a.source_output:parser.error('run requires freeze and new output-root')
    return execute(read(a.freeze),a.output_root)
if __name__=='__main__':raise SystemExit(main())
