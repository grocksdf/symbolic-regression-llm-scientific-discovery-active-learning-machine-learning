"""H1 material retention audit with globally frozen, reference-blind decisions."""
import argparse
import ast
from collections import Counter,defaultdict
from dataclasses import asdict
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pyarrow.parquet as pq

from hypothesis_mvp.discovery.structural_identifiability import _fit
from hypothesis_mvp.data.roles import RoleDataset,DataRole
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts import structural_material_retention as retain
from scripts.run_r2_run0007_matrix import read,load
from scripts.run_r2_structural_analysis import file_hash,write
from scripts.formula_discovery_evaluator import assess_symbolic
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import _canonicalize_commutative

ROOT=Path(__file__).resolve().parents[2]
UTILITY=ROOT/'outputs/h1_structure_utility_run_20261202'
H1=ROOT/'outputs/h1_run0007_development_20261202'
REPLAY=ROOT/'outputs/e2e_export_replay_20261202'
SOURCE=ROOT/'registrations/r2_five_arm_run0007_20261130/MATRIX_FREEZE.json'
TRUTH=ROOT/'llm-srbench-data/data/lsr_transform-00000-of-00001.parquet'
SCHEMA='h1-material-retention-development-v1'
METHODS=('mse_top4','prediction_diversity','random4','h1_competition','archived_bank_top4',
         'native_diversity','native_portfolio')
ALGORITHM={'capacity':4,'capacity_source':'existing scientific_system_airfoil_portfolio_safe_screen.json maximum_candidates=4',
 'primary':'task-equal h1 minus mse material coverage loss',
 'comparisons':['h1_competition-mse_top4','h1_competition-prediction_diversity','h1_competition-random4'],
 'methods':METHODS,'fit_prefix':10000,'h1_selection_rows':256,'crossfit_folds':3,
 'selection_role':'registered historical selection only; no diagnosis selection',
 'h1':'existing analyze unknown-noise on fit and selection rows; stable lower raw crossfold distance',
 'pairwise_limit':'existing H1 max32 candidates; whole method unknown above limit',
 'deduplication':'same normalized fixed expression only; shared refitted support retains distinct raw material',
 'portfolio':'existing closed-support routine, max4096 native portfolios; no subset adaptation',
 'primary_materials':'proper compound subtrees >=2 operations or multiplicative interactions >=2 inputs; root fallback',
 'reference_timing':'all coordinates decisions and rules frozen before reference',
 'equivalence':'bounded canonical syntax and parameterized support; unmatched identities remain unresolved',
 'failure_policy':'all106 retained; methods with <4 or non-equal native result unknown, never padded',
 'bootstrap_seed':20261202,'bootstrap_resamples':10000,'llm_calls':0,'new_generation':False,
 'reporting_access':False,'test_ood_access':False,'real_measurement_claim':False,
 'stop_rule':'no further retention development without nontrivial key materials in full pool and consistent task-level advantage versus simple controls'}


def prepare():
    source=read(SOURCE);parent=read(source['source'])
    paths={str(SOURCE):file_hash(SOURCE),source['source']:source['inputs'][source['source']],
           parent['hdf5']:parent['hdf5_sha256'],str(TRUTH):file_hash(TRUTH)}
    for root,barname in ((UTILITY,'ALL_DIAGNOSTICS_FROZEN.json'),(REPLAY,'ALL_DECISIONS_FROZEN.json')):
        barrier=root/barname
        paths[str(barrier)]=file_hash(barrier)
        for row in read(barrier)['coordinates' if root==UTILITY else 'rows']:
            key='path' if root==UTILITY else 'decisions'
            if key in row:paths[row[key]]=row['sha256']
    paths[str(H1/'CANDIDATES_FROZEN.json')]=file_hash(H1/'CANDIDATES_FROZEN.json')
    paths[str(H1/'REFERENCE_COVERAGE.json')]=file_hash(H1/'REFERENCE_COVERAGE.json')
    baseline=ROOT/'registrations/stacking_reevaluation_r2_20261201/EVALUATED_STATIC_E2E_BASELINE.json'
    paths[str(baseline)]=file_hash(baseline)
    paths.update(read(baseline)['files'])
    capacity_config=ROOT/'hypothesis_mvp/configs/scientific_system_airfoil_portfolio_safe_screen.json'
    paths[str(capacity_config)]=file_hash(capacity_config)
    if read(capacity_config)['hypothesis_bank_gate']['maximum_candidates'] != 4:
        raise ValueError('Existing capacity differs')
    for b in source['blocks']:paths[b['bank_path']]=b['bank_sha256']
    for path,digest in paths.items():
        if file_hash(path)!=digest:raise ValueError(f'Input hash differs: {path}')
    return {'schema':SCHEMA,'algorithm':ALGORITHM,'inputs':paths,'blocks':source['blocks'],
            'hdf5':parent['hdf5'],'retrospective_development':True,'confirmation_access_authorized':False,
            'test_ood_access_authorized':False}


def build_pool(i,fit,selection,width):
    # Use only fields from the pre-reference commitment. Never read old diagnosis scores.
    cached=read(UTILITY/f'coordinate_{i:03d}_FROZEN.json')['candidates']
    entries=[]
    allowed=('candidate_id','expression','source','support','coefficients','fit_status','state','artifact')
    for c in cached:
        entries.append({k:c[k] for k in allowed if k in c})
    p=REPLAY/f'DECISION_{i:03d}.json'
    if p.exists():
        for rank,c in enumerate(read(p)['repaired'].get('raw',[])):
            if c.get('recovery')=='verified_tan_lowering':
                entries.append({'candidate_id':f'RECOVERED:{rank}','expression':c['expression'],
                                'source':'direct_e2e_export_repaired','state':'eligible','artifact':str(p)})
    # Dependent R2 entries already occur in the utility inventory. Preserve them outside the selectable pool.
    audit=[];unique={}
    for c in entries:
        a={**c,'id':c['candidate_id']}
        a['source_group']=('E0' if a['id'].startswith('E0:') else 'direct_E2E' if a['id'].startswith('D:')
                           else 'recovered' if a['id'].startswith('RECOVERED:') else 'R2_dependent'
                           if a['id'].startswith('R2:') else 'LLM_primary')
        audit.append(a)
        if c['state']!='eligible':
            a['retention_status']='provenance_only';continue
        try:
            a['materials']=retain.material_inventory(c['expression'],tuple(f'x{j}' for j in range(width)))
        except (ValueError,SyntaxError,TypeError,RecursionError) as error:
            a['material_unknown']=str(error)
        try:
            support=compile_fixed_formula_support(c['expression'],width)
            if c.get('fit_status')=='fitted' and tuple(c['support'])==tuple(support):
                coefficients=np.asarray(c['coefficients'])
            else:
                a_fit=design_matrix(fit.X,support)
                model=_fit(a_fit,fit.y,np.empty((0,len(support))),np.empty((0,len(support))),1e8)
                coefficients=model.beta/model.scale
            prediction=design_matrix(selection.X,support)@coefficients
            mse=float(np.mean((prediction-selection.y)**2))
            if not np.isfinite(mse):raise ValueError('Nonfinite selection MSE')
            a.update(support=list(support),coefficients=coefficients.tolist(),selection_mse=mse,
                     materials=retain.material_inventory(c['expression'],tuple(f'x{j}' for j in range(width))))
            # Shared fitted support does not erase distinct raw materials.
            key=ast.dump(_canonicalize_commutative(ast.parse(c['expression'],mode='eval').body),
                         include_attributes=False)
            if key in unique:
                a.update(retention_status='fixed_expression_alias',alias_of=unique[key]['id'])
            else:
                a['retention_status']='selectable';unique[key]=a
        except (ValueError,TypeError,SyntaxError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as error:
            a.update(retention_status='unknown',reason=str(error))
    return list(unique.values()),audit


def archived_bank_retention(i,b,rows):
    evidence=ROOT/'outputs/stacking_reevaluation_r2_20261201/engine_direct/STACKING_FROZEN.json'
    state=read(evidence)['rows'][i]
    if (state['task'],state['seed'])!=(b['task'],b['seed']) or state['status']!='calibration_frozen':
        raise ValueError('No corresponding frozen calibrated Bank')
    e0=read(b['bank_path'])['shared']['E0_rows']
    supports=sorted({tuple(compile_fixed_formula_support(c['expression'],b['shape'][1]-1)) for c in e0})
    old=read(ROOT/f'outputs/r2_five_arm_run0007_20261130/DECISION_{i:03d}.json')['D']['winner']
    supports.append(tuple(old['support']))
    weights=state['weights']['static_plus_direct_e2e']
    if len(weights)!=len(supports):raise ValueError('Frozen Bank support order differs')
    ids={}
    for c in sorted(rows,key=lambda c:(c['source_group']!='E0',c['id'])):
        ids.setdefault(tuple(c['support']),c['id'])
    selected=[]
    for index in sorted(range(len(weights)),key=lambda j:(-weights[j],j)):
        if weights[index]<=0:continue
        if supports[index] not in ids:
            raise ValueError('Frozen positive Bank component cannot map to common support pool')
        identifier=ids[supports[index]]
        if identifier not in selected:selected.append(identifier)
        if len(selected)==4:break
    if len(selected)!=4:raise ValueError('Frozen Bank has fewer than four positive mapped supports')
    return {'status':'retained','ids':selected,'policy':'top four frozen positive component masses, no padding',
            'historical_evidence_scope':'pre-existing Bank may not include later LLM or recovered candidates'}


def select(rows,fit,selection,seed):
    k=retain.CAPACITY;results={};cost={}
    if len(rows)<k:
        return {m:{'status':'unknown','reason':'fewer than four legal supports'} for m in METHODS},{}
    results['mse_top4']={'status':'retained','ids':retain.choose_mse(rows,k)}
    results['random4']={'status':'retained','ids':retain.choose_random(rows,k,seed)}
    candidates=tuple(retain.Candidate(c['id'],c['expression'],c['source']) for c in rows)
    start=time.monotonic()
    try:
        # These are newly bound development-only contrasts, not old diagnosis distances.
        data=retain.H1Input(fit,selection,None,tuple(f'f:{i}' for i in range(len(fit.X))),
             tuple(f's:{i}' for i in range(len(selection.X))),(),tuple(i%3 for i in range(len(fit.X))),
             retain.freeze_candidate_identity(candidates))
        h=retain.analyze(candidates,data,retain.H1Policy(1,None,'unknown historical noise'))
        for method,field in (('prediction_diversity','full_fit_rms'),('h1_competition','refit_min_rms')):
            try:
                results[method]={'status':'retained','ids':retain.choose_diverse(rows,k,h['pairs'],field),
                                 'evidence':'unknown-noise descriptive development competition'}
            except ValueError as e:results[method]={'status':'unknown','reason':str(e)}
        cost['development_h1']={'seconds':time.monotonic()-start,'pair_count':h['pair_count']}
    except (ValueError,TypeError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as e:
        for method in ('prediction_diversity','h1_competition'):
            results[method]={'status':'unknown','reason':str(e)}
        cost['development_h1']={'seconds':time.monotonic()-start,'failed':True}
    # Native policies have their own proper closed-language contract; no policy substitution.
    anchors=fit.X[np.linspace(0,len(fit.X)-1,min(64,len(fit.X)),dtype=int)]
    for method,policy in (('native_diversity',retain.DIVERSITY_CAPACITY_METHOD),
                          ('native_portfolio',retain.PORTFOLIO_CAPACITY_METHOD)):
        start=time.monotonic()
        try:
            ids,audit=retain.native_portfolio(rows,fit,anchors,fit.X.shape[1],policy,k)
            results[method]={'status':'retained','ids':ids,'native_audit':audit,
                             'action_domain_semantics':'training X computational partition; no query authority'}
        except (ValueError,TypeError,RuntimeError,OverflowError,FloatingPointError,np.linalg.LinAlgError) as e:
            results[method]={'status':'unknown','reason':str(e)}
        cost[method]={'seconds':time.monotonic()-start}
    return results,cost


def aggregate(rows):
    result={}
    for method in METHODS:
        values=defaultdict(list);unknown=0
        for r in rows:
            e=r.get('evaluations',{}).get(method)
            if e and e['material_fraction'] is not None:
                values[r['task']].append(e['material_fraction'])
            else:unknown+=1
        tasks={k:float(np.mean(v)) for k,v in values.items() if len(v)==2}
        result[method]={'known_coordinates':sum(map(len,values.values())),'unknown_coordinates':unknown,
                       'complete_tasks':len(tasks),'task_equal_mean':float(np.mean(list(tasks.values()))) if tasks else None}
    comparisons={}
    for control in ('mse_top4','prediction_diversity','random4'):
        bytask=defaultdict(list)
        for r in rows:
            a=r.get('evaluations',{}).get('h1_competition',{}).get('material_fraction')
            b=r.get('evaluations',{}).get(control,{}).get('material_fraction')
            if a is not None and b is not None:bytask[r['task']].append(a-b)
        tasks={k:float(np.mean(v)) for k,v in sorted(bytask.items()) if len(v)==2}
        v=list(tasks.values());rng=np.random.default_rng(20261202)
        comparisons[f'h1-{control}']={'tasks':len(v),'paired_coordinates':sum(map(len,bytask.values())),
            'task_means':tasks,'mean':float(np.mean(v)) if v else None,
            'ci95':np.quantile(rng.choice(v,(10000,len(v))).mean(axis=1),[.025,.975]).tolist() if len(v)>1 else None}
    return {'methods':result,'comparisons':comparisons}


def execute(freeze_path,output):
    freeze=read(freeze_path)
    if freeze!=json.loads(json.dumps(prepare())):raise ValueError('Material audit freeze changed')
    output.mkdir(exist_ok=False)
    stamps=[]
    with h5py.File(freeze['hdf5'],'r') as handle:
        for i,b in enumerate(freeze['blocks']):
            start=time.monotonic()
            ds=handle[b['dataset']];idx=b['indices']
            fit=load(ds,idx['fit'][:10000],'fit')
            selected=idx['selection']
            # Covariate/response-independent sample from the predeclared selection role.
            order=np.random.default_rng(b['seed']).permutation(len(selected))[:256]
            selected=[selected[int(j)] for j in sorted(order)]
            selection=load(ds,selected,'selection')
            if fit.row_fingerprints & selection.row_fingerprints:raise ValueError('Role overlap')
            rows,inventory=build_pool(i,fit,selection,fit.X.shape[1])
            strategies,cost=select(rows,fit,selection,b['seed'])
            try:
                strategies['archived_bank_top4']=archived_bank_retention(i,b,rows)
            except (ValueError,KeyError,TypeError) as error:
                strategies['archived_bank_top4']={'status':'unknown','reason':str(error)}
            for m,r in strategies.items():
                if r['status']=='retained' and (len(r['ids'])!=4 or len(set(r['ids']))!=4
                     or not set(r['ids'])<={c['id'] for c in rows}):
                    raise ValueError('Unequal capacity or crossed candidate pool')
            folder=output/f'coordinate_{i:03d}_FROZEN.json'
            write(folder,{'task':b['task'],'seed':b['seed'],'candidates':rows,'inventory':inventory,
                 'strategies':strategies,'cost':cost,'wall_seconds':time.monotonic()-start,
                 'fit_fingerprint':fit.fingerprint,'selection_fingerprint':selection.fingerprint,
                 'candidate_domain':'fit and historical selection only; diagnosis not opened'})
            stamps.append({'path':str(folder),'sha256':file_hash(folder),'index':i})
            print(f'[{i+1}/106] {b["task"]} retain frozen',flush=True)
    barrier=output/'ALL_RETENTION_FROZEN.json'
    write(barrier,{'contract_sha256':file_hash(freeze_path),'rows':stamps})
    checksum=file_hash(barrier)
    # Reference audit and original 61/31 stratification are opened only now.
    old=read(H1/'REFERENCE_COVERAGE.json')
    results=[]
    for stamp in stamps:
        if file_hash(barrier)!=checksum or file_hash(stamp['path'])!=stamp['sha256']:raise ValueError('Retention changed')
        d=read(stamp['path']);i=stamp['index'];b=freeze['blocks'][i]
        refs=pq.read_table(TRUTH,columns=['symbols','expression'],filters=[('name','=',b['task'].split('/')[1])]).to_pylist()
        if len(refs)!=1:raise ValueError('Reference identity ambiguous')
        ref=refs[0];names=tuple(ref['symbols'][1:])
        history=old[i]
        if (history['task'],history['seed'])!=(b['task'],b['seed']):raise ValueError('Stratum identity differs')
        labels=[c['assessment']['topology_match'] for c in history.get('candidates',[])]
        stratum='known_hit14' if True in labels else 'unknown31' if None in labels else 'no_hit61'
        record={'task':b['task'],'seed':b['seed'],'stratum':stratum,'evaluations':{},
                'retention_statuses':{m:r['status'] for m,r in d['strategies'].items()},
                'wall_seconds':d['wall_seconds'],'cost':d['cost'],
                'inventory_states':dict(Counter(c['retention_status'] for c in d['inventory']))}
        try:
            reference=retain.material_inventory(ref['expression'],names,truth=True)
            # Unknown mathematical equivalences stay labelled as such; this endpoint is syntactic.
            record['reference_materials']=reference
            full=retain.coverage(reference,d['candidates'],[c['id'] for c in d['candidates']])
            record['full_legal_pool']=full
            raw_library=[c for c in d['inventory'] if c['state']=='eligible']
            record['full_materialized_library']=retain.coverage(
                reference,raw_library,[c['id'] for c in raw_library])
            for method,r in d['strategies'].items():
                if r['status']!='retained':continue
                coverage=retain.coverage(reference,d['candidates'],r['ids'])
                coverage['material_loss_vs_legal_pool']=(
                    full['material_fraction']-coverage['material_fraction']
                    if full['material_fraction'] is not None else None)
                record['evaluations'][method]=coverage
        except (ValueError,TypeError,SyntaxError,OverflowError,RecursionError) as error:
            record['reference_unknown']=str(error)
        results.append(record)
    strata={name:aggregate([r for r in results if r['stratum']==name]) for name in ('no_hit61','unknown31','known_hit14')}
    summary=aggregate(results)
    contrasts=summary['comparisons'].values()
    key_available=sum(r.get('full_materialized_library',{}).get('joint_key_materials') is True
                      for r in results if r['stratum']=='no_hit61')
    summary['no_hit61_full_joint_material_coordinates']=key_available
    summary['retention_expansion_gate']=('GO_FOR_SEPARATE_GENERATION_DESIGN'
        if key_available and all(c['ci95'] and c['ci95'][0]>0 for c in contrasts) else 'NO_GO')
    write(output/'RESULT.json',{'summary':summary,'strata':strata,'rows':results,
           'stratum_counts':dict(Counter(r['stratum'] for r in results)),
           'retention_commitment_sha256':checksum,'api_calls':0,'new_generation':False,
           'reporting_test_ood_opened':False,'query_authorized':False,
           'full_library_is_reference_upper_bound_not_equal_capacity_method':True})
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--freeze',type=Path,required=True)
    p.add_argument('--prepare',action='store_true');p.add_argument('--output-root',type=Path)
    a=p.parse_args()
    if a.prepare:write(a.freeze,prepare())
    elif a.output_root:execute(a.freeze,a.output_root)
    else:p.error('Choose preparation or execution')
