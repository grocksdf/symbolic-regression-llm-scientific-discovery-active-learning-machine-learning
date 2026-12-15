"""Run BCSC development comparisons with frozen candidate pools and winners.

The optional historical topology evaluator receives references after the global
selection commitment. Search and diagnostic prediction use their assigned roles.
"""
from __future__ import annotations
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
import sys
import numpy as np
from hypothesis_mvp.discovery import bcsc_semantic_completion as bcsc
from hypothesis_mvp.discovery import r2_structural_analysis as r2
if __package__:
    from . import run_r2_structural_analysis as runner
else:
    import run_r2_structural_analysis as runner

file_hash = runner.file_hash
write = runner.write
load_block = runner.load_block
make_e2e = runner.make_e2e

SCHEMA = 's2-bcsc-development-v1'
FAILURES = {'partial_backend_failure', 'backend_failed'}
FROZEN_FILES = ('SELECTIONS_FROZEN.json','CANDIDATE_POOL.json','ATTEMPTED_CONSTRUCTIONS.json')
COMPARISONS = (('ordinary_completion','r2'),('bcsc','ordinary_completion'),('bcsc','r2'))
STRUCTURAL_KEYS = {f'{high}_minus_{low}/structural/scored_pool_topology_hit' for high,low in COMPARISONS}
GRAMMAR_COMPARISONS = (('bcsc_recursive', 'bcsc'),)
MEASURES = (('predictive','bank_gain',1),('standalone','candidate_mse',-1))
PERMISSIONS = {'confirmation_access_authorized':False,'test_ood_access_authorized':False,
               'reference_access':False,'reporting_access':False,'retrospective_development':True}


def registered_comparisons(spec):
    if spec.get('bcsc_settings', {}).get('paired_grammar_ablation', False):
        return GRAMMAR_COMPARISONS
    return COMPARISONS


def validate_manifest(spec, root):
    allowed = {'schema','data_provenance','bank_prediction_provenance','coordinates','config','bcsc_settings',
               'e2e','description','registered_primary_comparisons','historical_source','external_e2e_identity',
               'structural_evaluation','llm_calls', *PERMISSIONS}
    if set(spec) - allowed:
        raise ValueError('unrecognized BCSC matrix fields')
    if 'schema' in spec and spec['schema'] != SCHEMA:
        raise ValueError('unsupported BCSC schema')
    if spec.get('data_provenance')!='frozen_development_only' or not spec.get('bank_prediction_provenance'):
        raise ValueError('frozen development provenance required')
    for key,expected in PERMISSIONS.items():
        if ('schema' in spec or key in spec) and spec.get(key) is not expected:
            raise ValueError(f'invalid BCSC role permission: {key}')
    if ('schema' in spec or 'llm_calls' in spec) and (type(spec.get('llm_calls')) != int or spec['llm_calls'] != 0):
        raise ValueError('zero LLM calls required')
    comparisons = registered_comparisons(spec)
    keys = {f'{hi}_minus_{lo}/{path}/{field}' for hi,lo in comparisons for path,field,_ in MEASURES}
    if spec.get('structural_evaluation') == 'postfreeze_topology_v1':
        keys.update(f'{hi}_minus_{lo}/structural/scored_pool_topology_hit' for hi,lo in comparisons)
    primary = spec.get('registered_primary_comparisons',[])
    if (not isinstance(primary,list) or not all(isinstance(k,str) and k in keys for k in primary)
            or len(primary)!=len(set(primary)) or ('schema' in spec and not primary)):
        raise ValueError('invalid registered_primary_comparisons')
    coords = spec['coordinates']
    if not coords or len({c['id'] for c in coords}) != len(coords) or len({(c['task'],c['seed']) for c in coords}) != len(coords):
        raise ValueError('unique coordinates/task-seed required')
    if 'structural_evaluation' in spec and (spec['structural_evaluation'] != 'postfreeze_topology_v1'
            or 'historical_source' not in spec or spec.get('schema')!=SCHEMA):
        raise ValueError('structural evaluation requires a registered historical post-freeze protocol')
    if spec.get('schema') == SCHEMA and spec.get('e2e'):
        if not isinstance(spec.get('external_e2e_identity'), dict) or not spec['external_e2e_identity']:
            raise ValueError('registered external E2E source identities required')
    elif 'external_e2e_identity' in spec:
        raise ValueError('external E2E identities require a registered E2E configuration')
    if 'historical_source' in spec:
        if any(set(c) != {'id','task','seed'} for c in coords):
            raise ValueError('historical coordinates must reference registered task/seed identities only')
        return primary
    # Validate all declared roles by filename and hash before reading any role.
    sources = {}
    fields = {'id','task','seed','bank_id','fit','calibration','selection','diagnosis','parent_expression',
              'bank_expression','templates','templates_source_role','library_expressions','library_source_role'}
    for c in coords:
        if set(c)-fields or not {'fit','diagnosis','bank_id'} <= set(c):
            raise ValueError('invalid coordinate fields')
        if ('calibration' in c) != ('selection' in c):
            raise ValueError('both calibration and selection required or neither')
        if 'templates' in c and c.get('templates_source_role')!='fit_only':
            raise ValueError('template provenance must be fit_only')
        lib = c.get('library_expressions',[])
        if (not isinstance(lib,list) or len(lib)>512 or any(not isinstance(x,str) or len(x)>4096 for x in lib)
                or (lib and c.get('library_source_role') != 'fit_only')):
            raise ValueError('invalid fit-side library')
        for role in ('fit','calibration','selection','diagnosis'):
            if role not in c:
                continue
            item = c[role]
            if (not isinstance(item,dict) or set(item)!={'path','sha256'} or
                    not isinstance(item['path'],str) or not item['path'] or
                    not isinstance(item['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',item['sha256'])):
                raise ValueError(f'invalid {role} identity')
            for key in ((root/item['path']).resolve(), item['sha256']):
                if sources.setdefault(key,role) != role:
                    raise ValueError('role file reused across different roles')
    return primary


def paired_summary(rows, seed=4401, *, comparisons=COMPARISONS):
    output={}
    for high,low in comparisons:
        for path,field,sign in MEASURES:
            pairs=[];excluded=[];expected={};groups={}
            for r in rows:
                task=r['task'];expected[task]=expected.get(task,0)+1
                high_arm, low_arm = (r['arms'][name] for name in (high,low))
                a,b = high_arm['paths'][path],low_arm['paths'][path]
                if (high_arm.get('search_status') not in FAILURES and low_arm.get('search_status') not in FAILURES
                        and a['status']=='evaluated' and b['status']=='evaluated' and a[field] is not None and b[field] is not None):
                    delta=sign*(a[field]-b[field]);groups.setdefault(task,[]).append(delta)
                    pairs.append({'id':r['id'],'task':task,'seed':r['seed'],'delta':delta})
                else:
                    excluded.append({'id':r['id'],'task':task,'seed':r['seed'],
                                     'high_search_status':high_arm.get('search_status'),'low_search_status':low_arm.get('search_status'),
                                     'high_path_status':a['status'],'low_path_status':b['status']})
            complete={t:float(np.mean(v)) for t,v in groups.items() if len(v)==expected[t]}
            vals=np.asarray(list(complete.values()),float);ci=None
            if len(vals)>=2:
                rng=np.random.default_rng(seed); draws=rng.choice(vals,size=(10000,len(vals)),replace=True).mean(axis=1)
                ci=np.quantile(draws,[.025,.975]).tolist()
            full=len(pairs)==len(rows)
            key=f'{high}_minus_{low}/{path}/{field}'
            output[key]={'positive_means_high_better':True,'paired_coordinates':len(pairs),'registered_coordinates':len(rows),
                         'complete_tasks':len(complete),'registered_tasks':len(expected),'complete_task_means':complete,
                         'complete_task_equal_mean':float(vals.mean()) if len(vals) else None,'complete_task_bootstrap_95ci':ci,
                         'full_matrix_task_equal_mean':float(vals.mean()) if full and len(vals) else None,
                         'full_matrix_estimable':full,'pairs':pairs,'excluded_coordinates':excluded,'warning':'development only; complete-case effects may be biased; degenerate bootstrap interval is not equivalence'}
    return output


def execute(manifest,output):
    mp=Path(manifest).resolve();root=mp.parent;out=Path(output).resolve()
    manifest_bytes = mp.read_bytes()
    spec = json.loads(manifest_bytes.decode('utf-8-sig'))
    primary = validate_manifest(spec, root)
    if spec.get('external_e2e_identity'):
        from scripts.run_r2_run0007_matrix import external_identity
        external = dict(spec['e2e'])
        for field in ('python', 'weights', 'upstream_root', 'sympytorch_root'):
            external[field] = str((root / external[field]).resolve())
        identities = external_identity(external)
        if identities != spec['external_e2e_identity'] or identities[external['weights']] != external['sha256'].lower():
            raise ValueError('registered E2E runtime, source or checkpoint changed')
    coords = spec['coordinates']
    ids = [c['id'] for c in coords]
    historical = None
    if 'historical_source' in spec:
        if __package__:
            from .bcsc_historical_inputs import historical_coordinates
        else:
            from bcsc_historical_inputs import historical_coordinates
        historical = historical_coordinates(spec,root)
    settings=bcsc.Settings(**spec.get('bcsc_settings',{}));e2e=make_e2e(spec.get('e2e'),root)
    if (settings.backend!='grammar' or r2.ARMS[settings.r2_arm][0] in ('e2e','hybrid')) and e2e is None:raise ValueError('E2E configured without backend; no fallback')
    out.mkdir(parents=True,exist_ok=False)
    from hypothesis_mvp.pcpi.reference import expanded_formula_basis as compiler
    source_paths=[Path(__file__),Path(bcsc.__file__),Path(r2.__file__),Path(compiler.__file__),Path(runner.__file__)]
    worker=Path(__file__).with_name('r2_e2e_worker.py')
    if e2e is not None:
        source_paths.extend((worker,Path(__file__).with_name('e2e_analysis_adapter.py')))
    if historical is not None:
        source_paths.append(Path(__file__).with_name('bcsc_historical_inputs.py'))
    write(out/'RUN_MANIFEST.json',{'schema':bcsc.VERSION,'manifest_sha256':sha256(manifest_bytes).hexdigest(),'manifest':spec,'source_sha256':{str(p):file_hash(p) for p in source_paths},'python':sys.version,'numpy':np.__version__,'provider_calls':0,'warning':'NPZ hashes and role IDs do not alone prove correct upstream Bank provenance'})
    snapshots=[]
    for i,c in enumerate(coords):
        cfg = r2.Config(**{**spec.get('config',{}),'seed':int(c['seed'])})
        if historical is not None:
            h = historical[c['id']]
            blocks = tuple(h.load(role) for role in ('fit','calibration','selection'))
            parent, bank = h.parent_expression, None
        else:
            fit = load_block(c['fit'],'fit',c['bank_id'],root)
            if 'calibration' in c:
                blocks = (fit, *(load_block(c[role],role,c['bank_id'],root) for role in ('calibration','selection')))
            else:
                blocks = r2.split_fit(fit,cfg.seed)
            parent, bank = c.get('parent_expression'), c.get('bank_expression')
        ts = (bcsc.parse_template_response({'templates':c['templates']},blocks[0].X.shape[1],settings)
              if 'templates' in c else None)
        lib = c.get('library_expressions',[])
        print(f"[{i+1}/{len(coords)}] {c['task']} seed={c['seed']} search",flush=True)
        f=bcsc.run_search(*blocks,config=cfg,settings=settings,parent_expression=parent,bank_expression=bank,templates=ts,library_expressions=lib,e2e=e2e)
        folder=out/f'coordinate_{i:04d}';folder.mkdir()
        write(folder/'SELECTIONS_FROZEN.json',f)
        write(folder/'CANDIDATE_POOL.json',{'freeze_hash':f['freeze_hash'],'candidates':bcsc.candidate_pool(f),'note':'pre-final-S3 raw construction and postfit expressions; statuses must be preserved; no truth labels'})
        write(folder/'ATTEMPTED_CONSTRUCTIONS.json',{'freeze_hash':f['freeze_hash'],'attempts':bcsc.attempted_constructions(f),'note':'inner-scored hypothetical raw completions before final promotion; not fitted or verified symbolic truth'})
        artifacts = {name:file_hash(folder/name) for name in FROZEN_FILES}
        snapshots.append((c,blocks,folder,{'coordinate_id':c['id'],'freeze_hash':f['freeze_hash'],'files':artifacts}))
    barrier = {'coordinate_ids':ids,'freeze_hashes':[stamp['freeze_hash'] for _,_,_,stamp in snapshots],
               'manifest_sha256':sha256(manifest_bytes).hexdigest(),
               'artifacts':[stamp for _,_,_,stamp in snapshots]}
    commit = out/'ALL_SELECTIONS_FROZEN.json'
    write(commit,barrier)
    commit_hash = file_hash(commit)
    if json.loads(commit.read_bytes()) != barrier:
        raise ValueError('global selection commitment changed')
    # Check every coordinate, including unselected candidates, before the first diagnosis read.
    for _,_,folder,stamp in snapshots:
        if any(file_hash(folder/n)!=digest for n,digest in stamp['files'].items()):
            raise ValueError('search artifact differs from global commitment')
    rows=[];costs=[]
    for c,blocks,folder,stamp in snapshots:
        f=json.loads((folder/'SELECTIONS_FROZEN.json').read_bytes())
        if (f['freeze_hash']!=stamp['freeze_hash'] or
                r2.digest({k:v for k,v in f.items() if k!='freeze_hash'})!=stamp['freeze_hash']):
            raise ValueError('selection freeze changed before diagnosis')
        diag = (historical[c['id']].load('diagnosis') if historical is not None
                else load_block(c['diagnosis'],'diagnosis',c['bank_id'],root))
        result=bcsc.evaluate_frozen(f,diag,development_blocks=blocks)
        for name,arm in result['arms'].items():
            arm['search_status'] = f['arms'][name]['status']
        write(folder/'DIAGNOSIS.json',result);rows.append({'id':c['id'],'task':c['task'],'seed':c['seed'],**result})
        record={}
        for name,a in f['arms'].items():
            record[name]={k:a.get(k) for k in ('elapsed_seconds','grammar_attempt_count','inner_fit_count','e2e_call_count','e2e_failure_count','final_candidate_attempts','r2_raw_count')}
            record[name]['status_counts']={s:sum(r['status']==s for r in a['records']) for s in sorted({r['status'] for r in a['records']})}
            record[name]['search_status'] = a['status']
            if name=='r2':
                baseline = f['r2_frozen']['arms'][a['baseline_arm']]
                traces = baseline['backend_trace']
                grammar = [t for t in traces if t.get('algorithm')=='mixed-family-beam']
                neural = [t for t in traces if t.get('backend')=='meta_e2e']
                record[name].update(r2_backend_trace_available_in_freeze=True,
                    grammar_attempt_count=sum(t['attempt_count'] for t in grammar) if grammar else None,
                    e2e_call_count=(0 if baseline['backend'] not in ('hybrid','e2e') else len(neural) if neural else None),
                    final_candidate_attempts=sum(r['status'] not in ('not_evaluated_budget','export_rejected')
                                                 for r in a['records']))

        costs.append({'id':c['id'],'arms':record})
    summary=paired_summary(rows, comparisons=registered_comparisons(spec))
    if file_hash(commit)!=commit_hash:
        raise ValueError('global selection commitment changed')
    failures=Counter(arm['search_status'] for row in rows for arm in row['arms'].values() if arm['search_status'] in FAILURES)
    diagnosis_failures=sum(p['status']=='diagnosis_failure' for row in rows for arm in row['arms'].values() for p in arm['paths'].values())
    status='COMPLETED_DEVELOPMENT'
    if failures:
        status='COMPLETED_WITH_BACKEND_FAILURES'
    elif diagnosis_failures:
        status='COMPLETED_WITH_DIAGNOSIS_FAILURES'
    result={'status':status,'backend_failure_counts':dict(failures),'diagnosis_failure_paths':diagnosis_failures,
            'all_selections_sha256':commit_hash, 'registered_primary_comparisons':primary,
            'coordinate_count':len(rows),'provider_calls':0,'comparisons':summary,'coordinates':rows,'costs':costs,'scientific_claim':'NOT_ESTABLISHED','scope':'numerical development evaluation only'}
    if spec.get('structural_evaluation')=='postfreeze_topology_v1':
        if __package__:
            from .bcsc_historical_inputs import assess_frozen_structure
        else:
            from bcsc_historical_inputs import assess_frozen_structure
        result['structural'] = assess_frozen_structure(spec,root,out,expected_commit_sha256=commit_hash)
        result['comparisons'].update(result['structural']['comparisons'])
        result['scope'] = 'historical post-freeze structural evaluation; development only'
    result['primary'] = {key: result['comparisons'][key] for key in primary}
    write(out/'RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze','--manifest',dest='manifest',required=True);p.add_argument('--output-root','--output',dest='output',required=True);a=p.parse_args()
    r=execute(a.manifest,a.output)
    displayed = r['primary'] or {k: {x: v[x] for x in ('paired_coordinates','complete_task_equal_mean','complete_task_bootstrap_95ci')} for k,v in r['comparisons'].items()}
    print(json.dumps({'status': r['status'], 'coordinate_count': r['coordinate_count'],
                      'primary' if r['primary'] else 'comparisons': displayed},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
