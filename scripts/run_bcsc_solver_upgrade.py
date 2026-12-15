"""Two-phase external solver development matrix. No reference/test/OOD access."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
from hypothesis_mvp.discovery import bcsc_solver_upgrade as core, bcsc_semantic_completion as bcsc, r2_structural_analysis as r2
if __package__:
    sys.path.append(str(Path(__file__).resolve().parent))
from run_r2_structural_analysis import file_hash,write,load_block,make_e2e
from bcsc_external_solver_worker import source_sha


def make_external(backends,root):
    root=Path(root).resolve();worker=Path(__file__).with_name('bcsc_external_solver_worker.py').resolve();settings={}
    if set(backends)-{'pysr','sr4mdl'}:raise ValueError('unknown external backend')
    for name,raw in backends.items():
        if name == 'pysr' and raw.get('transport') == 'native_symbolicregression_jl':
            if set(raw) != {'transport', 'julia', 'julia_project', 'timeout_seconds'}:
                raise ValueError('invalid native Julia backend config')
            executable = (root / raw['julia']).resolve()
            project = (root / raw['julia_project']).resolve()
            timeout = float(raw['timeout_seconds'])
            if not np.isfinite(timeout) or not 1 <= timeout <= 86400:
                raise ValueError('worker timeout')
            identity = {str(path):file_hash(path) for path in
                        (executable, project/'Project.toml', project/'Manifest.toml')}
            settings[name] = {**raw, 'julia':executable, 'julia_project':project,
                              'timeout_seconds':timeout, 'identity':identity}
            continue
        keys={'python','timeout_seconds'}|({'upstream_root','checkpoint','checkpoint_sha256','source_sha256','trusted_checkpoint','device'} if name=='sr4mdl' else set())
        if set(raw)-keys or 'python' not in raw:raise ValueError('invalid backend config')
        s=dict(raw);s['python']=str((root/s['python']).resolve())
        if not Path(s['python']).is_file():raise FileNotFoundError(s['python'])
        s['timeout_seconds']=float(s.get('timeout_seconds',600))
        if not np.isfinite(s['timeout_seconds']) or not 1<=s['timeout_seconds']<=86400:raise ValueError('worker timeout')
        if name=='sr4mdl':
            if s.get('trusted_checkpoint') is not True:raise ValueError('trusted checkpoint approval required')
            for k in ('upstream_root','checkpoint'):s[k]=str((root/s[k]).resolve())
            if file_hash(s['checkpoint'])!=s['checkpoint_sha256'] or source_sha(s['upstream_root'])!=s['source_sha256']:raise ValueError('SR4MDL source/weight hash mismatch')
        settings[name]=s
    def solve(req):
        core.validate_request(req);name=req['backend']
        if name not in settings:raise ValueError(f'backend not configured: {name}')
        s=settings[name]
        with tempfile.TemporaryDirectory(prefix='bcsc_solver_') as td:
            if s.get('transport') == 'native_symbolicregression_jl':
                from bcsc_native_symbolic import solve_native
                if any(file_hash(path) != digest for path, digest in s['identity'].items()):
                    raise ValueError('native Julia runtime identity changed')
                env = {**os.environ, 'TEMP':td, 'TMP':td, 'TMPDIR':td,
                       'JULIA_PKG_OFFLINE':'true', 'JULIA_PKG_PRECOMPILE_AUTO':'0'}
                return solve_native(req, executable=s['julia'], project=s['julia_project'],
                                    directory=td, env=env, timeout=s['timeout_seconds'], identity=s['identity'])
            td=Path(td);inp=td/'request.json';out=td/'reply.json';write(inp,req)
            cmd=[s['python'],str(worker),'--input',str(inp),'--output',str(out)]
            if name=='sr4mdl':cmd+=['--sr4mdl-root',s['upstream_root'],'--checkpoint',s['checkpoint'],'--checkpoint-sha256',s['checkpoint_sha256'],
                                      '--source-sha256',s['source_sha256'],'--device',s.get('device','cpu'),'--trusted-checkpoint']
            env=dict(os.environ);main_root=Path(core.__file__).resolve().parents[2]
            env['PYTHONPATH']=os.pathsep.join([str(main_root),env.get('PYTHONPATH','')]);start=time.monotonic()
            # Isolated cwd and child process, not an OS security sandbox. Trusted packages only.
            try:
                proc=subprocess.run(cmd,cwd=td,env=env,capture_output=True,text=True,encoding='utf8',errors='replace',timeout=s['timeout_seconds'])
            except subprocess.TimeoutExpired as error:
                stderr = error.stderr or ''
                if isinstance(stderr, bytes):
                    stderr = stderr.decode('utf-8', errors='replace')
                raise RuntimeError(f'{name} worker timed out after {s["timeout_seconds"]} seconds: {stderr[:2000]}') from error
            if proc.returncode!=0:
                raise RuntimeError(f'{name} worker exit {proc.returncode}: {proc.stderr[:2000]}\n{proc.stderr[-4000:]}')
            result=json.loads(out.read_text(encoding='utf8'))
            if result.get('request_hash')!=r2.digest(req):raise ValueError('worker hash mismatch')
            result.setdefault('metadata',{}).update(worker_elapsed_seconds=time.monotonic()-start,stdout_tail=proc.stdout[-1500:],stderr_tail=proc.stderr[-1500:])
            return result
    return solve


def summarize(rows,comparisons):
    output={}
    for high,low in comparisons:
        for path,field,sign in [('predictive','bank_gain',1),('standalone','candidate_mse',-1)]:
            pairs=[];groups={};expected={}
            for row in rows:
                task=row['task'];expected[task]=expected.get(task,0)+1
                if row['status']!='DEVELOPMENT_ONLY':continue
                a,b=[row['arms'][x]['paths'][path] for x in (high,low)]
                if a['status']=='evaluated' and b['status']=='evaluated':
                    diff=sign*(a[field]-b[field]);groups.setdefault(task,[]).append(diff);pairs.append({'id':row['id'],'task':task,'seed':row['seed'],'delta':diff})
            complete={t:float(np.mean(v)) for t,v in groups.items() if len(v)==expected[t]}
            vals=np.array(list(complete.values()));ci=None
            if len(vals)>=2:ci=np.quantile(np.random.default_rng(4401).choice(vals,(10000,len(vals)),replace=True).mean(axis=1),[.025,.975]).tolist()
            full=len(pairs)==len(rows)
            output[f'{high}_minus_{low}/{path}/{field}']={'paired_coordinates':len(pairs),'registered_coordinates':len(rows),'complete_tasks':len(complete),
                'registered_tasks':len(expected),'complete_task_means':complete,'complete_task_equal_mean':float(vals.mean()) if len(vals) else None,
                'complete_task_bootstrap_95ci':ci,'full_matrix_estimable':full,'full_matrix_mean':float(vals.mean()) if full and len(vals) else None,
                'pairs':pairs,'note':'development only; complete cases may be biased; zero interval is not equivalence'}
    return output


def execute(manifest,output,*,external_override=None):
    mp=Path(manifest).resolve();root=mp.parent;spec=json.loads(mp.read_text(encoding='utf8'));out=Path(output).resolve()
    allowed={'data_provenance','bank_prediction_provenance','coordinates','config','solver_settings','grammar_settings','e2e','backends','arms','comparisons','description','historical_source','schema','confirmation_access_authorized','runtime_files','topology_primary'}
    if set(spec)-allowed or spec.get('data_provenance')!='frozen_development_only' or not spec.get('bank_prediction_provenance'):raise ValueError('development provenance required')
    if any(file_hash(path)!=digest for path,digest in spec.get('runtime_files',{}).items()):
        raise ValueError('registered solver runtime changed')
    coords=spec['coordinates'];ids=[c['id'] for c in coords];arms=tuple(spec['arms']);comparisons=spec['comparisons']
    historical = None
    if 'historical_source' in spec:
        from scripts.bcsc_historical_inputs import historical_coordinates
        historical = historical_coordinates(spec, root)
    if not coords or len(ids)!=len(set(ids)) or len({(c['task'],c['seed']) for c in coords})!=len(ids):raise ValueError('unique coordinates required')
    if not arms or len(set(arms))!=len(arms) or set(arms)-set(core.ARMS):raise ValueError('invalid arms')
    if not comparisons or any(len(pair)!=2 or pair[0]==pair[1] or set(pair)-set(arms) for pair in comparisons):raise ValueError('invalid comparisons')
    settings=core.Settings(**spec.get('solver_settings',{}));gs=bcsc.Settings(**spec['grammar_settings']) if 'grammar_settings' in spec else None
    e2e=make_e2e(spec.get('e2e'),root)
    if ('r2' in arms or 'bcsc_grammar' in arms) and r2.ARMS[settings.r2_arm][0] in ('e2e','hybrid') and e2e is None:raise ValueError('R2 configured without E2E')
    external=external_override or make_external(spec.get('backends',{}),root)
    if external_override is None:
        for name in ('pysr','sr4mdl'):
            if any(a.startswith(name) for a in arms) and name not in spec.get('backends',{}):raise ValueError(f'{name} backend not registered')
    from hypothesis_mvp.pcpi.reference import expanded_formula_basis as compiler
    import run_r2_structural_analysis as runner
    sources=[Path(__file__),Path(core.__file__),Path(bcsc.__file__),Path(r2.__file__),Path(compiler.__file__),Path(runner.__file__),Path(__file__).with_name('bcsc_external_solver_worker.py')]
    if spec.get('backends', {}).get('pysr', {}).get('transport') == 'native_symbolicregression_jl':
        sources.append(Path(__file__).with_name('bcsc_native_symbolic.py'))
    if e2e is not None:sources.append(Path(__file__).with_name('r2_e2e_worker.py'))
    out.mkdir(parents=True,exist_ok=False)
    write(out/'RUN_MANIFEST.json',{'schema':core.VERSION,'manifest_sha256':file_hash(mp),'manifest':spec,'source_sha256':{str(p):file_hash(p) for p in sources},
                                  'python':sys.version,'numpy':np.__version__,'provider_calls':0,'test_backend_override':external_override is not None})
    snapshots=[]
    # Generation and selection for ALL coordinates, before reading any diagnosis file.
    for i,c in enumerate(coords):
        allowed_c={'id','task','seed','bank_id','fit','calibration','selection','diagnosis','parent_expression','bank_expression','templates','templates_source_role','library_expressions','library_source_role'}
        if set(c)-allowed_c:raise ValueError(f'unsupported coordinate fields: {set(c)-allowed_c}')
        if ('calibration' in c)!=('selection' in c):raise ValueError('both calibration and selection needed')
        cfg=r2.Config(**{**spec.get('config',{}),'seed':int(c['seed'])});folder=out/f'coordinate_{i:04d}';folder.mkdir()
        print(f'[{i+1}/{len(coords)}] {c["task"]} seed={c["seed"]}',flush=True)
        try:
            parent = c.get('parent_expression')
            if historical is not None:
                coordinate = historical[c['id']]
                blocks = tuple(coordinate.load(role) for role in ('fit','calibration','selection'))
                fit = blocks[0]
                parent = coordinate.parent_expression
            else:
                fit=load_block(c['fit'],'fit',c['bank_id'],root)
                blocks=(fit,load_block(c['calibration'],'calibration',c['bank_id'],root),load_block(c['selection'],'selection',c['bank_id'],root)) if 'calibration' in c else r2.split_fit(fit,cfg.seed)
            ts=None
            if 'templates' in c:
                if c.get('templates_source_role')!='fit_only':raise ValueError('fit_only template provenance required')
                ts=bcsc.parse_template_response({'templates':c['templates']},fit.X.shape[1],settings.template_settings())
            library=c.get('library_expressions',[])
            if library and (c.get('library_source_role')!='fit_only' or not isinstance(library,list) or len(library)>512 or any(not isinstance(v,str) or len(v)>4096 for v in library)):raise ValueError('fit-only library provenance required')
            f=core.run_search(*blocks,config=cfg,settings=settings,arms=arms,parent_expression=parent,bank_expression=c.get('bank_expression'),templates=ts,external=external,e2e=e2e,grammar_settings=gs,library_expressions=library)
            write(folder/'SELECTIONS_FROZEN.json',f);write(folder/'CANDIDATE_POOL.json',{'freeze_hash':f['freeze_hash'],'arms':core.candidate_pool(f)})
            snapshots.append((c,blocks,folder,f['freeze_hash'],None))
        except Exception as e:
            failure={'status':'generation_failure','reason':f'{type(e).__name__}: {e}','id':c['id']};write(folder/'FAILURE.json',failure)
            snapshots.append((c,None,folder,r2.digest(failure),failure))
    write(out/'ALL_SELECTIONS_FROZEN.json',{'coordinate_ids':ids,'freeze_hashes':[s[3] for s in snapshots],'failed_coordinates':[s[0]['id'] for s in snapshots if s[4]]})
    rows=[]
    for c,blocks,folder,h,fail in snapshots:
        meta={k:c[k] for k in ('id','task','seed')}
        if fail:rows.append({**meta,**fail});continue
        f=json.loads((folder/'SELECTIONS_FROZEN.json').read_text(encoding='utf8'))
        if f['freeze_hash']!=h:raise ValueError('selection freeze changed')
        core.validate_freeze(f)
        try:
            diag=(historical[c['id']].load('diagnosis') if historical is not None
                  else load_block(c['diagnosis'],'diagnosis',c['bank_id'],root))
            result=core.evaluate_frozen(f,diag,development_blocks=blocks)
        except Exception as e:result={'status':'diagnosis_failure','reason':f'{type(e).__name__}: {e}'}
        write(folder/'DIAGNOSIS.json',result);rows.append({**meta,**result})
    result={'status':'COMPLETED_DEVELOPMENT','registered_coordinates':len(rows),'provider_calls':0,'test_backend_override':external_override is not None,
            'comparisons':summarize(rows,comparisons),'coordinates':rows,'scientific_claim':'NOT_ESTABLISHED','scope':'predictive evaluation only; candidate pools exported for separate post-freeze topology evaluation'}
    if spec.get('topology_primary'):
        if historical is None:
            raise ValueError('structural reference assessment requires historical allocation')
        from scripts.bcsc_historical_inputs import source_blocks
        from scripts.formula_discovery_evaluator import assess_symbolic
        from scripts.run_formula_discovery_evaluation_matrix import read_truth
        from score_bcsc_solver_topology import prepare as prepare_topology, score as score_topology

        request_path = out/'TOPOLOGY_REQUEST.json'
        request = prepare_topology(out, request_path)
        refs = {c['id']:read_truth(b['truth']) for c,b in
                zip(coords, source_blocks(spec, root), strict=True)}
        labels = []
        exact = []
        for item in request['items']:
            truth = refs[item['coordinate']]
            assessment = assess_symbolic(item['expression'], truth['expression'], truth['input_symbols'],
                                         parameter_bindings=truth.get('parameter_bindings'))
            labels.append({'label_id':item['label_id'], 'hit':assessment.get('topology_match')})
            exact.append({'label_id':item['label_id'], 'canonical_exact':assessment.get('canonical_exact')})
        label_path = out/'TOPOLOGY_LABELS.json'
        write(label_path, {'request_hash':request['request_hash'], 'evaluator_identity':'project_assess_symbolic',
                           'reference_applicability':dict.fromkeys(ids,True), 'labels':labels})
        write(out/'EXACT_ASSESSMENTS.json', exact)
        result['structural'] = score_topology(request_path,label_path,out/'STRUCTURAL_RESULT.json')
        result['scope'] = 'historical development with post-freeze structural assessment'
    write(out/'RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest','--freeze',required=True);p.add_argument('--output','--output-root',required=True);args=p.parse_args()
    r=execute(args.manifest,args.output);print(json.dumps({'registered_coordinates':r['registered_coordinates'],'comparisons':r['comparisons']},indent=2,ensure_ascii=False))

if __name__=='__main__':main()
