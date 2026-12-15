"""Offline R2 runner. A matrix supplies frozen fit/diagnosis NPZs; all selections
are durably written before *any* diagnosis NPZ is opened. No API calls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from hypothesis_mvp.discovery.r2_structural_analysis import (
    Block, Config, split_fit, run_search, evaluate_frozen, evidence_report, digest, ARMS,
)


def file_hash(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def write(path,data):
    with open(path,'x',encoding='utf8') as f:
        json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())


def load_block(spec,role,bank_id,root):
    path=(root/spec['path']).resolve()
    if file_hash(path)!=spec['sha256']:raise ValueError(f'{role} file hash mismatch')
    with np.load(path,allow_pickle=False) as f:
        required={'X','y','bank_prediction','sample_ids'};optional={'parent_prediction','bank_logpdf','residual'}
        if not required<=set(f.files) or set(f.files)-required-optional:raise ValueError('unexpected/missing NPZ fields; no truth/reporting fields permitted')
        if f['sample_ids'].dtype.kind not in 'US':raise ValueError('string row IDs required')
        if 'residual' in f and not np.allclose(f['residual'],f['y']-f['bank_prediction'],rtol=1e-8,atol=1e-10):raise ValueError('residual mismatch')
        return Block(f['X'],f['y'],f['bank_prediction'],tuple(f['sample_ids'].astype(str).tolist()),role,bank_id,
                     f['parent_prediction'] if 'parent_prediction' in f else None,f['bank_logpdf'] if 'bank_logpdf' in f else None)


def make_e2e(settings,root):
    if not settings:return None
    if settings.get('trusted_checkpoint') is not True:raise ValueError('trusted_checkpoint must be explicitly true')
    py=(root/settings['python']).resolve();weights=(root/settings['weights']).resolve();upstream=(root/settings['upstream_root']).resolve()
    worker=Path(__file__).with_name('r2_e2e_worker.py').resolve()
    def solve(X,y,cfg):
        with tempfile.TemporaryDirectory(prefix='r2e2e_') as td:
            td=Path(td);np.savez(td/'in.npz',X=X,y=y)
            cmd=[str(py),str(worker),'--input',str(td/'in.npz'),'--output',str(td/'out.json'),'--weights',str(weights),'--sha256',settings['sha256'],'--seed',str(cfg.seed),'--cap',str(cfg.proposal_cap),'--refine',str(settings.get('n_trees_to_refine',10)),'--device',settings.get('device','cpu'),'--trusted-checkpoint']
            from hypothesis_mvp.discovery import r2_structural_analysis as module
            main_root=Path(module.__file__).resolve().parents[2]
            env=dict(os.environ)
            roots=[str(worker.parents[1]), str(upstream), str(main_root)]
            if settings.get('sympytorch_root'):
                roots.append(str((root/settings['sympytorch_root']).resolve()))
            env['PYTHONPATH']=os.pathsep.join(roots);start=time.monotonic()
            proc=subprocess.run(cmd,cwd=upstream,env=env,timeout=float(settings.get('timeout_seconds',300)),capture_output=True,text=True,encoding='utf8',errors='replace')
            if proc.returncode!=0:raise RuntimeError(f'E2E worker failed: {proc.stderr[-4000:]}')
            with open(td/'out.json',encoding='utf8') as f:result=json.load(f)
            trace=result['trace'];trace.update(elapsed_seconds=time.monotonic()-start,stdout_tail=proc.stdout[-2000:],stderr_tail=proc.stderr[-2000:])
            return result['proposals'],trace
    return solve


def execute(manifest,out):
    manifest=Path(manifest).resolve();root=manifest.parent;out=Path(out).resolve()
    spec=json.loads(manifest.read_text(encoding='utf8'));out.mkdir(parents=True,exist_ok=False)
    if spec.get('data_provenance')!='frozen_development_only':raise ValueError('explicit development provenance required')
    # Caller must verify Bank provenance; hashes alone cannot prove fold independence.
    if not spec.get('bank_prediction_provenance'):raise ValueError('record Bank prediction provenance')
    coords=spec['coordinates'];names=[c['id'] for c in coords]
    if not coords or len(set(names))!=len(names):raise ValueError('unique coordinate IDs required')
    arms=spec['arms'];e2e=make_e2e(spec.get('e2e'),root)
    if not arms or set(arms)-ARMS.keys():raise ValueError('invalid registered arms')
    from hypothesis_mvp.discovery import r2_structural_analysis as core
    from hypothesis_mvp.pcpi.reference import expanded_formula_basis as compiler
    from hypothesis_mvp.discovery import exploration_runtime as legacy
    source_paths=[Path(__file__),Path(__file__).with_name('r2_e2e_worker.py'),Path(core.__file__),Path(compiler.__file__),Path(legacy.__file__)]
    write(out/'RUN_MANIFEST.json',{'manifest_sha256':file_hash(manifest),'manifest':spec,'api_calls':0,'source_sha256':{p.name:file_hash(p) for p in source_paths},'numpy_version':np.__version__})
    snapshots=[]
    for i,c in enumerate(coords):
        fit=load_block(c['fit'],'fit',c['bank_id'],root)
        cfg=Config(**{**spec.get('config',{}),'seed':int(c['seed'])})
        if ('calibration' in c)!=('selection' in c):raise ValueError('both explicit calibration and selection are required')
        blocks=(fit,load_block(c['calibration'],'calibration',c['bank_id'],root),load_block(c['selection'],'selection',c['bank_id'],root)) if 'calibration' in c else split_fit(fit,cfg.seed)
        # R1 context is development-only and NOT a learned search signal.
        r1=None
        if 'r1_brief' in c:
            if c['r1_brief'].get('source_role')!='fit_only':raise ValueError('R1 brief must come from fit only, not diagnosis')
            rp=(root/c['r1_brief']['path']).resolve()
            if file_hash(rp)!=c['r1_brief']['sha256']:raise ValueError('R1 file hash mismatch')
            r1={'source_sha256':c['r1_brief']['sha256'],'brief':json.loads(rp.read_text(encoding='utf8'))}
        frozen=run_search(*blocks,config=cfg,arms=arms,parent_expr=c.get('parent_expression'),bank_expr=c.get('bank_expression'),e2e=e2e,r1_context=r1)
        folder=out/f'coordinate_{i:04d}';folder.mkdir();write(folder/'SELECTIONS_FROZEN.json',frozen);write(folder/'S2_EVIDENCE.json',evidence_report(frozen))
        snapshots.append((c,blocks,folder,frozen['freeze_hash']))
    write(out/'ALL_SELECTIONS_FROZEN.json',{'coordinate_ids':names,'freeze_hashes':[x[3] for x in snapshots]})
    results=[]
    # Diagnosis targets are read only after all coordinate selections freeze.
    for c,blocks,folder,h in snapshots:
        frozen=json.loads((folder/'SELECTIONS_FROZEN.json').read_text(encoding='utf8'))
        if frozen['freeze_hash']!=h:raise ValueError('freeze changed on disk')
        diag=load_block(c['diagnosis'],'diagnosis',c['bank_id'],root)
        r=evaluate_frozen(frozen,diag,development_blocks=blocks);write(folder/'DIAGNOSIS.json',r)
        results.append({'id':c['id'],'task':c['task'],'seed':c['seed'],**r})
    # Task-equal summaries; no treating correlated seeds as independent tasks.
    summary={}
    for arm in arms:
        rows=[r for r in results if r['arms'][arm]['status']=='evaluated'];tasks={}
        for r in rows:
            a=r['arms'][arm];tasks.setdefault(r['task'],[]).append(a)
        fields=('relative_mse_gain','fixed_bank_mixture_logscore_gain')
        metrics={}
        for field in fields:
            vals={t:float(np.mean([a[field] for a in ar if a[field] is not None])) for t,ar in tasks.items() if any(a[field] is not None for a in ar)}
            metrics[field]={'task_means':vals,'available_case_task_equal_mean':float(np.mean(list(vals.values()))) if vals else None}
        hints={}
        for r in results:
            h=r['arms'][arm]['analysis_hint']
            if h['status']=='evaluated':hints.setdefault(r['task'],[]).append(h['relative_mse_gain'])
        hint_means={t:float(np.mean(v)) for t,v in hints.items()}
        summary[arm]={'analysis_hint_task_means':hint_means,'analysis_hint_count':sum(len(v) for v in hints.values()),'evaluated':len(rows),'total':len(results),'metrics':metrics,'warning':'available-case only; compare matched coordinates and report all failures'}
    baseline=spec.get('comparison_baseline',arms[0])
    if baseline not in arms:raise ValueError('comparison baseline must be an arm')
    paired={}
    for arm in arms:
        if arm==baseline:continue
        contrasts=[]
        for r in results:
            a,b=r['arms'][arm],r['arms'][baseline]
            if a['status']!='evaluated' or b['status']!='evaluated':continue
            contrasts.append({'id':r['id'],'task':r['task'],'relative_mse_gain_delta':a['relative_mse_gain']-b['relative_mse_gain'],
              'logscore_gain_delta':None if a['fixed_bank_mixture_logscore_gain'] is None else a['fixed_bank_mixture_logscore_gain']-b['fixed_bank_mixture_logscore_gain']})
        pm={}
        for f in ('relative_mse_gain_delta','logscore_gain_delta'):
            groups={}
            for r in contrasts:
                if r[f] is not None:groups.setdefault(r['task'],[]).append(r[f])
            vals={t:float(np.mean(v)) for t,v in groups.items()}
            pm[f]={'task_means':vals,'task_equal_mean':float(np.mean(list(vals.values()))) if vals else None}
        hint_groups={};hint_rows=[]
        for r in results:
            a,b=r['arms'][arm]['analysis_hint'],r['arms'][baseline]['analysis_hint']
            if a['status']=='evaluated' and b['status']=='evaluated':
                v=a['relative_mse_gain']-b['relative_mse_gain'];hint_groups.setdefault(r['task'],[]).append(v);hint_rows.append({'id':r['id'],'task':r['task'],'delta':v})
        hm={t:float(np.mean(v)) for t,v in hint_groups.items()}
        paired[arm]={'analysis_hint_paired':{'matched':len(hint_rows),'rows':hint_rows,'task_means':hm,'task_equal_mean':float(np.mean(list(hm.values()))) if hm else None},'baseline':baseline,'matched':len(contrasts),'total':len(results),'metrics':pm,'rows':contrasts}
    failures=sum(a['status']=='backend_failed' for r in results for a in r['arms'].values())
    result={'status':'COMPLETED_WITH_BACKEND_FAILURES' if failures else 'COMPLETED_DEVELOPMENT','backend_failed_arms':failures,'api_calls':0,'coordinate_count':len(results),'summary':summary,'paired_comparisons':paired,'coordinates':results,'scientific_claim':'NOT_ESTABLISHED'}
    write(out/'RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);args=p.parse_args();r=execute(args.manifest,args.output);print(json.dumps(r['summary'],indent=2,ensure_ascii=False))
if __name__=='__main__':main()
