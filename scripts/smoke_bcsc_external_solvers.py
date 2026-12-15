"""Real-backend gate. Synthetic numeric observations, no hidden benchmark access.
Fails closed if actual dependency, export or search loss is invalid.
"""
from pathlib import Path
import argparse,json,sys
import numpy as np
from hypothesis_mvp.discovery import bcsc_solver_upgrade as c,r2_structural_analysis as r
from run_bcsc_solver_upgrade import make_external
from run_r2_structural_analysis import write
from bcsc_external_solver_worker import source_sha,file_sha


def smoke(output,backends,*,pysr_profile='standard'):
    if pysr_profile not in ('standard', 'minimum'):
        raise ValueError('unknown PySR smoke profile')
    minimum = pysr_profile == 'minimum'
    pysr_limits = {'max_evals':100, 'niterations':1, 'populations':1, 'population_size':20,
                   'ncycles_per_iteration':1, 'maxsize':7} if minimum else {
                       'max_evals':4000,'niterations':10,'populations':3,'population_size':20,
                       'ncycles_per_iteration':25,'maxsize':15}
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False)
    solve=make_external(backends,Path.cwd());rng=np.random.default_rng(4401)
    X=rng.uniform(.3,4.,(12 if minimum else 48,2));a=X[:,0];b=.5+X[:,1];y=a+b*np.sin(X[:,0]);lp=r.logpdf(y,a,1.3)
    records=[]
    for backend in backends:
        for mode in (('ordinary','bank') if backend=='pysr' else ('ordinary',)):
            req={'backend':backend,'objective':mode,'X':X.tolist(),'y':y.tolist(),'a':a.tolist(),'b':b.tolist(),
                'bank_logp':lp.tolist(),'sigma':1.3,'alpha':.2,'seed':4401,
                'limits':pysr_limits if backend=='pysr' else
                          {'n_iter':20,'child_num':10,'n_playout':10,'d_playout':3,'max_len':15},
                'binary':['+','-','*','/'],'unary':['sin','cos','square','sqrt','positive_cbrt'],'export_cap':24,'node_cap':80}
            row={'backend':backend,'mode':mode,'request_hash':r.digest(req),'status':'FAILED',
                 'limits': req['limits'], 'input_rows':len(X)}
            try:
                reply=solve(req);row['reply']=reply;verified=[]
                for record in reply['candidates']:
                    if record.get('error'):continue
                    text,loss,error=c.verify_export(req,record);verified.append({'expression':text,'loss':loss,'max_abs_error':error})
                row['verified']=verified
                if not verified:raise RuntimeError('no verified solver export; inspect returned rejections')
                row['status']='PASSED'
            except Exception as e:row['reason']=f'{type(e).__name__}: {e}'
            records.append(row)
            write(out/f'{backend}_{mode}.json', row)
            print(f'{backend} {mode}: {row["status"]}', flush=True)
    result={'status':'PASSED' if all(r['status']=='PASSED' for r in records) else 'FAILED','scope':'actual backend compatibility only; synthetic observations; no discovery advantage claimed','pysr_profile':pysr_profile,'records':records,'provider_calls':0}
    write(out/'SMOKE_RESULT.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--pysr-python');p.add_argument('--sr4mdl-python')
    p.add_argument('--sr4mdl-root');p.add_argument('--checkpoint');p.add_argument('--trusted-checkpoint',action='store_true');p.add_argument('--device',default='cpu');p.add_argument('--timeout-seconds',type=float,default=600)
    p.add_argument('--pysr-profile', choices=('standard', 'minimum'), default='standard')
    p.add_argument('--pysr-julia')
    p.add_argument('--pysr-julia-project')
    a=p.parse_args();backends={}
    if a.pysr_python:backends['pysr']={'python':a.pysr_python,'timeout_seconds':a.timeout_seconds}
    if a.pysr_julia or a.pysr_julia_project:
        if a.pysr_python or not (a.pysr_julia and a.pysr_julia_project):
            p.error('choose a PySR Python or supply both native Julia and its project')
        backends['pysr']={'transport':'native_symbolicregression_jl', 'julia':a.pysr_julia,
                          'julia_project':a.pysr_julia_project, 'timeout_seconds':a.timeout_seconds}
    if a.sr4mdl_python:
        if not (a.sr4mdl_root and a.checkpoint and a.trusted_checkpoint):p.error('SR4MDL needs explicit source, checkpoint and trust approval')
        backends['sr4mdl']={'python':a.sr4mdl_python,'upstream_root':a.sr4mdl_root,'checkpoint':a.checkpoint,
            'checkpoint_sha256':file_sha(a.checkpoint),'source_sha256':source_sha(a.sr4mdl_root),'trusted_checkpoint':True,
            'device':a.device,'timeout_seconds':a.timeout_seconds}
    if not backends:p.error('select actual backend Python')
    result=smoke(a.output,backends,pysr_profile=a.pysr_profile);print(json.dumps({'status':result['status'],'result':str(Path(a.output)/'SMOKE_RESULT.json')},indent=2))
    return 0 if result['status']=='PASSED' else 1
if __name__=='__main__':sys.exit(main())
