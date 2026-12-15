"""Local worker for trusted PySR or official SR4MDL. Only numeric fit payload.
No benchmark demo, dataset name, ground truth, validation or provider access.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as im
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from hypothesis_mvp.discovery import bcsc_solver_upgrade as core
from hypothesis_mvp.discovery import r2_structural_analysis as r2


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()


def source_sha(root):
    """Hash actual Python source, not just a nominal commit. No data files read."""
    root=Path(root).resolve();pkg=root/'sr4mdl'
    if not pkg.is_dir() or not (pkg/'search/mcts.py').is_file():raise ValueError('SR4MDL source root invalid')
    files=sorted(p for p in pkg.rglob('*.py') if p.is_file())
    return r2.digest({str(p.relative_to(root)).replace('\\','/'):file_sha(p) for p in files})


def versions(*names):
    out={}
    for name in names:
        try:out[name]=im.version(name)
        except im.PackageNotFoundError:out[name]='not_available'
    return out


def solve_pysr(req,regressor_class=None):
    X,y,a,b,lp=core.validate_request(req)
    if req['backend']!='pysr':raise ValueError('wrong worker')
    runtime={}
    import_seconds = None
    if regressor_class is None:
        started = time.monotonic()
        print('PySR phase: import', file=sys.stderr, flush=True)
        from pysr import PySRRegressor, jl
        import_seconds = time.monotonic() - started
        regressor_class=PySRRegressor
        # Metadata only; support for the local runtime is established by the actual smoke gate.
        for label,expr in [('julia','string(VERSION)'),('symbolicregression','string(Base.pkgversion(SymbolicRegression))')]:
            try:runtime[label]=str(jl.seval(expr))
            except Exception:runtime[label]='unavailable'
    import sympy as sp
    unary=list(req['unary']);extra={}
    if 'positive_cbrt' in unary:
        unary[unary.index('positive_cbrt')]='positive_cbrt(x) = x < zero(x) ? oftype(x, NaN) : cbrt(x)'
        extra['positive_cbrt']=lambda x:x**sp.Rational(1,3)
    # No extra feature columns, batching, warm start, feature selection or denoising.
    # Full loss includes exact affine shell; no inverse division for PySR.
    opts={**req['limits'],'binary_operators':list(req['binary']),'unary_operators':unary,
          'tournament_selection_n':min(15, req['limits']['population_size']-1),
          'loss_function':core.julia_loss(req),'loss_scale':'linear','model_selection':'accuracy',
          'parallelism':'serial','deterministic':True,'random_state':req['seed'],
          'precision':64,'batching':False,'warm_start':False,'denoise':False,'select_k_features':None,
          'parsimony':0.,'optimizer_algorithm':'NelderMead','print_precision':17,
          'progress':False,'verbosity':0,'update':False,'extra_sympy_mappings':extra,
          'output_directory':str(Path.cwd()/'pysr_outputs'),'input_stream':'devnull'}
    if '^' in req['binary']:opts['constraints']={'^':(-1,1)}
    start=time.monotonic();model=regressor_class(**opts)
    names=[f'x{i}' for i in range(X.shape[1])]
    print('PySR phase: fit', file=sys.stderr, flush=True)
    model.fit(X.copy(),y.copy(),variable_names=names)
    fit_seconds = time.monotonic() - start
    print('PySR phase: export', file=sys.stderr, flush=True)
    table=model.equations_
    # All returned Hall-of-Fame rows up to registered export cap, ordered by complexity.
    # Actual evaluation count is not inferred from number of rows or max_evals.
    inds=list(table.sort_values('complexity',kind='stable').index)
    candidates=[]
    for idx in inds[:req['export_cap']]:
        row={'source_index':int(idx)}
        try:
            row['expression']=str(model.sympy(index=int(idx)))
            p=np.asarray(model.predict(X.copy(),index=int(idx)),float).reshape(-1)
            loss=float(table.loc[idx,'loss'])
            if p.shape!=(len(X),) or not np.isfinite(p).all() or not math.isfinite(loss):raise ValueError('nonfinite backend result')
            row.update(prediction=p.tolist(),search_loss=loss,upstream_complexity=int(table.loc[idx,'complexity']))
            core.verify_export(req,row)
        except Exception as e:
            row.pop('prediction',None);row.pop('search_loss',None);row['error']=f'{type(e).__name__}: {e}'
        candidates.append(row)
    return {'request_hash':r2.digest(req),'candidates':candidates,'metadata':{'backend':'pysr','objective':req['objective'],
        'exact_custom_loss':True,'implicit_affine_template':True,'feature_count':X.shape[1],
        'backend_versions':{**versions('pysr','juliacall','numpy','sympy'),**runtime},'elapsed_seconds':time.monotonic()-start,
        'import_seconds':import_seconds,'fit_seconds':fit_seconds,
        'configured_limits':req['limits'],'actual_expression_evaluations':None,
        'hall_of_fame_count':len(inds),'exported_count':len(candidates),'export_truncated':len(inds)>len(candidates),
        'prediction_verification_note':'predict may use exported evaluator; independent backend loss also cross-checked',
        'loss_sha256':hashlib.sha256(opts['loss_function'].encode()).hexdigest()}}


def solve_sr4mdl(req,root,checkpoint,checkpoint_sha256,source_sha256,device, trusted=False):
    X,y,a,b,lp=core.validate_request(req)
    if req['backend']!='sr4mdl':raise ValueError('wrong worker')
    if not trusted:raise ValueError('explicit trusted checkpoint required (pickle-bearing upstream weights)')
    root=Path(root).resolve();checkpoint=Path(checkpoint).resolve()
    if source_sha(root)!=source_sha256:raise ValueError('SR4MDL source hash mismatch')
    if file_sha(checkpoint)!=checkpoint_sha256:raise ValueError('SR4MDL checkpoint hash mismatch')
    if X.shape[1]>10:raise ValueError('official MDLformer max_var=10')
    if device not in ('cpu','cuda'):raise ValueError('device must be explicit cpu or cuda')
    z=(y-a)/b
    if not np.isfinite(z).all():raise ValueError('nonfinite inverse target')
    sys.path.insert(0,str(root))
    import torch
    import nd2py as nd
    from nd2py.utils import AttrDict, init_logger, seed_all
    from sr4mdl.env import Tokenizer
    from sr4mdl.search import MCTS4MDL
    from sr4mdl.model import MDLformer
    import sr4mdl
    # Verify import comes from the registered source checkout (namespace packages too).
    origin=Path(sys.modules['sr4mdl.search.mcts'].__file__).resolve()
    if not origin.is_relative_to(root):raise ValueError('unexpected SR4MDL import source')
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    init_logger('sr4mdl',exp_name='bcsc_numeric_worker',info_level='note')
    seed_all(req['seed']);start=time.monotonic()
    model_args=AttrDict(dropout=0.0,d_model=512,d_input=64,d_output=512,n_TE_layers=8,max_var=10,
        max_len=50,max_param=5,uniform_sample_number=200,device=device)
    tokenizer=Tokenizer(-100,100,4,10)
    # The upstream regressor uses weights_only=False. Only explicitly authorized, hash-pinned local files are loaded.
    state=torch.load(str(checkpoint),map_location=device,weights_only=False)
    model=MDLformer(model_args,state['xy_token_list'])
    model.load(state['xy_encoder'],state['xy_token_list'],strict=True);model.eval()
    # Frozen operator language from the official regressor, not from any task truth.
    binary=['Mul','Div','Add','Sub'];unary=['Sqrt','Cos','Sin','Pow2','Pow3','Exp','Log','Inv','Neg']
    est=MCTS4MDL(tokenizer=tokenizer,model=model,**req['limits'],binary=binary,unary=unary,
        leaf=[nd.Number(1.),nd.Number(2.),nd.Number(float(np.pi))],const_range=None,keep_vars=True,
        normalize_y=False,normalize_all=False,remove_abnormal=True,train_eval_split=.25,
        sample_num=len(X),random_state=req['seed'])
    data={f'x{i}':X[:,i].copy() for i in range(X.shape[1])}
    est.fit(data,z.copy(),use_tqdm=False)
    candidates=[]
    if est.eqtree is not None:
        row={}
        try:
            row['expression']=est.eqtree.to_str(number_format='.17g')
            # Do NOT use predict(), which the upstream code sanitizes for nonfinite values.
            pred=np.broadcast_to(np.asarray(est.eqtree.eval(data),float),(len(X),)).copy()
            if not np.isfinite(pred).all():raise ValueError('original SR4MDL tree has nonfinite values')
            row['prediction']=pred.tolist();core.verify_export(req,row)
        except Exception as e:
            row.pop('prediction',None);row['error']=f'{type(e).__name__}: {e}'
        candidates.append(row)
    return {'request_hash':r2.digest(req),'candidates':candidates,'metadata':{'backend':'sr4mdl','objective':'official_MDL_point_target',
        'bank_loss_supported':False,'point_target':'(y-a)/b','pool_scope':'official final eqtree only; not complete internal search pool',
        'source_sha256':source_sha256,'checkpoint_sha256':checkpoint_sha256,'device':device,
        'backend_versions':versions('torch','nd2py','numpy'),'configured_limits':req['limits'],'actual_mcts_iterations':len(est.records),
        'actual_expression_evaluations':None,'binary':binary,'unary':unary,'elapsed_seconds':time.monotonic()-start}}


def main():
    p=argparse.ArgumentParser();p.add_argument('--input');p.add_argument('--output');p.add_argument('--sr4mdl-root')
    p.add_argument('--checkpoint');p.add_argument('--checkpoint-sha256');p.add_argument('--source-sha256');p.add_argument('--device',default='cpu')
    p.add_argument('--trusted-checkpoint',action='store_true');p.add_argument('--fingerprint',action='store_true');args=p.parse_args()
    if args.fingerprint:
        if not args.sr4mdl_root or not args.checkpoint:p.error('fingerprint needs source and checkpoint')
        print(json.dumps({'source_sha256':source_sha(args.sr4mdl_root),'checkpoint_sha256':file_sha(args.checkpoint)},indent=2));return
    if not args.input or not args.output:p.error('input and output required')
    req=json.loads(Path(args.input).read_text(encoding='utf8'));core.validate_request(req)
    if req['backend']=='pysr':out=solve_pysr(req)
    else:out=solve_sr4mdl(req,args.sr4mdl_root,args.checkpoint,args.checkpoint_sha256,args.source_sha256,args.device,args.trusted_checkpoint)
    with Path(args.output).open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,allow_nan=False)

if __name__=='__main__':main()
