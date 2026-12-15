"""Synthetic fixtures only. No benchmark loaders or reference inputs."""
import ast
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
import warnings

for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
from scipy.optimize import least_squares

H=Path(__file__).resolve().parent
CORE=H.parent/'rmi_reciprocal_repair_20261215'/'corrected'
sys.path.insert(0,str(CORE))
sys.path.insert(0,str(H.parent/'rmi_s24_20261215'/'RMI_S24_RESEARCH_SYNC_AND_SOLUTION'))
import external_declared_runner as core
from support_search import render
from context_kernel import profile

LIMIT=(-2.5, 2.5)
STARTS=((1.,0.),(0.8,0.1),(1.5,0.3))
CASES=dict(sine=('sin({a}*x0+{b}*x1)','x2',(1.7,0.4),(.2,1.3)),
           exponential=('exp({a}*x0*x1)','x2**2',(-.8,),(.3,1.0)))
# In each entry the output terms are [residual head, mapped carrier].
def expression(case,theta):
    outer,head,_,_=CASES[case]
    params={k:repr(float(v)) for k,v in zip('ab',theta)}
    return (head,outer.format(**params))

def matrix(case,theta,X,domain):
    terms=expression(case,theta)
    for t in terms:
        if not core.proved(t,domain):
            raise ValueError('NOT_PROVEN')
    values=np.column_stack([core.pred(t,X) for t in terms])
    if not np.isfinite(values).all():
        raise ValueError('NUMERIC_FAILURE')
    return values

def solve(case,X,y,domain):
    n=len(CASES[case][2])
    events=[]
    def residual(theta):
        events.append(tuple(map(float,theta)))
        return profile(matrix(case,theta,X,domain),y)['residual']
    fits=[least_squares(residual,start[:n],bounds=LIMIT, max_nfev=60,
                       ftol=1e-11,xtol=1e-11,gtol=1e-11) for start in STARTS]
    winner=min(fits,key=lambda r:r.cost)
    A=matrix(case,winner.x,X,domain)
    p=profile(A,y)
    formula=render(expression(case,winner.x),p['coef'])
    tree,nodes,_=core.parse(formula,X.shape[1])
    assert nodes<=20 and core.proved(formula,domain)
    np.testing.assert_allclose(core.evaluator(tree,X),A@p['coef'],rtol=1e-10,atol=1e-11)
    return dict(theta=winner.x.tolist(),beta=p['coef'].tolist(),fit_sse=p['sse'],formula=formula,
                nodes=nodes,designs=len(events)+1,svd=len(events)+1,optimizer_calls=len(fits),
                profile_jacobian_condition=float(np.linalg.cond(winner.jac)))

def available_memory():
    info=ctypes.create_string_buffer(64)
    ctypes.c_ulong.from_buffer(info).value=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        raise ctypes.WinError()
    return ctypes.c_uint64.from_buffer(info,16).value

def guard_test():
    denied = {'reference','answer','id','ood'}
    attempts=[]
    def hook(event,args):
        if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
            name=Path(os.fsdecode(args[0])).stem.lower()
            if name in denied:
                attempts.append(name)
                raise PermissionError('role denied in fixture')
    sys.addaudithook(hook)
    for stem in sorted(denied):
        try:
            with open(stem+'.json','rb'):
                pass
        except PermissionError:
            continue
        raise AssertionError('guard allowed fixture path')
    assert set(attempts)==denied
    print(json.dumps(dict(status='PASS',denied=attempts,scope='Python audit fixture only')))

def verify_case(case):
    rng=np.random.default_rng(901)
    D=core.universal(3)
    X=rng.uniform(-1.1,1.1,size=(125,3))
    _,_,theta,beta=CASES[case]
    y=matrix(case,theta,X,D)@beta
    fit=solve(case,X,y,D)
    assert fit['fit_sse']<1e-12
    n=len(theta)
    bounds=([LIMIT[0]]*n+[-np.inf]*2,[LIMIT[1]]*n+[np.inf]*2)
    joint=least_squares(lambda p:y-matrix(case,p[:n],X,D)@p[n:],
                        [*STARTS[0][:n],.1,1.],bounds=bounds,max_nfev=300)
    np.testing.assert_allclose(joint.cost*2,fit['fit_sse'],rtol=0,atol=1e-12)
    # Add deterministic noise to make independent folds yield distinct estimates.
    noisy=y+rng.normal(0,.02,len(y))
    tags=rng.permutation(len(X))%5
    oof=np.empty(len(y))
    folds=[]
    for k in range(5):
        train=tags!=k
        f=solve(case,X[train],noisy[train],D)
        f_again=solve(case,X[train],noisy[train].copy(),D)
        assert f==f_again
        oof[~train]=core.pred(f['formula'],X[~train])
        folds.append(dict(f,fit_rows=int(train.sum()),held_rows=int((~train).sum())))
    assert len({tuple(f['theta']) for f in folds})==5
    return dict(fit=fit,joint_sse=float(joint.cost)*2,folds=folds,oof_sse=float(np.sum((oof-noisy)**2)))

def main():
    if '--guard-probe' in sys.argv:
        guard_test()
        return
    tic=time.perf_counter();cpu=time.process_time()
    D=core.universal(2);positive=((1,),(1,))
    tests=[
        ('positive_fraction','(x0+x1)**0.75',positive,True),
        ('universal_fraction','(x0+x1)**0.75',D,False),
        ('nonzero_denominator','x0/(1+x1**2)',D,True),
        ('unproven_denominator','x0/(1-x1**2)',D,False),
        ('negative_root','sqrt(-1-x0**2)',D,False),
    ]
    domain={}
    for name,e,d,expected in tests:
        actual=core.proof_on(e,d)
        assert (actual['status']=='PROVEN_ON_DOMAIN')==expected
        domain[name]=actual
    truth_states=['UNKNOWN','NOT_PROVEN','UNSUPPORTED','NUMERIC_FAILURE','HIT']
    assert [s=='HIT' for s in truth_states]==[False]*4+[True]
    proc=subprocess.run([sys.executable,'-B',__file__,'--guard-probe'],check=True,
                        text=True,capture_output=True,timeout=30)
    cases={name:verify_case(name) for name in CASES}
    result=dict(status='PASS_FIXTURES_ONLY',cases=cases,domain=domain,guard_probe=json.loads(proc.stdout),
                gap='Production generator process isolation and baseline-union runner have not been exercised.',
                resources=dict(wall=time.perf_counter()-tic,cpu=time.process_time()-cpu,
                               available_bytes=available_memory(),candidate_fixtures=2))
    with (H/'FIXTURE_RESULTS.json').open('x',encoding='utf8') as f:json.dump(result,f,indent=2)
    print('PASS',[(a,b['fit']['fit_sse'],b['fit']['nodes']) for a,b in cases.items()],result['resources'])
if __name__=='__main__':main()
