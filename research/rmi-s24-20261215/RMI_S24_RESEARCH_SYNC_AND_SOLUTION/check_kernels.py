"""Run correctness fixtures against a pinned original RMI v9.3 directory.

Usage: python check_kernels.py --core <original extracted v9.3> --out <new JSON>
No scientific dataset, candidate reference file or official split is read.
Fixed known skeletons below are ONLY mathematical implementation fixtures.
"""
import argparse,sys,hashlib,json,math
from pathlib import Path
import numpy as np
from context_kernel import profile,bounded_tangent_gain,two_by_two_credit,calibrate_profile

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--core",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise FileExistsError(a.out)
    m=json.loads((Path(__file__).resolve().parent/"CORE_SHA256SUMS.json").read_text(encoding="utf-8"))
    assert len(m)==717 and all(sha(a.core/k)==v for k,v in m.items())
    sys.path.insert(0,str(a.core))
    import conditioned_induction as ci
    examples=[("sin(x0+x1*x2)",3,True,True),("exp(-x0*x1)",2,True,True),
      ("1/(1+(x0-x1)**2)",2,True,True),("log(1+(x0*x1)**2)",2,True,True),
      ("sin(0.73*x0+1.21*x1)",2,True,True),("x0/x1",2,False,True),
      ("1/(1+x0*x0)",1,False,True),("1/(1+x0**2)",1,True,True),
      ("sqrt(x0**2+x1**2)",2,True,True),("log(x0+x1)",2,False,True)]
    proofs=[]
    for e,n,u,d in examples:
        s=ci.proof_on(e,ci.universal(n));t=ci.proof_on(e,tuple((1,) for _ in range(n)))
        assert (s["status"]=="PROVEN_ON_DOMAIN")==u
        assert (t["status"]=="PROVEN_ON_DOMAIN")==d
        proofs.append({"expression":e,"nodes":ci.parse(e,n)[1],"universal":s,"positive":t})
    rng=np.random.default_rng(20261215);X=rng.uniform(-1.5,1.5,(150,2))
    # Fixed syntax fixtures, never used for task-specific generation.
    # Test the tangent kernel against the exact LINEARIZED constrained LS.
    A=np.column_stack([np.ones(len(X)),np.sin(X[:,0])])
    y=0.2+0.7*np.sin(X[:,0]+0.18*X[:,1])
    b=profile(A,y);d=b["coef"][1]*np.cos(X[:,0])*X[:,1]
    tg=bounded_tangent_gain(A,y,d,.05)
    eta=tg["eta"]
    exact=b["sse"]-profile(A,y-eta*d)["sse"]
    assert math.isclose(tg["gain"],exact,rel_tol=1e-9,abs_tol=1e-12)
    # Actual nonlinear edit need not equal its linear approximation.
    actual=b["sse"]-profile(np.column_stack([np.ones(len(X)),np.sin(X[:,0]+eta*X[:,1])]),y)["sse"]
    assert bounded_tangent_gain(A,y,np.zeros(len(y)),.05)["status"]=="LOCAL_DIRECTION_UNRESOLVED"
    assert bounded_tangent_gain(A,y,A[:,0],.05)["status"]=="LOCAL_DIRECTION_UNRESOLVED"
    # Counterexample: both favored diagonal cells receive identical credit
    # even though their absolute gains can differ enormously.
    G=np.array([[10.,1.],[1.,.1]])
    R=two_by_two_credit(G)
    assert np.allclose(R.mean(axis=0),0) and np.allclose(R.mean(axis=1),0)
    assert R[0,0]>0 and math.isclose(R[0,0],R[1,1])
    # Demonstrate fixed known-skeleton calibration only. True constants are
    # chosen by an independent fixture RNG, never read by calibrate_profile.
    true=rng.uniform(.55,1.45,2)
    target=0.25+0.9*np.sin(true[0]*X[:,0]+true[1]*X[:,1])
    def expr(t):return f"sin(({t[0]:.17g})*x0+({t[1]:.17g})*x1)"
    def certificate(t):return ci.proved(expr(t),ci.universal(2))
    def builder(t):
        return np.column_stack([np.ones(len(X)),ci.pred(expr(t),X)])
    fixed=profile(builder(np.array([1.,1.])),target)["sse"]/len(X)
    fit=calibrate_profile(builder,certificate,target,[(.1,2.),(.1,2.)],[[.5,.5],[1.,1.]],240)
    assert fit["best"] is not None and fit["calls"]<=240
    best=fit["best"];assert best["mse"]<1e-10 and certificate(best["theta"])
    assert all(sha(a.core/k)==v for k,v in m.items())
    result={"status":"PASS_CORRECTNESS_ONLY","core_files_unchanged":717,"proof_fixtures":proofs,
       "linearized_tangent":{"predicted_gain":tg["gain"],"explicit_linearized_refit_gain":exact,"actual_nonlinear_refit_gain":actual,"step":eta},
       "local_zero_and_collinear_direction":"PASS","interaction_counterexample":{"G":G.tolist(),"credit":R.tolist()},
       "fixed_skeleton_parameter_fixture":{"fixed_mse":fixed,"calibrated_mse":best["mse"],"objective_calls":fit["calls"],"fitted_theta":best["theta"].tolist(),"fixture_theta":true.tolist(),"rejections":fit["rejections"]},
       "new_benchmark_experiments":0,"full_recursive_search_implemented":False}
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="proof_fixtures"},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
