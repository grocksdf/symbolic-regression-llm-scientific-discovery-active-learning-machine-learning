"""S2.4 proposed numerical kernels, correctness-only, not a benchmark solver.

The caller owns a whitelisted AST grammar, source-backed domain contract,
proof of each concrete candidate, and fit-only data. No task identity,
reference, selection or test reader. The tangent estimate is a local
linearized joint least-squares gain, NOT a certificate of nonlinear gain.
"""
import numpy as np

RCOND=1e-11
def profile(A,y):
    A=np.asarray(A,dtype=float);y=np.asarray(y,dtype=float)
    if A.ndim!=2 or y.shape!=(len(A),) or not 0<A.shape[1]<=len(A):
        raise ValueError("design shape")
    if not np.isfinite(A).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite design")
    m=np.max(np.abs(A),axis=0)
    if np.any(m<=0):raise ValueError("zero column")
    B=A/m
    norm=np.linalg.norm(B,axis=0)
    U,s,Vt=np.linalg.svd(B/norm,full_matrices=False)
    if s[-1]<=RCOND*s[0]:raise ValueError("rank unresolved")
    c=(Vt.T@((U.T@y)/s))/norm/m
    pred=A@c
    if not np.isfinite(c).all() or not np.isfinite(pred).all():
        raise ValueError("nonfinite profile")
    r=y-pred
    return {"coef":c,"residual":r,"Q":U,"sse":float(r@r),
            "scaled_condition":float(s[0]/s[-1])}

def bounded_tangent_gain(A,y,d,trust_radius):
    """Solve min_{|eta|<=radius, delta_b} ||r-A delta_b-eta d||^2.

    d is the full OUTPUT tangent per unit eta, not the raw subtree.
    Caller must validate proposed nonlinear edits independently.
    """
    b=profile(A,y);d=np.asarray(d,float)
    if d.shape!=b["residual"].shape or not np.isfinite(d).all():
        raise ValueError("invalid tangent")
    if not np.isfinite(trust_radius) or trust_radius<=0:
        raise ValueError("invalid trust radius")
    Q=b["Q"];r=b["residual"];z=d-Q@(Q.T@d)
    dd=float(d@d);zz=float(z@z);rz=float(r@z)
    if not all(np.isfinite([dd,zz,rz])):raise ValueError("nonfinite tangent score")
    if dd==0 or zz<=RCOND**2*dd:
        return {"status":"LOCAL_DIRECTION_UNRESOLVED","eta":0.,"gain":0.}
    eta=float(np.clip(rz/zz,-trust_radius,trust_radius))
    gain=float(2*eta*rz-eta*eta*zz)
    return {"status":"LINEARIZED_GAIN","eta":eta,"gain":max(gain,0.),
            "projected_direction_energy":zz,"baseline_sse":b["sse"]}

def two_by_two_credit(G):
    """Balanced 2x2 interaction contrast; descriptive, not a search theorem."""
    G=np.asarray(G,float)
    if G.shape!=(2,2) or not np.isfinite(G).all():raise ValueError("incomplete table")
    return G-G.mean(axis=0,keepdims=True)-G.mean(axis=1,keepdims=True)+G.mean()

def calibrate_profile(builder,certificate,y,bounds,starts,max_calls):
    """Prototype bounded multistart variable projection.

    builder(theta) -> numeric design. certificate(theta) must be a domain
    certificate for the concrete expression, NOT just finite fit values.
    The certificate is checked on every trial before builder is called.
    All objective attempts are charged, including proof/rank failures.
    Only best legal visited iterate is returned; no global-optimum claim.
    """
    from scipy.optimize import minimize
    y=np.asarray(y,float)
    if y.ndim!=1 or not np.isfinite(y).all() or max_calls<=0:
        raise ValueError("fit response or budget")
    bounds=np.asarray(bounds,float)
    if bounds.ndim!=2 or bounds.shape[1]!=2 or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):
        raise ValueError("bounds")
    calls=0;rejections={"domain":0,"numeric_or_rank":0,"bounds":0};best=None
    class Exhausted(Exception):pass
    def objective(t):
        nonlocal calls,best
        if calls>=max_calls:raise Exhausted()
        calls+=1
        t=np.asarray(t,float)
        if t.shape!=(len(bounds),) or not np.isfinite(t).all() or np.any(t<bounds[:,0]) or np.any(t>bounds[:,1]):
            rejections["bounds"]+=1;return 1e100
        if not certificate(t):
            rejections["domain"]+=1;return 1e100
        try:
            r=profile(builder(t),y)
            val=r["sse"]/len(y)
            if not np.isfinite(val):raise ValueError("loss")
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):
            rejections["numeric_or_rank"]+=1;return 1e100
        if best is None or val<best["mse"]:
            best={"theta":t.copy(),"coef":r["coef"].copy(),"mse":float(val)}
        return float(val)
    for start in starts:
        if calls>=max_calls:break
        start=np.asarray(start,float)
        if start.shape!=(len(bounds),) or not np.isfinite(start).all() or np.any(start<bounds[:,0]) or np.any(start>bounds[:,1]):
            raise ValueError("invalid start")
        try:
            minimize(objective,start,method="L-BFGS-B",bounds=[tuple(row) for row in bounds],
                     options={"maxiter":100,"ftol":1e-14,"gtol":1e-9})
        except Exhausted:break
    return {"best":best,"calls":calls,"rejections":rejections,
            "status":"LEGAL_ITERATE_FOUND" if best is not None else "NO_LEGAL_ITERATE"}
