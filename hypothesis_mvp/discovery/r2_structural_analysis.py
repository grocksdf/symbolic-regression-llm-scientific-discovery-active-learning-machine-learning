"""R2 development-only symbolic analysis. No provider calls, no admission.
RESTART-style augmented regression and a separate residual-repair variant.
All proposal/refit/calibration/selection happens before diagnosis is opened.
"""
from __future__ import annotations
import ast
import hashlib
import json
import math
import time
from dataclasses import dataclass, asdict, replace
from itertools import zip_longest, combinations
from types import SimpleNamespace
from typing import Callable
import numpy as np
from scipy.optimize import minimize_scalar

# Deliberately use the actual registered S3 support compiler. No protected
# division, abs(log), clipping or unregistered syntax is silently introduced.
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import (
    compile_fixed_formula_support, evaluate_fixed_formula_term, decode_fixed_formula_term,
)

VERSION = 'r2-development-v1'
FUNCTIONS = {k:getattr(np,k) for k in ('sin','cos','tanh','exp','log','sqrt','abs')}
FUNCTIONS['Abs'] = np.abs


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def _finite(a, shape, name):
    a = np.array(a, dtype=float, copy=True)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected finite shape {shape}')
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Block:
    X: np.ndarray
    y: np.ndarray
    bank: np.ndarray
    ids: tuple[str, ...]
    role: str
    bank_id: str
    parent: np.ndarray | None = None
    logp: np.ndarray | None = None

    def __post_init__(self):
        X = np.asarray(self.X)
        if X.ndim != 2 or X.shape[0] < 4 or X.shape[1] < 1:
            raise ValueError('block must be a nonempty 2D dataset with >=4 rows')
        if self.role not in {'fit','calibration','selection','diagnosis'}:
            raise ValueError('invalid data role; reporting/truth not permitted')
        if not isinstance(self.bank_id,str) or not self.bank_id.strip():
            raise ValueError('bank identity required')
        n,p = X.shape
        ids = tuple(self.ids)
        if len(ids)!=n or any(not isinstance(i,str) or not i for i in ids) or len(set(ids))!=n:
            raise ValueError('unique string row IDs required')
        object.__setattr__(self,'ids',ids)
        for name,shape in [('X',(n,p)),('y',(n,)),('bank',(n,)),('parent',(n,)),('logp',(n,))]:
            val = getattr(self,name)
            if name in {'parent','logp'} and val is None: continue
            object.__setattr__(self,name,_finite(val,shape,name))

    def identity(self):
        h = hashlib.sha256(canonical([self.role,self.bank_id,self.ids]).encode())
        for name in ('X','y','bank','parent','logp'):
            a = getattr(self,name)
            h.update(name.encode())
            if a is not None:
                h.update(str(a.shape).encode()); h.update(a.astype('<f8').tobytes())
        return h.hexdigest()


def split_fit(block: Block, seed: int):
    """Fixed 60/20/20 split of development fit; no diagnosis read."""
    if block.role != 'fit' or len(block.y)<20: raise ValueError('need >=20 fit rows')
    n=len(block.y); order=np.random.default_rng(seed).permutation(n)
    ncal=max(4,n//5); nsel=ncal
    def sub(idx,role):
        return Block(block.X[idx],block.y[idx],block.bank[idx],tuple(block.ids[i] for i in idx),role,block.bank_id,
                     None if block.parent is None else block.parent[idx],None if block.logp is None else block.logp[idx])
    return sub(order[:n-ncal-nsel],'fit'),sub(order[n-ncal-nsel:n-nsel],'calibration'),sub(order[-nsel:],'selection')


def validate_blocks(blocks, roles):
    if [b.role for b in blocks]!=list(roles): raise ValueError('unexpected data roles')
    if len({b.bank_id for b in blocks})!=1 or len({b.X.shape[1] for b in blocks})!=1:
        raise ValueError('Bank identity / dimensions differ')
    ids=[i for b in blocks for i in b.ids]
    if len(set(ids))!=len(ids): raise ValueError('role row IDs overlap')
    # Also reject identical complete labeled rows, even when IDs were changed.
    # Genuine duplicate observations can be grouped upstream into one role.
    seen=set()
    for b in blocks:
        rowkeys={tuple(r) for r in np.column_stack([b.X,b.y])}
        if seen & rowkeys: raise ValueError('identical labeled rows cross roles')
        seen.update(rowkeys)
    if len({b.logp is not None for b in blocks})!=1: raise ValueError('inconsistent density availability')


@dataclass(frozen=True)
class Config:
    seed: int = 4401
    proposal_cap: int = 32
    grammar_attempt_cap: int = 192
    beam_width: int = 6
    grammar_depth: int = 2
    top_k: int = 4
    alpha_max: float = 0.5
    noise_floor_relative: float = 1e-6
    tie_mse_relative: float = 0.01
    tie_logscore: float = 0.01
    family_policy: str = 'mixed'  # integer | fractional | mixed
    grammar_family_quota: int = 2
    max_input_points: int = 200

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.alpha_max,self.noise_floor_relative,self.tie_mse_relative,self.tie_logscore)):
            raise ValueError('nonfinite configuration')
        if not (1<=self.proposal_cap<=256 and 4<=self.grammar_attempt_cap<=4096 and 1<=self.beam_width<=32
                and self.grammar_depth in (1,2,3) and 1<=self.top_k<=self.proposal_cap
                and 0<self.alpha_max<=1 and 0<self.noise_floor_relative<=1
                and self.family_policy in {'integer','fractional','mixed'} and 1<=self.grammar_family_quota<=16
                and 4<=self.max_input_points<=2000 and self.tie_mse_relative>=0 and self.tie_logscore>=0):
            raise ValueError('invalid frozen R2 configuration')


def parse(text,n):
    if not isinstance(text,str) or not 0<len(text)<=4096: raise ValueError('expression length')
    tree=ast.parse(text,mode='eval').body
    if len(list(ast.walk(tree)))>256: raise ValueError('AST budget')
    def check(t):
        if isinstance(t,ast.Constant) and type(t.value) in (float,int):
            if not math.isfinite(float(t.value)): raise ValueError('nonfinite constant')
        elif isinstance(t,ast.Name) and t.id.startswith('x') and t.id[1:].isdigit() and t.id==f'x{int(t.id[1:])}' and int(t.id[1:])<n: pass
        elif isinstance(t,ast.UnaryOp) and type(t.op) in (ast.UAdd,ast.USub): check(t.operand)
        elif isinstance(t,ast.BinOp) and type(t.op) in (ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow):
            check(t.left);check(t.right)
        elif isinstance(t,ast.Call) and isinstance(t.func,ast.Name) and t.func.id in FUNCTIONS and len(t.args)==1 and not t.keywords: check(t.args[0])
        else: raise ValueError('unregistered syntax')
    check(tree);return tree


def evaluate(text,X):
    X=np.asarray(X,float); t=parse(text,X.shape[1])
    def ev(a):
        if isinstance(a,ast.Constant): return float(a.value)
        if isinstance(a,ast.Name): return X[:,int(a.id[1:])].copy()
        if isinstance(a,ast.UnaryOp): return ev(a.operand) * (-1 if isinstance(a.op,ast.USub) else 1)
        if isinstance(a,ast.Call): return FUNCTIONS[a.func.id](ev(a.args[0]))
        f={ast.Add:np.add,ast.Sub:np.subtract,ast.Mult:np.multiply,ast.Div:np.divide,ast.Pow:np.power}[type(a.op)]
        return f(ev(a.left),ev(a.right))
    with np.errstate(over='raise',divide='raise',invalid='raise',under='ignore'):
        out=np.broadcast_to(ev(t),(len(X),)).copy()
    if not np.isfinite(out).all(): raise ValueError('nonfinite prediction')
    return out


def substitute(text,d,parent_expr):
    tree=parse(text,d+1)
    class Replace(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id==f'x{d}':
                if parent_expr is None: raise ValueError('augmented feature has no verified x-only expression')
                return parse(parent_expr,d)
            return node
    return ast.unparse(Replace().visit(tree))


def _normalize_legacy(text,d):
    # Replace a complete token, not a substring. Legacy solver uses y_hat.
    import re
    return re.sub(r'\by_hat\b',f'x{d}',text)


def _design(tokens,X):
    cols=[np.ones(len(X)) if t=='intercept' else evaluate_fixed_formula_term(t,X) for t in tokens]
    return np.column_stack(cols)


def _render(tokens,beta,d):
    return ' + '.join(f'({float(c):.17g})*({"1" if t=="intercept" else decode_fixed_formula_term(t,d)})' for t,c in zip(tokens,beta))

def _fit_design(A,y):
    scale=np.linalg.norm(A,axis=0); scale=np.where(scale>0,scale,1.)
    beta=np.linalg.lstsq(A/scale,y,rcond=None)[0]/scale
    if not np.isfinite(beta).all(): raise ValueError('nonfinite coefficients')
    return beta


def _mse(y,p):
    v=float(np.mean((np.asarray(y)-np.asarray(p))**2))
    if not np.isfinite(v): raise ValueError('nonfinite squared error')
    return v


def logpdf(y,p,sigma):
    v=-0.5*((y-p)/sigma)**2-math.log(sigma)-0.5*math.log(2*math.pi)
    if not np.isfinite(v).all(): raise ValueError('nonfinite candidate density')
    return v


def mixture(logb,logg,alpha):
    if alpha==0:return logb.copy()
    if alpha==1:return logg.copy()
    return np.logaddexp(logb+math.log1p(-alpha),logg+math.log(alpha))


def calibrate_alpha(logb,logg,cap):
    """True proper-score gain for the restricted mixture (1-a) B + a g.
    Existing Bank is frozen, NOT a claim of full K+1 weight re-optimization.
    """
    fn=lambda a:-float(np.mean(mixture(logb,logg,a)-logb))
    res=minimize_scalar(fn,bounds=(0.,cap),method='bounded',options={'xatol':1e-10})
    if not res.success: raise RuntimeError('alpha optimization failed')
    return float(min([0.,cap,float(res.x)],key=lambda a:(fn(a),a)))


def _round_robin(groups):
    return [x for row in zip_longest(*groups.values()) for x in row if x is not None]


def grammar_backend(X,y,cfg):
    """Mixed family coverage + bounded residual-aware compositional beam.
    Search only on generation rows. Fit complete y models, not a diagnostic
    holdout. No truth-informed task branches and no protected domain tricks.
    """
    n,p=X.shape; rng=np.random.default_rng(cfg.seed)
    idx=rng.permutation(n); k=max(2,n//4); train,valid=idx[k:],idx[:k]
    groups={}
    def put(f,s):groups.setdefault(f,[]).append((f,s))
    for j in range(p):
        x=f'x{j}';put('linear',x)
        if cfg.family_policy!='fractional':
            for a in (2,3,4): put('integer_power',f'{x}**{a}')
        if cfg.family_policy!='integer':
            for a in ('1/2','1/3','1/4'): put('fractional_power',f'{x}**({a})')
        for f in ('log','sin','cos','tanh'):put(f,f'{f}({x})')
        put('reciprocal',f'1/({x})')
    for i,j in combinations(range(p),2):put('interaction',f'x{i}*x{j}')
    # Interleave variables within each family, including the powers.
    trace=[];seen=set();scored=[]
    def assess(rows,limit):
        for fam,expr in rows:
            if len(trace)>=limit:break
            if expr in seen:continue
            seen.add(expr);row={'family':fam,'expression':expr}
            try:
                values=evaluate(expr,X)
                A=np.column_stack([np.ones(n),values]);b=_fit_design(A[train],y[train]);score=_mse(y[valid],A[valid]@b)
                row.update(status='scored',inner_mse=score);scored.append((score,expr,fam))
            except (ValueError,FloatingPointError,OverflowError,SyntaxError,np.linalg.LinAlgError) as e:row.update(status='rejected',reason=str(e))
            trace.append(row)
    initial=cfg.grammar_attempt_cap if cfg.grammar_depth==1 else max(1,cfg.grammar_attempt_cap//2)
    assess(_round_robin(groups),initial)
    for depth in range(2,cfg.grammar_depth+1):
        beam=sorted(scored)[:cfg.beam_width]; rows=[]
        # Both additive and multiplicative composition of retained hypotheses.
        for (_,a,_),(_,b,_) in combinations(beam,2):
            rows.extend([('sum',f'({a})+({b})'),('product',f'({a})*({b})')])
        for _,a,_ in beam:
            for j in range(p):rows.extend([('sum',f'({a})+x{j}'),('product',f'({a})*x{j}')])
        assess(rows,cfg.grammar_attempt_cap if depth==cfg.grammar_depth else min(cfg.grammar_attempt_cap,len(trace)+max(1,cfg.grammar_attempt_cap//cfg.grammar_depth)))
    # Preserve some high-quality candidates from each covered family before
    # global ranking. This is not a guarantee of all grammar-space coverage.
    by={}
    for score,expr,fam in sorted(scored):by.setdefault(fam,[]).append((score,expr,fam))
    retained=[];ids=set()
    for s,e,f in _round_robin({f:v[:cfg.grammar_family_quota] for f,v in by.items()})+sorted(scored):
        if e in ids:continue
        ids.add(e);retained.append({'expression':e,'family':f})
        if len(retained)>=cfg.proposal_cap:break
    return retained,{'attempts':trace,'attempt_count':len(trace),'algorithm':'mixed-family-beam','family_policy':cfg.family_policy,
                     'planned_initial_terms':sum(len(g) for g in groups.values()),
                     'initial_not_evaluated':[e for _,e in _round_robin(groups) if e not in seen],
                     'inner_validation_is_search_only':True}


def legacy_backend(X,y,p,parent_expr,cfg):
    from .equation_runtime import EquationRuntime
    from .exploration_runtime import ExplorationRuntime
    # Use uploaded original solver, with its existing fixed-inner policy.
    rt=EquationRuntime(X.shape[1],refit_policy='pcpi-expanded-fixed-inner-v1')
    dag=rt.dag(parent_expr)
    opts=SimpleNamespace(refit_policy=rt.refit_policy,random_seed=cfg.seed,exploration_max_primitives=cfg.grammar_attempt_cap,
                         exploration_beam_width=cfg.beam_width,exploration_max_depth=cfg.grammar_depth,
                         exploration_cv_folds=4,exploration_max_terms=6)
    m=_mse(y,p)/max(float(np.var(y)),1e-15)
    metrics=SimpleNamespace(val_nmse=m,val_p99=float(np.quantile(np.abs(y-p)/np.maximum(np.abs(y),1e-12),.99)),as_dict=lambda:{'fit_nmse':m})
    result=ExplorationRuntime(rt,opts).solve(X,y,p,dag,metrics)
    return [{'expression':_normalize_legacy(result.expression,X.shape[1]),'family':'legacy'}],result.as_audit_dict()


def bank_mean_expression(expressions, weights, n_features):
    """Construct an exact constant-weight mean, not a single discovered law.
    Use fitted component expressions, never just their parameter-free skeletons.
    The result must still be verified against each frozen prediction block.
    """
    w=np.asarray(weights,float)
    if w.shape!=(len(expressions),) or not len(w) or not np.isfinite(w).all() or np.any(w<0) or not np.isclose(w.sum(),1.,rtol=0,atol=1e-10):
        raise ValueError('invalid fixed mixture weights')
    for e in expressions:parse(e,n_features)
    text=' + '.join(f'({float(a):.17g})*({e})' for a,e in zip(w,expressions) if a>0)
    parse(text,n_features)
    return text


def _verify_parent(blocks,expr,field):
    if expr is None:return
    for b in blocks:
        ref=getattr(b,field)
        if ref is None or not np.allclose(evaluate(expr,b.X),ref,rtol=1e-7,atol=1e-9):
            raise ValueError(f'{field} expression does not reproduce frozen predictions on {b.role}')


ARMS={'legacy_parent':('legacy','parent'),'grammar_direct':('grammar','direct'),
      'grammar_bank':('grammar','bank'),'grammar_parent':('grammar','parent'),'grammar_residual':('grammar','residual'),
      'grammar_integer':('grammar','bank'),'grammar_fractional':('grammar','bank'),'grammar_mixed':('grammar','bank'),
      'e2e_direct':('e2e','direct'),'e2e_parent':('e2e','parent'),
      'e2e_bank':('e2e','bank'),'e2e_residual':('e2e','residual'),
      'hybrid_bank':('hybrid','bank')}


def _target(block,mode):
    if mode=='direct':return block.X,block.y
    if mode=='residual':return block.X,block.y-block.bank
    p=block.parent if mode=='parent' else block.bank
    if p is None:raise ValueError('parent prediction required')
    return np.column_stack([block.X,p]),block.y


def _materialize(expr,mode,d,parent_expr,bank_expr):
    if mode=='parent':return substitute(expr,d,parent_expr)
    if mode=='bank':return substitute(expr,d,bank_expr)
    if mode=='residual':
        if bank_expr is None:raise ValueError('residual correction needs verified Bank mean expression')
        return f'({bank_expr})+({expr})'
    return expr


def run_search(fit,cal,sel,*,config=Config(),arms=('grammar_direct','grammar_bank'),parent_expr=None,bank_expr=None,
               e2e: Callable|None=None,r1_context=None):
    """Return fully frozen, JSON-compatible selections. Does not accept diagnosis.
    e2e(X,y,config) returns (list[expression dict], trace); must be trusted local backend.
    """
    blocks=[fit,cal,sel];validate_blocks(blocks,('fit','calibration','selection'))
    _verify_parent(blocks,parent_expr,'parent');_verify_parent(blocks,bank_expr,'bank')
    if not arms or len(set(arms))!=len(arms) or set(arms)-ARMS.keys():raise ValueError('invalid arms')
    if any(ARMS[a][0] in ('e2e','hybrid') for a in arms) and e2e is None:
        raise RuntimeError('E2E backend not configured; no silent fallback')
    d=fit.X.shape[1]; output={}; sigma_floor=max(float(np.std(fit.y))*config.noise_floor_relative,1e-12)
    for arm in arms:
        start=time.monotonic();backend,mode=ARMS[arm];Z,target=_target(fit,mode)
        # Identical sample cap and seed for all arms (upstream internal cost differs).
        idx=np.sort(np.random.default_rng(config.seed).choice(len(Z),size=min(len(Z),config.max_input_points),replace=False))
        gen=Z[idx];tar=target[idx]; logs=[];raw=[]
        try:
            if backend=='legacy':
                if parent_expr is None:raise ValueError('legacy_parent requires actual parent expression')
                raw,t=legacy_backend(fit.X[idx],fit.y[idx],fit.parent[idx],parent_expr,config);logs.append(t)
                raw=[dict(r,source='legacy') for r in raw]
            else:
                if backend in ('grammar','hybrid'):
                    gc=replace(config,family_policy=arm.removeprefix('grammar_')) if arm in ('grammar_integer','grammar_fractional','grammar_mixed') else config
                    rs,t=grammar_backend(gen,tar,gc);logs.append(t);raw += [dict(r,source='grammar') for r in rs]
                if backend in ('e2e','hybrid'):
                    if e2e is None:raise RuntimeError('E2E backend not configured; no silent fallback')
                    rs,t=e2e(gen.copy(),tar.copy(),config);logs.append(t)
                    if backend=='hybrid':raw=_round_robin({'grammar':raw,'e2e':[dict(r,source='e2e') for r in rs]})
                    else:raw=[dict(r,source='e2e') for r in rs]
        except Exception as exc:
            output[arm]={'backend':backend,'mode':mode,'status':'backend_failed','error':f'{type(exc).__name__}: {exc}',
                         'raw_count':0,'scored_candidate_count':0,'records':[],'backend_trace':logs,
                         'winner_rank':None,'analysis_hint_rank':None,'shortlist_ranks':[], 'near_tie_ranks':[],
                         'ambiguity':'NOT_EVALUATED','elapsed_seconds':time.monotonic()-start,'generation_row_ids':[fit.ids[j] for j in idx]}
            continue
        records=[];seen=set()
        for i,r in enumerate(raw):
            row={'rank':i+1,'source':r['source'],'family':r.get('family','unclassified'),'raw_expression':r.get('expression'),'status':'not_evaluated_budget','proposal_metadata':{k:v for k,v in r.items() if k not in ('expression','source','family')}}
            if r.get('error'):row.update(status='export_rejected',reason=r['error']);records.append(row);continue
            if i>=config.proposal_cap:records.append(row);continue
            expr=r.get('expression')
            try:
                # Validate the raw analysis equation independently of its x-only materialization.
                rawpred=evaluate(expr,Z)
                row['raw_analysis_fit_mse']=_mse(target,rawpred)
                # Even if the Bank cannot be represented by a single formula,
                # score the augmented analysis as a hint, never as an admissible component.
                Zs,ts=_target(sel,mode)
                rawsel=evaluate(expr,Zs)
                aa=np.column_stack([np.ones(len(Z)),rawpred]); hb=_fit_design(aa,target)
                hintpred=hb[0]+hb[1]*rawsel
                if mode=='residual':hintpred=sel.bank+hintpred
                row['analysis_only_selection_mse']=_mse(sel.y,hintpred)
                row['analysis_only_affine_coefficients']=hb.tolist()
                material=_materialize(expr,mode,d,parent_expr,bank_expr)
                row['materialized_expression']=material
                tokens=tuple(sorted(set(compile_fixed_formula_support(material,d))|{'intercept'}));row['support']=list(tokens)
                # Verify materialization before stripping outer amplitudes.
                rawfull=fit.bank+rawpred if mode=='residual' else rawpred
                if not np.allclose(evaluate(material,fit.X),rawfull,rtol=1e-7,atol=1e-9):raise ValueError('materialization mismatch')
                if tokens in seen:row.update(status='duplicate_support');records.append(row);continue
                seen.add(tokens)
                A=_design(tokens,fit.X);beta=_fit_design(A,fit.y);pfit=A@beta
                pc=_design(tokens,cal.X)@beta;ps=_design(tokens,sel.X)@beta
                # Scale and mixture weight learned only on calibration, then frozen.
                sigma=max(math.sqrt(_mse(cal.y,pc)),sigma_floor)
                alpha=None;gain=None;calgain=None
                if cal.logp is not None:
                    lc=logpdf(cal.y,pc,sigma);alpha=calibrate_alpha(cal.logp,lc,config.alpha_max)
                    calgain=float(np.mean(mixture(cal.logp,lc,alpha)-cal.logp))
                    gain=float(np.mean(mixture(sel.logp,logpdf(sel.y,ps,sigma),alpha)-sel.logp))
                row.update(status='scored',coefficients=beta.tolist(),sigma=sigma,alpha=alpha,
                           fit_mse=_mse(fit.y,pfit),selection_mse=_mse(sel.y,ps),
                           calibration_bank_logscore_gain=calgain,selection_bank_logscore_gain=gain,
                           fitted_expression=_render(tokens,beta,d),complexity=len(list(ast.walk(parse(material,d)))))
            except (ValueError,FloatingPointError,OverflowError,SyntaxError,np.linalg.LinAlgError) as exc:
                row.update(status='hint_only' if 'verified' in str(exc) else 'rejected',reason=str(exc))
            records.append(row)
        valid=[r for r in records if r['status']=='scored']
        # Both score types recorded; do not replace missing predictive density with invented Gaussian Bank.
        key=(lambda r:(-r['selection_bank_logscore_gain'],r['selection_mse'],r['complexity'],r['rank'])) if sel.logp is not None else (lambda r:(r['selection_mse'],r['complexity'],r['rank']))
        ranked=sorted(valid,key=key); winner=ranked[0] if ranked else None
        hints=sorted([r for r in records if 'analysis_only_selection_mse' in r],key=lambda r:(r['analysis_only_selection_mse'],r['rank']))
        if winner is not None:
            if sel.logp is not None: near=[r['rank'] for r in ranked if winner['selection_bank_logscore_gain']-r['selection_bank_logscore_gain']<=config.tie_logscore]
            else:near=[r['rank'] for r in ranked if r['selection_mse']-winner['selection_mse']<=config.tie_mse_relative*max(_mse(sel.y,sel.bank),1e-15)]
        else:near=[]
        output[arm]={'backend':backend,'mode':mode,'status':'completed_search','raw_count':len(raw),'scored_candidate_count':len(valid),'records':records,'backend_trace':logs,
                     'winner_rank':None if winner is None else winner['rank'],'analysis_hint_rank':hints[0]['rank'] if hints else None,'shortlist_ranks':[r['rank'] for r in ranked[:config.top_k]],
                     'near_tie_ranks':near,'ambiguity':'UNRESOLVED' if len(near)>1 or winner is None else 'LEADER_WITHIN_EVALUATED_SET_ONLY',
                     'elapsed_seconds':time.monotonic()-start,'generation_row_ids':[fit.ids[j] for j in idx]}
    frozen={'schema':VERSION,'config':asdict(config),'bank_id':fit.bank_id,'n_features':d,'fit_role_ids':{b.role:list(b.ids) for b in blocks},
            'role_hashes':{b.role:b.identity() for b in blocks},'parent_expression':parent_expr,'bank_expression':bank_expr,
            'objective':'fixed_bank_mixture_logscore' if sel.logp is not None else 'standalone_mse_only',
            'arms':output,'r1_context':r1_context,'baseline_selection_mse':_mse(sel.y,sel.bank),
            'claim':'development search; no symbolic truth, admission or reporting'}
    frozen['freeze_hash']=digest(frozen);return frozen


def validate_freeze(frozen):
    if frozen.get('schema')!=VERSION or digest({k:v for k,v in frozen.items() if k!='freeze_hash'})!=frozen.get('freeze_hash'):
        raise ValueError('invalid selection freeze hash')


def evaluate_frozen(frozen,diagnosis,*,development_blocks):
    validate_freeze(frozen)
    validate_blocks([*development_blocks,diagnosis],('fit','calibration','selection','diagnosis'))
    for b in development_blocks:
        if b.identity()!=frozen['role_hashes'][b.role]:raise ValueError('development data changed since freeze')
    _verify_parent([diagnosis],frozen['parent_expression'],'parent');_verify_parent([diagnosis],frozen['bank_expression'],'bank')
    base=_mse(diagnosis.y,diagnosis.bank);out={}
    for name,arm in frozen['arms'].items():
        rank=arm['winner_rank'];r=next((r for r in arm['records'] if r['rank']==rank),None)
        row={'winner_rank':rank,'baseline_mse':base,'status':'backend_failed' if arm.get('status')=='backend_failed' else 'no_scored_candidate'}
        if arm.get('error'):row['reason']=arm['error']
        if r is not None:
            try:
                p=_design(r['support'],diagnosis.X)@np.asarray(r['coefficients']);mse=_mse(diagnosis.y,p)
                gain=None;mmse=None
                if r['alpha'] is not None:
                    a=r['alpha'];gain=float(np.mean(mixture(diagnosis.logp,logpdf(diagnosis.y,p,r['sigma']),a)-diagnosis.logp));mmse=_mse(diagnosis.y,(1-a)*diagnosis.bank+a*p)
                row.update(status='evaluated',candidate_mse=mse,relative_mse_gain=(base-mse)/max(base,1e-15),
                           fixed_bank_mixture_logscore_gain=gain,mixture_mean_mse=mmse,expression=r['fitted_expression'],template=r['materialized_expression'])
            except (ValueError,FloatingPointError,OverflowError) as exc:row.update(status='diagnosis_domain_failure',reason=str(exc))
        # Evaluate the independently frozen augmented-analysis winner, even
        # when no exact x-only candidate is available. It remains a hint.
        hint=next((r for r in arm['records'] if r['rank']==arm.get('analysis_hint_rank')),None)
        hrow={'status':'no_analysis_hint','rank':arm.get('analysis_hint_rank')}
        if hint is not None:
            try:
                Z,_=_target(diagnosis,arm['mode']);hcoef=hint['analysis_only_affine_coefficients']
                hp=hcoef[0]+hcoef[1]*evaluate(hint['raw_expression'],Z)
                if arm['mode']=='residual':hp=diagnosis.bank+hp
                hm=_mse(diagnosis.y,hp)
                hrow.update(status='evaluated',mse=hm,relative_mse_gain=(base-hm)/max(base,1e-15),expression=hint['raw_expression'])
            except (ValueError,FloatingPointError,OverflowError) as exc:hrow.update(status='diagnosis_domain_failure',reason=str(exc))
        row['analysis_hint']=hrow
        out[name]=row
    return {'freeze_hash':frozen['freeze_hash'],'diagnosis_hash':diagnosis.identity(),'arms':out,'api_calls':0,'status':'DEVELOPMENT_ONLY'}


def evidence_report(frozen):
    """Prompt payload: only development evidence, no diagnosis outcomes/truth."""
    validate_freeze(frozen);arms={}
    for name,a in frozen['arms'].items():
        ids=set(a['shortlist_ranks'])|set(a['near_tie_ranks'])
        if a.get('analysis_hint_rank') is not None:ids.add(a['analysis_hint_rank'])
        arms[name]={'ambiguity':a['ambiguity'],'mode':a['mode'],'backend':a['backend'],'status':a['status'],'error':a.get('error'),'analysis_hint_rank':a['analysis_hint_rank'],'evaluated_count':sum(r['status']=='scored' for r in a['records']),
                    'attempted_count':a['raw_count'],'candidate_index':[{'rank':r['rank'],'expression':r['raw_expression'],'status':r['status']} for r in a['records']],
                    'candidate_evidence':[r for r in a['records'] if r['rank'] in ids],
                     'analysis_only_hints':sorted([r for r in a['records'] if r['status']=='hint_only' and 'analysis_only_selection_mse' in r],key=lambda r:r['analysis_only_selection_mse'])[:frozen['config']['top_k']]}
    return {'schema':VERSION,'bank_id':frozen['bank_id'],'freeze_hash':frozen['freeze_hash'],'objective':frozen['objective'],
            'r1_context':frozen['r1_context'],'n_features':frozen['n_features'],'augmented_column':f"x{frozen['n_features']}",
            'parent_expression':frozen['parent_expression'],'bank_expression':frozen['bank_expression'],
            'arms':arms,'interpretation':'Structural hypotheses, not true laws. Unsearched space unknown. Never auto-admit; use x-only formula and S3/S4/S5.'}


def append_s2_evidence(prompt: str, frozen: dict) -> tuple[str, str]:
    """Deterministic prompt append. Does not call a provider or mutate plan schema."""
    if not isinstance(prompt, str): raise TypeError('prompt must be text')
    payload=canonical(evidence_report(frozen))
    h=hashlib.sha256(payload.encode()).hexdigest()
    marker=f'R2_EVIDENCE_SHA256={h}\n'
    if 'R2_EVIDENCE_SHA256=' in prompt: raise ValueError('R2 evidence already attached')
    return prompt+'\n\n'+marker+payload+'\nEND_R2_EVIDENCE\n', h


def verify_s2_evidence(prompt: str, frozen: dict) -> str:
    payload=canonical(evidence_report(frozen));h=hashlib.sha256(payload.encode()).hexdigest()
    expected=f'R2_EVIDENCE_SHA256={h}\n'+payload+'\nEND_R2_EVIDENCE\n'
    if prompt.count(expected)!=1: raise ValueError('R2 payload missing, duplicated or modified')
    return h
