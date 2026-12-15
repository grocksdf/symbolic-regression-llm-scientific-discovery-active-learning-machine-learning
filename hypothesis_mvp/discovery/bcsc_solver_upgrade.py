"""BCSC external solver experiment: genuine in-search Bank objective, not reranking.
Additive module; does not change R2, BCSC, S3 or admission defaults.
Workers receive fit-side arrays only. This is not an independent-confirmation runner.
"""
from __future__ import annotations
import ast
import math
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Callable
import numpy as np
from . import bcsc_semantic_completion as bcsc
from . import r2_structural_analysis as r2

VERSION = 'bcsc-external-solvers-v1'
ARMS = ('r2', 'bcsc_grammar', 'pysr_direct', 'pysr_ordinary', 'pysr_bank',
        'sr4mdl_direct', 'sr4mdl_completion')
ERRORS = (ValueError, SyntaxError, FloatingPointError, OverflowError,
          np.linalg.LinAlgError, RuntimeError)

@dataclass(frozen=True)
class Settings:
    # Same external backend configuration for ordinary and Bank arms.
    max_templates: int = 4
    fragment_nodes: int = 40
    anchor_alpha: float = .2
    anchor_sigma_multiplier: float = 1.
    min_abs_b_relative: float = 1e-10
    r2_arm: str = 'grammar_parent'
    pysr_max_evals: int = 12000  # coordinate-wide configured cap
    pysr_iterations: int = 40
    pysr_populations: int = 4
    pysr_population_size: int = 20
    pysr_cycles: int = 50
    pysr_maxsize: int = 20
    sr4mdl_iterations: int = 100
    sr4mdl_max_len: int = 20
    sr4mdl_child_num: int = 20
    sr4mdl_n_playout: int = 20
    sr4mdl_d_playout: int = 5
    export_cap: int = 32  # per solver call, before the shared promotion quota
    # Defaults are broad, fixed and do not depend on reference formulas.
    binary: tuple[str, ...] = ('+', '-', '*', '/')
    unary: tuple[str, ...] = ('sin', 'cos', 'tanh', 'exp', 'log', 'sqrt', 'abs', 'square', 'cube', 'positive_cbrt')
    def __post_init__(self):
        for name in ('binary','unary'):
            object.__setattr__(self,name,tuple(getattr(self,name)))
        if not self.binary or len(set(self.binary))!=len(self.binary) or set(self.binary)-{'+','-','*','/','^'}:
            raise ValueError('unsupported binary operator registry')
        if len(set(self.unary))!=len(self.unary) or set(self.unary)-{'sin','cos','tanh','exp','log','sqrt','abs','square','cube','positive_cbrt'}:
            raise ValueError('unsupported unary operator registry')
        if self.r2_arm not in r2.ARMS: raise ValueError('unknown R2 baseline')
        limits={'max_templates':(1,16),'fragment_nodes':(3,128), 'pysr_max_evals':(100,10_000_000),
                'pysr_iterations':(1,10000),'pysr_populations':(1,128),'pysr_population_size':(4,1000),
                'pysr_cycles':(1,10000),'pysr_maxsize':(4,128),'sr4mdl_iterations':(1,100000),'sr4mdl_max_len':(3,128),
                'sr4mdl_child_num':(1,1000),'sr4mdl_n_playout':(1,1000),'sr4mdl_d_playout':(1,100),
                'export_cap':(1,256)}
        for k,(lo,hi) in limits.items():
            v=getattr(self,k)
            if type(v) is not int or not lo<=v<=hi: raise ValueError(f'invalid {k}')
        if not (0<self.anchor_alpha<1 and 0<self.anchor_sigma_multiplier<=100 and 0<self.min_abs_b_relative<.01):
            raise ValueError('invalid anchors')
    def template_settings(self):
        return bcsc.Settings(backend='grammar',r2_arm=self.r2_arm,max_templates=self.max_templates,
            fragment_nodes=self.fragment_nodes,anchor_alpha=self.anchor_alpha,
            anchor_sigma_multiplier=self.anchor_sigma_multiplier,min_abs_b_relative=self.min_abs_b_relative)


def allocate(total,n):
    if n<1 or total<n: raise ValueError('insufficient registered budget')
    return [total//n+int(i<total%n) for i in range(n)]


def shifted_bank_loss(y,p,logb,sigma,alpha):
    """Nonnegative loss = pointwise best mixture logscore minus actual mixture logscore.
    Anchors are fixed during search. Subtracting the same constant for all candidates
    preserves the exact objective. Compute without exponentiating raw densities.
    """
    if not math.isfinite(sigma) or sigma<=0 or not 0<alpha<1: raise ValueError('invalid anchors')
    y,p,logb=np.broadcast_arrays(*[np.asarray(x,dtype=float) for x in (y,p,logb)])
    if not all(np.isfinite(x).all() for x in (y,p,logb)): raise ValueError('nonfinite loss input')
    t=math.log(alpha)-math.log1p(-alpha)-math.log(sigma)-.5*math.log(2*math.pi)-logb
    with np.errstate(over='raise',invalid='raise'):
        q=.5*((y-p)/sigma)**2
        v=t-q
    # Stable difference of softplus(t) and softplus(t-q), including large t.
    linear=np.where((t>0)&(v>0),q,np.maximum(t,0)-np.maximum(v,0))
    result=linear+np.log1p(np.exp(-np.abs(t)))-np.log1p(np.exp(-np.abs(v)))
    if not np.isfinite(result).all(): raise ValueError('nonfinite objective')
    return np.maximum(result,0.)


def objective(y,h,a,b,logb,sigma,alpha,mode):
    p=np.asarray(a)+np.asarray(b)*np.asarray(h)
    if mode=='bank': return float(np.mean(shifted_bank_loss(y,p,logb,sigma,alpha)))
    if mode=='ordinary': return r2._mse(y,p)
    raise ValueError('unsupported objective')


def validate_request(req):
    allowed={'backend','objective','X','y','a','b','bank_logp','sigma','alpha','seed','limits','binary','unary','export_cap','node_cap'}
    if set(req)!=allowed: raise ValueError('unexpected solver request fields')
    if req['backend'] not in ('pysr','sr4mdl') or req['objective'] not in ('ordinary','bank'):
        raise ValueError('backend/objective')
    if req['backend']=='sr4mdl' and req['objective']!='ordinary': raise ValueError('SR4MDL has no Bank objective')
    X=np.asarray(req['X'],float); y=np.asarray(req['y'],float)
    if X.ndim!=2 or len(X)<4 or X.shape[1]<1 or X.shape[1]>128 or len(X)>2000: raise ValueError('solver dimensions')
    a,b,lp=[np.asarray(req[k],float) for k in ('a','b','bank_logp')]
    if any(v.shape!=(len(X),) for v in (y,a,b,lp)) or not all(np.isfinite(v).all() for v in (X,y,a,b,lp)):
        raise ValueError('solver row alignment/nonfinite values')
    if not np.any(b!=0): raise ValueError('insensitive template')
    if not 0<req['alpha']<1 or not math.isfinite(req['sigma']) or req['sigma']<=0: raise ValueError('anchor')
    if type(req['seed']) is not int or not 0<=req['seed']<2**32: raise ValueError('seed')
    if type(req['node_cap']) is not int or not 3<=req['node_cap']<=128 or type(req['export_cap']) is not int or not 1<=req['export_cap']<=256: raise ValueError('export caps')
    limits=req['limits']
    if req['backend']=='pysr':
        if set(limits)!={'max_evals','niterations','populations','population_size','ncycles_per_iteration','maxsize'}: raise ValueError('invalid PySR limits')
        Settings(binary=tuple(req['binary']),unary=tuple(req['unary']),pysr_max_evals=max(100,limits['max_evals']),
                 pysr_iterations=limits['niterations'],pysr_populations=limits['populations'],pysr_population_size=limits['population_size'],pysr_cycles=limits['ncycles_per_iteration'],pysr_maxsize=limits['maxsize'])
        if type(limits['max_evals']) is not int or limits['max_evals']<1: raise ValueError('invalid max_evals')
    else:
        if set(limits)!={'n_iter','child_num','n_playout','d_playout','max_len'}: raise ValueError('invalid SR4MDL limits')
        Settings(sr4mdl_iterations=limits['n_iter'],sr4mdl_child_num=limits['child_num'],sr4mdl_n_playout=limits['n_playout'],sr4mdl_d_playout=limits['d_playout'])
        if type(limits['max_len']) is not int or not 3<=limits['max_len']<=128: raise ValueError('max_len')
    return X,y,a,b,lp


def _jvec(x):
    return 'Float64['+','.join(format(float(v),'.17g') for v in np.asarray(x).ravel())+']'


def julia_loss(req):
    """Full-data Julia loss, with only real x columns supplied to the searcher.
    Guard the exact row order and dataset length; never smuggle Bank density in X.
    Single affine hole is an implicit template (no TemplateExpressionSpec dependency).
    """
    X,y,a,b,lp=validate_request(req)
    if req['backend']!='pysr':raise ValueError('PySR only')
    n,d=X.shape
    # All interpolated values originate in checked finite arrays; no user-supplied Julia code.
    body=f'''function bcsc_frozen_loss(tree, dataset::Dataset{{T,L}}, options)::L where {{T,L}}
    A = {_jvec(a)}
    B = {_jvec(b)}
    Y = {_jvec(y)}
    XX = reshape({_jvec(X)}, {d}, {n})
    if length(dataset.y) != {n} || size(dataset.X) != ({d}, {n}) || dataset.y != Y || dataset.X != XX
        error("BCSC row order/precision mismatch: full batch Float64 required")
    end
    z, ok = eval_tree_array(tree, dataset.X, options)
    if !ok || length(z) != {n} || !all(isfinite, z)
        return L(Inf)
    end
    r = Y .- (A .+ B .* z)
    if !all(isfinite, r)
        return L(Inf)
    end
'''
    if req['objective']=='ordinary':
        return body+'''    val = sum(abs2, r) / length(Y)
    return isfinite(val) ? L(val) : L(Inf)
end'''
    t=math.log(req['alpha'])-math.log1p(-req['alpha'])-math.log(req['sigma'])-.5*math.log(2*math.pi)-lp
    return body+f'''    T0 = {_jvec(t)}
    S = Float64({format(req['sigma'],'.17g')})
    acc = 0.0
    for i in eachindex(Y)
        q = 0.5 * (r[i] / S)^2
        u = T0[i]
        v = u - q
        if !isfinite(q) || !isfinite(v)
            return L(Inf)
        end
        lin = (u > 0 && v > 0) ? q : max(u, 0.0) - max(v, 0.0)
        gap = lin + log1p(exp(-abs(u))) - log1p(exp(-abs(v)))
        acc += max(gap, 0.0)
    end
    val = acc / length(Y)
    return isfinite(val) ? L(val) : L(Inf)
end'''


def _normalize_export(expr,d):
    """Strict AST translation only (no eval/sympify of arbitrary export text)."""
    if not isinstance(expr,str) or len(expr)>4096: raise ValueError('invalid export length')
    tree=ast.parse(expr.replace('^','**'),mode='eval')
    class Normalize(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id in ('pi','E'):
                return ast.copy_location(ast.Constant(value=math.pi if node.id=='pi' else math.e),node)
            return node
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if isinstance(node.func,ast.Name) and len(node.args)==1 and not node.keywords:
                exponents={'square':2,'cube':3,'positive_cbrt':1/3,'bcsc_positive_cbrt':1/3}
                if node.func.id in exponents:
                    return ast.BinOp(left=node.args[0],op=ast.Pow(),right=ast.Constant(value=exponents[node.func.id]))
            return node
    text=ast.unparse(Normalize().visit(tree));r2.parse(text,d);return text


def verify_export(req,record):
    """Check raw solver output vs original prediction and (PySR) recorded search loss.
    Not a formal algebraic equivalence proof. Model.predict may itself use exported expression.
    """
    X,y,a,b,lp=validate_request(req)
    text=_normalize_export(record['expression'],X.shape[1]);h=r2.evaluate(text,X)
    expected=np.asarray(record['prediction'],float)
    if expected.shape!=(len(X),) or not np.isfinite(expected).all(): raise ValueError('invalid original prediction')
    if not np.allclose(h,expected,rtol=1e-7,atol=1e-9):raise ValueError('export prediction mismatch')
    if len(list(ast.walk(r2.parse(text,X.shape[1]))))>req['node_cap']:raise ValueError('fragment AST limit')
    loss=objective(y,h,a,b,lp,req['sigma'],req['alpha'],req['objective'])
    if req['backend']=='pysr':
        reported=float(record['search_loss'])
        if not math.isfinite(reported) or not math.isclose(reported,loss,rel_tol=5e-5,abs_tol=1e-8):
            raise ValueError(f'PySR search loss mismatch: {reported} != {loss}')
    return text,loss,float(np.max(np.abs(h-expected)))


def _fit_candidate(expression,fit,cal,sel,config,floor):
    """Same registered fixed-inner support compiler/refit as R2. No hidden fallback."""
    d=fit.X.shape[1]
    support=tuple(sorted(set(r2.compile_fixed_formula_support(expression,d))|{'intercept'}))
    A=r2._design(support,fit.X);beta=r2._fit_design(A,fit.y)
    pc=r2._design(support,cal.X)@beta;ps=r2._design(support,sel.X)@beta
    sigma=max(math.sqrt(r2._mse(cal.y,pc)),floor)
    alpha=r2.calibrate_alpha(cal.logp,r2.logpdf(cal.y,pc,sigma),config.alpha_max)
    gain=float(np.mean(r2.mixture(sel.logp,r2.logpdf(sel.y,ps,sigma),alpha)-sel.logp))
    return {'status':'scored','materialized_expression':expression,'fitted_expression':r2._render(support,beta,d),
            'support':list(support),'coefficients':beta.tolist(),'sigma':sigma,'alpha':alpha,
            'fit_mse':r2._mse(fit.y,A@beta),'selection_mse':r2._mse(sel.y,ps),'selection_bank_logscore_gain':gain,
            'complexity':len(list(ast.walk(r2.parse(expression,d))))}


def winners(rows):
    valid=[r for r in rows if r['status']=='scored']
    return {'predictive':min(valid,key=lambda r:(-r['selection_bank_logscore_gain'],r['selection_mse'],r['complexity'],r['rank']))['rank'] if valid else None,
            'standalone':min(valid,key=lambda r:(r['selection_mse'],r['complexity'],r['rank']))['rank'] if valid else None}


def _run_external(arm,fit,cal,sel,config,settings,templates,backend,sigma,floor):
    start=time.monotonic();d=fit.X.shape[1];records=[];traces=[];seen=set();mode='bank' if arm=='pysr_bank' else 'ordinary'
    name='pysr' if arm.startswith('pysr') else 'sr4mdl'
    ts=[bcsc.Template('direct','H0',tuple(range(d)),settings.fragment_nodes)] if arm.endswith('_direct') else templates
    n=len(ts);quotas=allocate(config.proposal_cap,n)
    if name=='pysr':
        evals=allocate(settings.pysr_max_evals,n);iters=allocate(settings.pysr_iterations,n)
    else: iters=allocate(settings.sr4mdl_iterations,n)
    # The same fit-side generation/holdout row IDs across all external arms.
    order=np.random.default_rng(config.seed).permutation(len(fit.y));nv=max(2,min(len(order)//4,config.max_input_points//4))
    va=np.sort(order[:nv]);tr=np.sort(order[nv:nv+config.max_input_points])
    if len(tr)<4: raise ValueError('insufficient fit-only search rows')
    for j,t in enumerate(ts):
        trace={'template':asdict(t),'status':'not_run','promote_cap':quotas[j],'returned_rows':[], 'backend':name,'objective':mode}
        traces.append(trace)
        try:
            tree,aexpr,bexpr=bcsc.validate_template(t,d);a=r2.evaluate(aexpr,fit.X);b=r2.evaluate(bexpr,fit.X)
            # Verify symbolic decomposition at several fixed hole values.
            for z in (0.,1.,-.7):
                shell=ast.unparse(bcsc._replace_hole(tree,ast.Constant(value=z)))
                if not np.allclose(r2.evaluate(shell,fit.X),a+b*z,rtol=1e-8,atol=1e-10): raise ValueError('affine shell mismatch')
            use=tr.copy(); y=fit.y; aa=a; bb=b; logp=fit.logp
            if not np.any(b[use]!=0):raise ValueError('hole has no influence on generation rows')
            if name=='sr4mdl':
                # The official point-target solver does NOT optimize a custom mixture loss.
                threshold=settings.min_abs_b_relative*max(float(np.max(np.abs(b[use]))),np.finfo(float).tiny)
                use=use[np.abs(b[use])>threshold]
                if len(use)<4:raise ValueError('too few invertible rows for SR4MDL')
                limits={'n_iter':iters[j],'child_num':settings.sr4mdl_child_num,'n_playout':settings.sr4mdl_n_playout,
                        'd_playout':settings.sr4mdl_d_playout,'max_len':min(t.max_nodes,settings.sr4mdl_max_len)}
            else:
                limits={'max_evals':evals[j],'niterations':iters[j],'populations':settings.pysr_populations,
                        'population_size':settings.pysr_population_size,'ncycles_per_iteration':settings.pysr_cycles,
                        'maxsize':min(settings.pysr_maxsize,t.max_nodes)}
            req={'backend':name,'objective':mode,'X':fit.X[use][:,t.variables].tolist(),'y':y[use].tolist(),
                 'a':aa[use].tolist(),'b':bb[use].tolist(),'bank_logp':logp[use].tolist(),'sigma':sigma,
                 'alpha':settings.anchor_alpha,'seed':int((config.seed+j)%2**32),'limits':limits,
                 'binary':list(settings.binary),'unary':list(settings.unary),'export_cap':settings.export_cap,'node_cap':t.max_nodes}
            validate_request(req);trace.update(request_hash=r2.digest(req),limits=limits,train_ids=[fit.ids[i] for i in use],validation_ids=[fit.ids[i] for i in va],status='called')
            reply=backend(req)
            if reply.get('request_hash')!=trace['request_hash']:raise ValueError('worker request identity mismatch')
            trace['worker_metadata']=reply.get('metadata',{})
            raw=reply.get('candidates',[])
            if not isinstance(raw,list) or len(raw)>settings.export_cap:raise ValueError('invalid worker export count')
            trace['status']='returned';ranked=[];rawseen=set()
            for k,rr in enumerate(raw):
                rrlog={'source_index':k, 'raw_fragment':rr.get('expression'),'status':'rejected'};trace['returned_rows'].append(rrlog)
                try:
                    if rr.get('error'):raise ValueError(rr['error'])
                    fragment,loss,err=verify_export(req,rr)
                    fragment=bcsc._remap_fragment(fragment,t.variables)
                    expr=bcsc.fill_template(t,fragment,d)
                    key=ast.dump(r2.parse(expr,d),include_attributes=False)
                    if key in rawseen:raise ValueError('duplicate syntax')
                    rawseen.add(key)
                    g=r2.evaluate(fragment,fit.X);p=r2.evaluate(expr,fit.X)
                    if not np.allclose(p,a+b*g,rtol=1e-8,atol=1e-10):raise ValueError('filled AST semantics mismatch')
                    lossva=objective(y[va],g[va],a[va],b[va],logp[va],sigma,settings.anchor_alpha,mode)
                    rrlog.update(status='validated',fragment=fragment,raw_completed_expression=expr,search_objective_loss=loss,
                        fit_holdout_loss=lossva,export_max_abs_error=err,ast_nodes=len(list(ast.walk(r2.parse(fragment,d)))))
                    ranked.append((lossva,rrlog['ast_nodes'],k,expr,rrlog))
                except ERRORS as e:rrlog['reason']=f'{type(e).__name__}: {e}'
            for _,_,k,expr,rrlog in sorted(ranked,key=lambda q:q[:3])[:quotas[j]]:
                rrlog['promoted']=True
                row={'rank':len(records)+1,'source':name,'template_id':t.id,'fragment':rrlog['fragment'],'raw_completed_expression':expr,
                     'materialized_expression':expr,'construction_status':'verified','status':'rejected'}
                try:
                    row.update(_fit_candidate(expr,fit,cal,sel,config,floor));row['compilation_status']='compiled'
                    key=tuple(row['support'])
                    if key in seen:row['status']='duplicate_support'
                    else:seen.add(key)
                except ERRORS as e:row['reason']=f'{type(e).__name__}: {e}'
                records.append(row)
        except Exception as e:
            trace.update(status='backend_failed' if trace['status']=='called' else 'template_rejected',reason=f'{type(e).__name__}: {e}')
    return {'records':records,'winners':winners(records),'search_trace':traces,'elapsed_seconds':time.monotonic()-start,
        'status':'completed_search' if any(t['status']=='returned' for t in traces) else 'backend_failed',
        'backend_calls':sum('request_hash' in t for t in traces),'partial_backend_failure':any(t['status']!='returned' for t in traces),
        'final_candidate_attempts':len(records)}


def run_search(fit,cal,sel,*,config=r2.Config(),settings=Settings(),arms=('r2','pysr_direct','pysr_ordinary','pysr_bank'),
               parent_expression=None,bank_expression=None,templates=None,e2e=None,external:Callable|None=None,grammar_settings=None,library_expressions=()):
    blocks=(fit,cal,sel);r2.validate_blocks(blocks,('fit','calibration','selection'))
    if fit.logp is None:raise ValueError('real frozen Bank density required')
    if not arms or len(set(arms))!=len(arms) or set(arms)-set(ARMS):raise ValueError('unknown arms')
    if any(a.startswith(('pysr','sr4mdl')) for a in arms) and external is None:raise ValueError('explicit external worker required; no fallback')
    if settings.anchor_alpha>config.alpha_max or len(fit.y)<8:raise ValueError('anchor or fit size')
    r2._verify_parent(blocks,parent_expression,'parent');r2._verify_parent(blocks,bank_expression,'bank')
    d=fit.X.shape[1];ts=list(templates) if templates is not None else bcsc.program_templates(d,parent_expression,settings.template_settings())
    if not ts or len(ts)>settings.max_templates or len(ts)>config.proposal_cap or len({t.id for t in ts})!=len(ts):raise ValueError('template count/id')
    for t in ts:
        bcsc.validate_template(t,d)
        if t.max_nodes>settings.fragment_nodes:raise ValueError('template AST cap')
    floor=max(float(np.std(fit.y))*config.noise_floor_relative,1e-12)
    sigma=max(math.sqrt(r2._mse(fit.y,fit.bank))*settings.anchor_sigma_multiplier,floor)
    result={};legacy={}
    if 'bcsc_grammar' in arms:
        bs=grammar_settings or settings.template_settings()
        if bs.backend!='grammar' or bs.r2_arm!=settings.r2_arm: raise ValueError('grammar baseline settings mismatch')
        frozen=bcsc.run_search(*blocks,config=config,settings=bs,parent_expression=parent_expression,bank_expression=bank_expression,templates=ts,e2e=e2e,library_expressions=library_expressions)
        legacy['bcsc']=frozen
        result['bcsc_grammar']=frozen['arms']['bcsc']
        if 'r2' in arms:result['r2']=frozen['arms']['r2']
    elif 'r2' in arms:
        frozen=r2.run_search(*blocks,config=config,arms=(settings.r2_arm,),parent_expr=parent_expression,bank_expr=bank_expression,e2e=e2e)
        legacy['r2']=frozen;rec=frozen['arms'][settings.r2_arm]
        result['r2']={**rec,'winners':winners(rec['records'])}
    for arm in arms:
        if arm not in result:result[arm]=_run_external(arm,*blocks,config,settings,ts,external,sigma,floor)
    data={'schema':VERSION,'bank_id':fit.bank_id,'role_hashes':{b.role:b.identity() for b in blocks},'n_features':d,
          'config':asdict(config),'settings':asdict(settings),'templates':[asdict(t) for t in ts],
          'parent_expression':parent_expression,'bank_expression':bank_expression,'anchor_sigma':sigma,
          'arms':result,'legacy':legacy,'library_expressions_for_grammar_only':list(library_expressions),'claim':'development only; solver caps are not equivalent across backends; no hidden reference or reporting access'}
    data['freeze_hash']=r2.digest(data);return data


def validate_freeze(frozen):
    if frozen.get('schema')!=VERSION or r2.digest({k:v for k,v in frozen.items() if k!='freeze_hash'})!=frozen.get('freeze_hash'):
        raise ValueError('invalid external solver freeze')


def evaluate_frozen(frozen,diagnosis,*,development_blocks):
    validate_freeze(frozen)
    r2.validate_blocks([*development_blocks,diagnosis],('fit','calibration','selection','diagnosis'))
    for b in development_blocks:
        if frozen['role_hashes'][b.role]!=b.identity():raise ValueError('development block changed')
    r2._verify_parent([diagnosis],frozen['parent_expression'],'parent');r2._verify_parent([diagnosis],frozen['bank_expression'],'bank')
    output={}
    for arm,v in frozen['arms'].items():
        paths={}
        for path,rank in v['winners'].items():
            row=next((r for r in v['records'] if r['rank']==rank),None)
            p={'rank':rank,'status':'no_scored_candidate','bank_gain':None,'candidate_mse':None}
            if row is not None:
                try:
                    pred=r2._design(row['support'],diagnosis.X)@np.asarray(row['coefficients']);alpha=row['alpha']
                    p.update(status='evaluated',candidate_mse=r2._mse(diagnosis.y,pred),bank_gain=float(np.mean(r2.mixture(diagnosis.logp,r2.logpdf(diagnosis.y,pred,row['sigma']),alpha)-diagnosis.logp)),
                             expression=row['fitted_expression'],mixture_mean_mse=r2._mse(diagnosis.y,(1-alpha)*diagnosis.bank+alpha*pred))
                except ERRORS as e:p.update(status='diagnosis_failure',reason=str(e))
            elif v.get('status')=='backend_failed':p['status']='backend_failed'
            paths[path]=p
        output[arm]={'paths':paths,'scored_count':sum(r['status']=='scored' for r in v['records']),
                     'partial_backend_failure':v.get('partial_backend_failure',False)}
    return {'freeze_hash':frozen['freeze_hash'],'diagnosis_hash':diagnosis.identity(),'arms':output,'status':'DEVELOPMENT_ONLY'}


def candidate_pool(frozen):
    """For existing topology evaluator AFTER freeze. Never labels topology here."""
    validate_freeze(frozen);out={}
    for name,a in frozen['arms'].items():
        raw=[{'template_id':t['template']['id'],**row} for t in a.get('search_trace',[]) if 'returned_rows' in t for row in t['returned_rows']]
        out[name]={'raw_exported':raw,'promoted':a['records'],'winners':a['winners']}
    return out
