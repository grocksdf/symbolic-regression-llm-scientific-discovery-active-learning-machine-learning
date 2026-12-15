"""BCSC v1: R2-backed, Bank-conditioned single-hole symbolic completion.
Development only. No provider, reporting, reference formula, or admission access.
Exact mixture objective guides search; candidate scale/alpha are separately calibrated.
"""
from __future__ import annotations
import ast
import copy
import math
import time
from dataclasses import dataclass, asdict, replace
from itertools import combinations, zip_longest
from typing import Callable
import numpy as np
from . import r2_structural_analysis as r2

VERSION = 'bcsc-affine-hole-v1'
ARMS = ('r2', 'ordinary_completion', 'bcsc')
ERRORS = (ValueError, SyntaxError, FloatingPointError, OverflowError, np.linalg.LinAlgError)


@dataclass(frozen=True)
class Settings:
    backend: str = 'grammar'  # grammar | e2e | hybrid
    r2_arm: str = 'grammar_parent'
    max_templates: int = 4
    fragment_nodes: int = 40
    reuse_r2_fragments: bool = False  # optional additive upgrade; costs R2 search + completion
    max_library_fragments: int = 128
    anchor_alpha: float = .20
    anchor_sigma_multiplier: float = 1.
    min_abs_b_relative: float = 1e-10
    grammar_composition: str = 'legacy'
    paired_grammar_ablation: bool = False
    # Same registered R2 budget fields, partitioned across holes, not multiplied.
    def __post_init__(self):
        if self.backend not in ('grammar','e2e','hybrid') or self.r2_arm not in r2.ARMS:
            raise ValueError('invalid search backend or R2 baseline')
        if self.grammar_composition not in ('legacy', 'recursive'):
            raise ValueError('invalid Grammar composition')
        if type(self.paired_grammar_ablation) is not bool or (
                self.paired_grammar_ablation and
                (self.backend != 'grammar' or self.grammar_composition != 'legacy' or self.reuse_r2_fragments)):
            raise ValueError('paired Grammar ablation requires Grammar-only search and a shared legacy starting configuration')
        if type(self.reuse_r2_fragments) is not bool or not 1<=self.max_library_fragments<=512:raise ValueError('invalid library configuration')
        if not (1 <= self.max_templates <= 16 and 3 <= self.fragment_nodes <= 128):
            raise ValueError('template/fragment limit')
        if not (0 < self.anchor_alpha < 1 and 0 < self.anchor_sigma_multiplier <= 100 and 0 < self.min_abs_b_relative < .01):
            raise ValueError('invalid semantic anchors')


@dataclass(frozen=True)
class Template:
    id: str
    expression: str
    variables: tuple[int, ...]
    max_nodes: int = 40
    source: str = 'program'
    def __post_init__(self):
        if not isinstance(self.id,str) or not self.id or len(self.id)>128: raise ValueError('template id')
        if not isinstance(self.expression,str) or not 0<len(self.expression)<=4096: raise ValueError('template expression')
        vs=tuple(self.variables)
        if not vs or any(type(v) is not int or v<0 for v in vs) or len(set(vs))!=len(vs): raise ValueError('template variables')
        object.__setattr__(self,'variables',vs)
        if type(self.max_nodes) is not int or not 3<=self.max_nodes<=128: raise ValueError('fragment AST limit')
        if self.source not in ('program','llm','explicit'): raise ValueError('template source')


def _has_hole(node):
    return any(isinstance(n,ast.Name) and n.id=='H0' for n in ast.walk(node))


def _replace_hole(tree, node):
    class Fill(ast.NodeTransformer):
        def visit_Name(self,n):
            return copy.deepcopy(node) if n.id=='H0' else n
    return Fill().visit(copy.deepcopy(tree))


def _arith(a,op,b):
    # Remove only algebraic zero/one shells produced by our decomposition.
    # Original template is still evaluated directly to verify domain/semantics.
    if op=='+':
        if a=='0':return b
        if b=='0':return a
    if op=='-' and b=='0':return a
    if op=='*':
        if a=='0' or b=='0':return '0'
        if a=='1':return b
        if b=='1':return a
    if op=='/' and b=='1':return a
    return f'({a}){op}({b})'


def _affine(node):
    """Symbolic decomposition a(X)+b(X)*H0, no numerical differencing."""
    if isinstance(node,ast.Name) and node.id=='H0': return '0','1'
    if not _has_hole(node): return ast.unparse(node),'0'
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        a,b=_affine(node.operand); sign='-' if isinstance(node.op,ast.USub) else '+'
        return f'{sign}({a})',f'{sign}({b})'
    if isinstance(node,ast.BinOp):
        a,b=_affine(node.left);c,d=_affine(node.right)
        if isinstance(node.op,(ast.Add,ast.Sub)):
            op='+' if isinstance(node.op,ast.Add) else '-'
            return _arith(a,op,c),_arith(b,op,d)
        if isinstance(node.op,ast.Mult):
            if _has_hole(node.left) and _has_hole(node.right): raise ValueError('non-affine hole')
            return _arith(a,'*',c), _arith(b,'*',c) if _has_hole(node.left) else _arith(a,'*',d)
        if isinstance(node.op,ast.Div) and not _has_hole(node.right):
            return _arith(a,'/',c),_arith(b,'/',c)
    raise ValueError('hole under nonlinear operator or denominator: not supported in v1')


def validate_template(t: Template, n_features: int):
    if any(v>=n_features for v in t.variables): raise ValueError('unregistered variable')
    tree=ast.parse(t.expression,mode='eval').body
    if sum(isinstance(n,ast.Name) and n.id=='H0' for n in ast.walk(tree))!=1:
        raise ValueError('exactly one H0 occurrence required')
    # Validate all non-hole syntax against R2 allowlist; do not admit extra variables.
    r2.parse(ast.unparse(_replace_hole(tree,ast.Constant(value=1.))),n_features)
    a,b=_affine(tree)
    r2.parse(a,n_features);r2.parse(b,n_features)
    return tree,a,b


def parse_template_response(payload, n_features, settings=Settings()):
    """Strict provider-independent JSON contract; caller owns actual API request."""
    import json
    if isinstance(payload,str):
        if len(payload)>65536: raise ValueError('oversized template response')
        payload=json.loads(payload)
    if not isinstance(payload,dict) or set(payload)!={'templates'} or not isinstance(payload['templates'],list): raise ValueError('expected templates object')
    if not 1<=len(payload['templates'])<=settings.max_templates: raise ValueError('template count')
    out=[]
    for row in payload['templates']:
        if not isinstance(row,dict) or set(row)!={'id','expression','variables','max_nodes'}: raise ValueError('unexpected template fields')
        t=Template(**row,source='llm');validate_template(t,n_features)
        if t.max_nodes>settings.fragment_nodes: raise ValueError('fragment budget')
        out.append(t)
    if len({t.id for t in out})!=len(out): raise ValueError('duplicate template id')
    return out


def template_prompt(parent_expression, n_features, settings=Settings(), *, evidence_text=''):
    """Only pass authorized fit-side evidence. No provider call in this module."""
    if parent_expression is not None:r2.parse(parent_expression,n_features)
    return ('Propose mathematical skeletons, not reference answers. Return JSON only: '
            '{"templates":[{"id":"t1","expression":"x0+H0","variables":[0],"max_nodes":24}]}. '
            f'1..{settings.max_templates} templates, max_nodes <= {settings.fragment_nodes}. '
            f'Allowed inputs x0..x{n_features-1}. Exactly one bare H0; H0 may occur only affinely '
            '(addition/subtraction, multiplication or division by a hole-free expression). '
            'Use numeric constants; no code, unknown parameter names or functions of H0. '
            'Allow whole-expression H0 for new skeletons. Variables list constrains H0 only. '
            f'Parent: {parent_expression!r}. Fit-side evidence: {evidence_text}')


def fill_template(t, fragment, n_features):
    tree,_,_=validate_template(t,n_features);g=r2.parse(fragment,n_features)
    vs={int(n.id[1:]) for n in ast.walk(g) if isinstance(n,ast.Name) and n.id.startswith('x') and n.id[1:].isdigit()}
    if not vs or not vs<=set(t.variables):raise ValueError('fragment variable contract')
    if len(list(ast.walk(g)))>t.max_nodes:raise ValueError('fragment AST budget')
    out=ast.unparse(_replace_hole(tree,g));r2.parse(out,n_features)
    return out


def _nodes(tree):
    # Only expression-valued children; never replace function name, operator, etc.
    yield (),tree
    children=[]
    if isinstance(tree,ast.BinOp):children=[('left',tree.left),('right',tree.right)]
    elif isinstance(tree,ast.UnaryOp):children=[('operand',tree.operand)]
    elif isinstance(tree,ast.Call):children=[('arg0',tree.args[0])]
    for key,child in children:
        for path,n in _nodes(child):yield (key,)+path,n


def _at_path(tree,path,new):
    if not path:return copy.deepcopy(new)
    tree=copy.deepcopy(tree);key,*rest=path
    if key=='arg0':tree.args[0]=_at_path(tree.args[0],rest,new)
    else:setattr(tree,key,_at_path(getattr(tree,key),rest,new))
    return tree


def program_templates(n_features, parent_expression, settings=Settings()):
    """Root escape, additive repair and deterministic affine subtree replacements."""
    candidates=['H0']
    if parent_expression is not None:
        p=r2.parse(parent_expression,n_features)
        candidates.append(f'({parent_expression})+H0')
        candidates.extend(ast.unparse(_at_path(p,path,ast.Name(id='H0',ctx=ast.Load())))
                          for path,node in _nodes(p) if path and not isinstance(node,ast.Constant))
    out=[];seen=set()
    for expr in candidates:
        t=Template(f'program_{len(out)}',expr,tuple(range(n_features)),settings.fragment_nodes)
        try:validate_template(t,n_features)
        except ERRORS:continue
        key=ast.dump(ast.parse(expr,mode='eval'),include_attributes=False)
        if key in seen:continue
        seen.add(key);out.append(t)
        if len(out)>=settings.max_templates:break
    return out


def fragment_library(expressions,n_features,*,augmented=False):
    """Fit-independent syntax harvest; numerical checks occur on fit rows only."""
    out=[];seen=set()
    for expr in expressions:
        try:tree=r2.parse(expr,n_features+int(augmented))
        except ERRORS:continue
        for _,node in _nodes(tree):
            if not any(isinstance(n,ast.Name) and n.id.startswith('x') and n.id[1:].isdigit() for n in ast.walk(node)):continue
            text=ast.unparse(node)
            try:r2.parse(text,n_features)
            except ERRORS:continue
            key=ast.dump(node,include_attributes=False)
            if key not in seen:seen.add(key);out.append(text)
    return out


def gain_rows(y,mean,bank_logp,sigma,alpha):
    """Stable exact log mixture / Bank ratio; never exponentiate density ratio."""
    if not (np.isfinite(sigma) and sigma>0 and 0<alpha<1):raise ValueError('semantic anchors')
    logg=r2.logpdf(np.asarray(y),np.asarray(mean),sigma)
    out=np.logaddexp(math.log1p(-alpha),math.log(alpha)+(logg-np.asarray(bank_logp)))
    if not np.isfinite(out).all():raise ValueError('nonfinite semantic utility')
    return out


def responsibility_at_target(bank_logp,sigma,alpha):
    """Responsibility at the attainable mean y; local curvature is rho/sigma^2."""
    logmax=-math.log(sigma)-.5*math.log(2*math.pi)
    z=math.log(alpha)-math.log1p(-alpha)+(logmax-np.asarray(bank_logp))
    return np.exp(-np.logaddexp(0.,-z))


def semantic_intervals(y,a,b,bank_logp,sigma,alpha,tau=0.):
    """Diagnostic intervals only; not hard per-row acceptance requirements.
    For tau>=0; zero sensitivity and infeasible rows are explicit.
    """
    if not np.isfinite(tau) or tau<0 or tau>100:raise ValueError('tau must be finite in [0,100]')
    if not (np.isfinite(sigma) and sigma>0 and 0<alpha<1):raise ValueError('semantic anchors')
    y,a,b,lp=np.broadcast_arrays(*[np.asarray(v,float) for v in (y,a,b,bank_logp)])
    if not all(np.isfinite(v).all() for v in (y,a,b,lp)):raise ValueError('nonfinite interval input')
    logk=math.log1p(math.expm1(tau)/alpha)
    radius2=2*sigma*sigma*(-math.log(sigma)-.5*math.log(2*math.pi)-lp-logk)
    out=[]
    for yi,ai,bi,li,rr in zip(y.flat,a.flat,b.flat,lp.flat,radius2.flat):
        if bi==0:
            val=float(gain_rows(np.array([yi]),np.array([ai]),np.array([li]),sigma,alpha)[0])
            out.append({'status':'all_values' if val>=tau else 'infeasible_constant','lower':None,'upper':None});continue
        if rr<0:out.append({'status':'infeasible','lower':None,'upper':None});continue
        center=(yi-ai)/bi;rad=math.sqrt(rr)/abs(bi)
        if not np.isfinite([center-rad,center+rad]).all():out.append({'status':'numerically_unresolved','lower':None,'upper':None});continue
        out.append({'status':'bounded','lower':float(center-rad),'upper':float(center+rad)})
    return out


def _weighted_affine(a,b,g,y,rho):
    # Fit in output space, never divide by an insensitive b. LS is the shared
    # coefficient solver, reweighted by Bank responsibility for BCSC.
    w=np.sqrt(rho);A=np.column_stack([b,b*g]);Aw=A*w[:,None];yw=(y-a)*w
    if not np.isfinite(Aw).all() or not np.isfinite(yw).all():
        raise ValueError('nonfinite weighted hole design')
    # Rank must be invariant under a change of units of the fragment.
    scale = np.max(np.abs(Aw), axis=0)
    if np.any(scale == 0):
        raise ValueError('rank-deficient hole affine fit')
    normalized = Aw / scale
    if np.linalg.matrix_rank(normalized) < normalized.shape[1]:
        raise ValueError('rank-deficient hole affine fit')
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        return r2._fit_design(normalized, yw) / scale


def _family_terms(variables, policy, library):
    groups={}
    def add(k,v):groups.setdefault(k,[]).append((k,v))
    for v in library:add('library',v)
    for j in variables:
        x=f'x{j}';add('linear',x)
        if policy!='fractional':
            for a in (2,3,4):add('integer_power',f'{x}**{a}')
        if policy!='integer':
            for a in ('1/2','1/3','1/4'):add('fractional_power',f'{x}**({a})')
        for f in ('log','sin','cos','tanh'):add(f,f'{f}({x})')
        add('reciprocal',f'1/({x})')
    for i,j in combinations(variables,2):add('interaction',f'x{i}*x{j}')
    return [v for row in zip_longest(*groups.values()) for v in row if v is not None]


def _allocate(total,n):return [total//n+(i<total%n) for i in range(n)]


def _recursive_grammar(terms, variables, config, attempt_cap, assess, *, admit_pair=None):
    """Spend fixed per-layer budgets on at least one newly scored operand."""
    trace = []
    attempted = set()

    def score(rows, limit, depth):
        frontier = []
        if len(trace) >= limit:
            return frontier
        for family, expression in rows:
            if expression in attempted:
                continue
            attempted.add(expression)
            row = assess(family, expression, 'grammar')
            row['grammar_depth'] = depth
            trace.append(row)
            if row['status'] == 'scored':
                frontier.append((row['objective_loss'], expression))
            if len(trace) >= limit:
                break
        return sorted(frontier)[:config.beam_width]

    if config.grammar_depth == 1:
        score(terms, attempt_cap, 1)
        return trace
    initial = (attempt_cap + 1) // 2
    quotas = _allocate(attempt_cap - initial, config.grammar_depth - 1)
    frontier = score(terms[:initial], initial, 1)
    beam = frontier
    limit = initial
    for depth, quota in enumerate(quotas, start=2):
        limit += quota
        partners = list(dict.fromkeys(
            [expr for _, expr in beam] + [f'x{j}' for j in variables]))

        def compositions():
            for _, left in frontier:
                for right in partners:
                    if left == right:
                        continue
                    if admit_pair is not None and not admit_pair(depth, left, right):
                        continue
                    a, b = sorted((left, right))
                    yield 'sum', f'({a})+({b})'
                    yield 'product', f'({a})*({b})'
                    yield 'difference', f'({left})-({right})'
                    yield 'quotient', f'({left})/({right})'
                    yield 'quotient', f'({right})/({left})'

        next_frontier = score(compositions(), limit, depth)
        if not next_frontier:
            break
        beam = sorted(beam + next_frontier)[:config.beam_width]
        frontier = next_frontier
    score(terms[initial:], attempt_cap, 1)
    return trace


def _remap_fragment(expr,variables):
    tree=r2.parse(expr,len(variables))
    class Map(ast.NodeTransformer):
        def visit_Name(self,node):
            if node.id.startswith('x') and node.id[1:].isdigit():return ast.Name(id=f'x{variables[int(node.id[1:])]}',ctx=ast.Load())
            return node
    return ast.unparse(Map().visit(tree))


def _inner_split(n, config):
    n_validation = max(2, min(n // 4, config.max_input_points // 4))
    order = np.random.default_rng(config.seed).permutation(n)
    train_pool = order[n_validation:]
    train = train_pool[:config.max_input_points - n_validation]
    if len(train) < 4:
        raise ValueError('need >=4 inner training rows')
    return train, order[:n_validation], train_pool


def _search_template(t, fit, config, settings, mode, sigma, attempt_cap, proposal_cap, library,e2e):
    """Actual objective-dependent beam expansion on a fit-only inner split."""
    d=fit.X.shape[1];tree,aexpr,bexpr=validate_template(t,d)
    a=r2.evaluate(aexpr,fit.X);b=r2.evaluate(bexpr,fit.X)
    for z in (0.,1.,-.7):
        original=r2.evaluate(ast.unparse(_replace_hole(tree,ast.Constant(value=z))),fit.X)
        if not np.allclose(original,a+b*z,rtol=1e-8,atol=1e-10):raise ValueError('affine decomposition mismatch')
    if not np.any(b!=0):raise ValueError('hole has no influence on fit rows')
    bank_mode=mode=='bcsc';rho=responsibility_at_target(fit.logp,sigma,settings.anchor_alpha) if bank_mode else np.ones(len(a))
    # Fixed common generation subset; inner holdout is development search only.
    tr, va, tr_all = _inner_split(len(a), config)
    k = len(va)
    trace=[];seen=set();scored=[];e2e_trace=None;fit_count=0
    def assess(fam,expr,source):
        nonlocal fit_count
        row={'family':fam,'expression':expr,'source':source,'status':'rejected'}
        try:
            fill_template(t,expr,d);key=ast.dump(r2.parse(expr,d),include_attributes=False)
            if key in seen:row['status']='duplicate_syntax';return row
            seen.add(key);g=r2.evaluate(expr,fit.X)
            fit_count+=1;c=_weighted_affine(a[tr],b[tr],g[tr],fit.y[tr],rho[tr]);pred=a[va]+b[va]*(c[0]+c[1]*g[va])
            mse=r2._mse(fit.y[va],pred)
            gain=float(np.mean(gain_rows(fit.y[va],pred,fit.logp[va],sigma,settings.anchor_alpha)))
            score=-gain if bank_mode else mse
            row.update(status='scored',inner_mse=mse,inner_bank_gain=gain,objective_loss=score,inner_coefficients=c.tolist())
            scored.append((score,expr,fam,source))
        except ERRORS as e:row['reason']=f'{type(e).__name__}: {e}'
        return row
    if settings.backend in ('grammar','hybrid'):
        lib=[]
        for g in library:
            try:fill_template(t,g,d);lib.append(g)
            except ERRORS:pass
        terms=_family_terms(t.variables,config.family_policy,lib)
        if settings.grammar_composition == 'recursive':
            trace.extend(_recursive_grammar(terms, t.variables, config, attempt_cap, assess))
        else:
            initial=attempt_cap if config.grammar_depth==1 else (attempt_cap+1)//2
            for fam,expr in terms[:initial]:trace.append(assess(fam,expr,'grammar'))
            for depth in range(2,config.grammar_depth+1):
                beam=sorted(scored)[:config.beam_width]
                rows=[]
                for (_,u,_,_),(_,v,_,_) in combinations(beam,2):rows.extend([('sum',f'({u})+({v})'),('product',f'({u})*({v})')])
                for _,u,_,_ in beam:
                    for j in t.variables:rows.extend([('sum',f'({u})+x{j}'),('product',f'({u})*x{j}')])
                limit=attempt_cap if depth==config.grammar_depth else min(attempt_cap,len(trace)+max(1,attempt_cap//config.grammar_depth))
                for fam,expr in rows:
                    if len(trace)>=limit:break
                    trace.append(assess(fam,expr,'grammar'))
            for fam,expr in terms[initial:]:
                if len(trace)>=attempt_cap:break
                trace.append(assess(fam,expr,'grammar'))
    grammar_attempts=len(trace)
    if settings.backend in ('e2e','hybrid'):
        if e2e is None:raise ValueError('explicit trusted local E2E backend required')
        # E2E accepts point targets, not a custom loss. Sample informative
        # inner training rows with b^2 (ordinary) or rho*b^2 (BCSC).
        # If all rows fit under cap, use all; do not claim weighted E2E training.
        try:
            scale=max(float(np.max(np.abs(b[tr_all]))),np.finfo(float).tiny)
            valid=tr_all[np.abs(b[tr_all])>settings.min_abs_b_relative*scale]
            if len(valid)<4:raise ValueError('insufficient invertible E2E rows')
            z=(fit.y[valid]-a[valid])/b[valid]
            keep=np.isfinite(z);valid=valid[keep];z=z[keep]
            if len(valid)<4:raise ValueError('nonfinite inverse target')
            w=rho[valid]*(b[valid]/scale)**2
            # Reserve the same point cap per backend; fixed inner split; no duplicate rows.
            cap=min(config.max_input_points-k,len(valid))
            if cap<len(valid):
                if np.count_nonzero(w)<cap or not np.isfinite(w.sum()) or w.sum()<=0:raise ValueError('insufficient positive sampling weights')
                take=np.sort(np.random.default_rng(config.seed).choice(len(valid),cap,replace=False,p=w/w.sum()));valid=valid[take];z=z[take]
        except ERRORS as error:
            e2e_trace = {'status': 'input_unavailable', 'call_attempted': False,
                         'reason': f'{type(error).__name__}: {error}'}
        else:
            local_cap = proposal_cap if settings.backend == 'e2e' else (proposal_cap + 1) // 2
            backend_config = replace(config, proposal_cap=local_cap,
                                     top_k=min(config.top_k, local_cap))
            local_X = fit.X[valid][:, t.variables]
            e2e_trace = {'call_attempted': True, 'row_ids': [fit.ids[j] for j in valid],
                         'local_variable_to_global': list(t.variables), 'slot_cap': local_cap,
                         'weighted_objective_supported': False}
            try:
                rows, meta = e2e(local_X.copy(), z.copy(), backend_config)
                if not isinstance(meta, dict) or not isinstance(rows, (list, tuple)) or not all(
                    isinstance(row, dict) and (row.get('error') or isinstance(row.get('expression'), str))
                    for row in rows
                ):
                    raise ValueError('invalid E2E ranked response contract')
            except Exception as error:
                e2e_trace.update(status='backend_failed', reason=f'{type(error).__name__}: {error}')
            else:
                e2e_trace.update(status='returned', metadata=meta, returned=len(rows))
                for upstream in rows[:local_cap]:
                    try:
                        if upstream.get('error'):
                            raise ValueError(upstream['error'])
                        local = upstream['expression']
                        text = _remap_fragment(local, t.variables)
                        # Worker checks the raw tree in local coordinates.
                        # Check the final remap to original coordinates as well.
                        before = r2.evaluate(local, local_X)
                        after = r2.evaluate(text, fit.X[valid])
                        if not np.array_equal(before, after):
                            raise ValueError('E2E local-to-global variable remap mismatch')
                        result = assess('e2e', text, 'e2e')
                        result['variable_remap_verified'] = True
                    except ERRORS as error:
                        result = {'source': 'e2e', 'expression': upstream.get('expression'),
                                  'status': 'rejected', 'reason': str(error)}
                    result['upstream_record'] = dict(upstream)
                    trace.append(result)
    # Both arms use identical final candidate quota, with exact inner objective ranking.
    # Hybrid reserves available slots for both sources, then fills unused slots.
    ranked=sorted(scored);chosen=[];keys=set()
    def take(rows,n):
        added=0
        for row in rows:
            if added>=n or len(chosen)>=proposal_cap:break
            if row[1] not in keys:keys.add(row[1]);chosen.append(row);added+=1
    if settings.backend=='hybrid':
        take([s for s in ranked if s[3]=='grammar'],proposal_cap//2)
        take([s for s in ranked if s[3]=='e2e'],(proposal_cap+1)//2)
    take(ranked,proposal_cap-len(chosen))
    intervals=semantic_intervals(fit.y,a,b,fit.logp,sigma,settings.anchor_alpha)
    counts={}
    for i in intervals:counts[i['status']]=counts.get(i['status'],0)+1
    return chosen,{'template':asdict(t),'a':aexpr,'b':bexpr,'attempts':trace,'grammar_attempts':grammar_attempts,'inner_fits':fit_count,
                   'inner_train_ids':[fit.ids[j] for j in tr],'inner_validation_ids':[fit.ids[j] for j in va],
                   'e2e':e2e_trace,'interval_status_counts':counts,'rho_range':[float(rho.min()),float(rho.max())]},(a,b,rho)


def _complete_candidate(t,fragment,fit,cal,sel,config,a,b,rho,sigma_floor,record):
    d=fit.X.shape[1];g=r2.evaluate(fragment,fit.X)
    c=_weighted_affine(a,b,g,fit.y,rho)
    # Program fills exact AST. Numeric affine shell is part of the materialized
    # candidate; inner nonlinear constants remain fixed under existing S3 policy.
    tree,_,_=validate_template(t,d)
    fill=f'({float(c[0]):.17g})+({float(c[1]):.17g})*({fragment})'
    material=ast.unparse(_replace_hole(tree,r2.parse(fill,d)))
    p0=r2.evaluate(material,fit.X);expected=a+b*(c[0]+c[1]*g)
    if not np.allclose(p0,expected,rtol=1e-8,atol=1e-10):raise ValueError('AST semantic mismatch')
    record.update(materialized_expression=material,hole_coefficients=c.tolist(),construction_status='verified')
    support=tuple(sorted(set(r2.compile_fixed_formula_support(material,d))|{'intercept'}))
    record.update(compilation_status='compiled',support=list(support))
    A=r2._design(support,fit.X);beta=r2._fit_design(A,fit.y)
    pc=r2._design(support,cal.X)@beta;ps=r2._design(support,sel.X)@beta
    sigma=max(math.sqrt(r2._mse(cal.y,pc)),sigma_floor)
    alpha=r2.calibrate_alpha(cal.logp,r2.logpdf(cal.y,pc,sigma),config.alpha_max)
    gain=float(np.mean(r2.mixture(sel.logp,r2.logpdf(sel.y,ps,sigma),alpha)-sel.logp))
    return {'status':'scored','materialized_expression':material,'fitted_expression':r2._render(support,beta,d),'support':list(support),'coefficients':beta.tolist(),
            'hole_coefficients':c.tolist(),'sigma':sigma,'alpha':alpha,'selection_mse':r2._mse(sel.y,ps),'selection_bank_logscore_gain':gain,
            'complexity':len(list(ast.walk(r2.parse(material,d))))}


def _winners(rows):
    valid=[r for r in rows if r['status']=='scored']
    p=sorted(valid,key=lambda r:(-r['selection_bank_logscore_gain'],r['selection_mse'],r['complexity'],r['rank']))
    s=sorted(valid,key=lambda r:(r['selection_mse'],r['complexity'],r['rank']))
    return {'predictive':p[0]['rank'] if p else None,'standalone':s[0]['rank'] if s else None}


def run_search(fit,cal,sel,*,config=r2.Config(),settings=Settings(),parent_expression=None,bank_expression=None,templates=None,library_expressions=(),e2e:Callable|None=None):
    """All arms frozen before diagnosis. R2 baseline unchanged, B/C matched."""
    blocks=(fit,cal,sel);r2.validate_blocks(blocks,('fit','calibration','selection'))
    if fit.logp is None:raise ValueError('actual frozen Bank log densities required, no MSE fallback')
    if settings.backend in ('e2e','hybrid') and e2e is None:raise ValueError('E2E backend required')
    if config.max_input_points<8 or len(fit.y)<8:raise ValueError('>=8 fit points required')
    if settings.anchor_alpha>config.alpha_max:raise ValueError('anchor_alpha exceeds registered mixture cap')
    r2._verify_parent(blocks,parent_expression,'parent');r2._verify_parent(blocks,bank_expression,'bank')
    d=fit.X.shape[1];ts=program_templates(d,parent_expression,settings) if templates is None else list(templates)
    if not ts or len(ts)>settings.max_templates or len(ts)>config.proposal_cap or len({t.id for t in ts})!=len(ts):raise ValueError('template count/id or insufficient candidate budget')
    for t in ts:
        validate_template(t,d)
        if t.max_nodes>settings.fragment_nodes:raise ValueError('template fragment budget')
    library=fragment_library([*([parent_expression] if parent_expression else []),*library_expressions],d)[:settings.max_library_fragments]
    # Fixed anchors estimated only on fit (not candidate-specific calibration).
    floor=max(float(np.std(fit.y))*config.noise_floor_relative,1e-12)
    inner_train, _, _ = _inner_split(len(fit.y), config)
    inner_floor = max(float(np.std(fit.y[inner_train])) * config.noise_floor_relative, 1e-12)
    sigma = max(math.sqrt(r2._mse(fit.y[inner_train], fit.bank[inner_train])) *
                settings.anchor_sigma_multiplier, inner_floor)
    start=time.monotonic();base=r2.run_search(*blocks,config=config,arms=(settings.r2_arm,),parent_expr=parent_expression,bank_expr=bank_expression,e2e=e2e)
    ba=base['arms'][settings.r2_arm];rows=ba['records']
    if settings.reuse_r2_fragments:
        # R2 v1 raw proposals originate on fit rows. Only raw expressions with
        # successful fit-side numerical evaluation, in original generation order.
        # Never use winner, selection score or fitted-on-calibration coefficients.
        raw=[r['raw_expression'] for r in rows if 'raw_analysis_fit_mse' in r and r.get('raw_expression')]
        extra=fragment_library(raw,d,augmented=r2.ARMS[settings.r2_arm][1] in ('bank','parent'))
        library=list(dict.fromkeys(library+extra))[:settings.max_library_fragments]
    arms={'r2':{'records':rows,'winners':_winners(rows),'status':ba['status'],'baseline_arm':settings.r2_arm,'elapsed_seconds':time.monotonic()-start,'r2_trace':ba['backend_trace'],'r2_raw_count':ba['raw_count']}}
    if settings.paired_grammar_ablation:
        completion_arms = (
            ('bcsc', 'bcsc', settings),
            ('bcsc_recursive', 'bcsc', replace(settings, grammar_composition='recursive',
                                               paired_grammar_ablation=False)),
        )
    else:
        completion_arms = (('ordinary_completion', 'ordinary_completion', settings), ('bcsc', 'bcsc', settings))
    for arm_name, mode, arm_settings in completion_arms:
        start=time.monotonic();records=[];search=[];seen=set()
        for t,ac,pc in zip(ts,_allocate(config.grammar_attempt_cap,len(ts)),_allocate(config.proposal_cap,len(ts))):
            try:chosen,trace,(a,b,rho)=_search_template(t,fit,config,arm_settings,mode,sigma,ac,pc,library,e2e)
            except ERRORS as e:search.append({'template':asdict(t),'status':'rejected','reason':str(e)});continue
            search.append(trace)
            for loss,g,family,source in chosen:
                row={'rank':len(records)+1,'template_id':t.id,'fragment':g,'source':source,'family':family,'inner_objective_loss':loss}
                try:
                    row['raw_completed_expression']=fill_template(t,g,d)
                    row.update(_complete_candidate(t,g,fit,cal,sel,config,a,b,rho,floor,row));key=tuple(row['support'])
                    if key in seen:row['status']='duplicate_support'
                    else:seen.add(key)
                except ERRORS as e:row.update(status='rejected',reason=f'{type(e).__name__}: {e}')
                records.append(row)
        backend_traces = [entry['e2e'] for entry in search if entry.get('e2e')]
        failed_calls = sum(item['status'] == 'backend_failed' for item in backend_traces)
        returned_calls = sum(item['status'] == 'returned' for item in backend_traces)
        status = 'completed_search'
        if failed_calls:
            status = ('backend_failed' if settings.backend == 'e2e' and not returned_calls
                      else 'partial_backend_failure')
        arms[arm_name]={'records':records,'winners':_winners(records),'status':status,'search_trace':search,'elapsed_seconds':time.monotonic()-start,
                    'search_objective':mode,'grammar_composition':arm_settings.grammar_composition,
                    'e2e_failure_count': failed_calls, 'e2e_returned_count': returned_calls,
                    'e2e_input_unavailable_count': sum(item['status'] == 'input_unavailable' for item in backend_traces),
                    'grammar_attempt_count':sum(s.get('grammar_attempts',0) for s in search),'inner_fit_count':sum(s.get('inner_fits',0) for s in search),
                    'e2e_call_count':sum(bool((s.get('e2e') or {}).get('call_attempted')) for s in search),'final_candidate_attempts':len(records)}
    out={'schema':VERSION,'bank_id':fit.bank_id,'role_hashes':{b.role:b.identity() for b in blocks},'config':asdict(config),'settings':asdict(settings),
         'implementation_revision':'bcsc-affine-hole-recursive-grammar-v1',
         'anchor_fit_ids':[fit.ids[j] for j in inner_train], 'anchor_sigma':sigma,'anchor_alpha':settings.anchor_alpha,'templates':[asdict(t) for t in ts],'library':library,'arms':arms,'r2_freeze_hash':base['freeze_hash'],'r2_frozen':base,
         'resource_note':'B/C matched configured caps; R2 backend costs and actual attempts may differ. If reuse_r2_fragments, B/C additionally incur full baseline generation cost.',
         'backend_family_matched':r2.ARMS[settings.r2_arm][0]==settings.backend,
         'claim':'development only; no topology claim; no admission; R2 baseline is the supplied local R2 implementation/configuration'}
    out['freeze_hash']=r2.digest(out);return out


def evaluate_frozen(frozen,diagnosis,*,development_blocks):
    if frozen.get('schema')!=VERSION or r2.digest({k:v for k,v in frozen.items() if k!='freeze_hash'})!=frozen.get('freeze_hash'):raise ValueError('invalid BCSC freeze')
    r2.validate_blocks([*development_blocks,diagnosis],('fit','calibration','selection','diagnosis'))
    for b in development_blocks:
        if frozen['role_hashes'][b.role]!=b.identity():raise ValueError('development data changed')
    r2._verify_parent([diagnosis],frozen['r2_frozen']['parent_expression'],'parent')
    r2._verify_parent([diagnosis],frozen['r2_frozen']['bank_expression'],'bank')
    base=r2._mse(diagnosis.y,diagnosis.bank);out={}
    for arm,val in frozen['arms'].items():
        results={}
        for path,rank in val['winners'].items():
            row=next((r for r in val['records'] if r['rank']==rank),None)
            result={'status':'backend_failed' if val.get('status')=='backend_failed' else 'no_scored_candidate','rank':rank,'bank_gain':None,'candidate_mse':None}
            if row is not None:
                try:
                    p=r2._design(row['support'],diagnosis.X)@np.asarray(row['coefficients']);alpha=row['alpha'];sigma=row['sigma']
                    result.update(status='evaluated',bank_gain=float(np.mean(r2.mixture(diagnosis.logp,r2.logpdf(diagnosis.y,p,sigma),alpha)-diagnosis.logp)),
                                  candidate_mse=r2._mse(diagnosis.y,p),mixture_mean_mse=r2._mse(diagnosis.y,(1-alpha)*diagnosis.bank+alpha*p),
                                  expression=row['fitted_expression'],template=row['materialized_expression'])
                except ERRORS as e:result.update(status='diagnosis_failure',reason=str(e))
            results[path]=result
        out[arm]={'paths':results,'search_status':val['status'],'scored_count':sum(r['status']=='scored' for r in val['records']), 'baseline_bank_mse':base}
    return {'freeze_hash':frozen['freeze_hash'],'diagnosis_hash':diagnosis.identity(),'arms':out,'status':'DEVELOPMENT_ONLY'}


def candidate_pool(frozen):
    """Post-freeze structural evaluator input; no truth is read here."""
    if frozen.get('schema')!=VERSION or r2.digest({k:v for k,v in frozen.items() if k!='freeze_hash'})!=frozen.get('freeze_hash'):raise ValueError('invalid freeze')
    return {name:[{k:r.get(k) for k in ('rank','template_id','fragment','raw_completed_expression','materialized_expression','fitted_expression','status','construction_status','compilation_status')} for r in a['records'] if r.get('materialized_expression') or r.get('raw_completed_expression')] for name,a in frozen['arms'].items()}


def attempted_constructions(frozen):
    """Export fit-side inner-scored structures, before final candidate promotion.
    Rejected fragments and exact source expressions remain in search_trace.
    These are hypothetical raw constructions, not final fitted equations.
    """
    if frozen.get('schema')!=VERSION or r2.digest({k:v for k,v in frozen.items() if k!='freeze_hash'})!=frozen.get('freeze_hash'):raise ValueError('invalid freeze')
    d=frozen['r2_frozen']['n_features'];out={}
    for name, arm in frozen['arms'].items():
        if 'search_trace' not in arm:
            continue
        rows=[]
        for ttrace in arm['search_trace']:
            if 'attempts' not in ttrace:continue
            t=Template(**ttrace['template'])
            for i,a in enumerate(ttrace['attempts']):
                if a['status']!='scored':continue
                rows.append({'template_id':t.id,'attempt_index':i,'fragment':a['expression'],'raw_completed_expression':fill_template(t,a['expression'],d),'source':a['source'],'objective_loss':a['objective_loss']})
        out[name]=rows
    return out
