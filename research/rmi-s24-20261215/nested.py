"""Fit-only search using the original RMI expression, domain and cost conventions."""
from __future__ import annotations
import ast
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import re
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'rmi_reciprocal_repair_20261215'/'corrected'))
import external_declared_runner as core
from support_search import render

sys.path.insert(0,str(HERE/'RMI_S24_RESEARCH_SYNC_AND_SOLUTION'))
from context_kernel import profile, calibrate_profile

ARMS = ('G0','G1','G2','G3','G4')
CALLS_PER_START = 8
STARTS = (0.75, 1.25)
BOUNDS = (0.25, 3.0)
NODE_CAP = 20
LIMITS = dict(ast_attempts=2400, designs=12500, svd=12500, optimizer=130,
              cpu_seconds=60, wall_seconds=100)
REJECT = (ValueError, ArithmeticError, SyntaxError, np.linalg.LinAlgError)
OPERATORS = ('+','-','*','/')
FUNCTIONS = ('abs','exp','log','sqrt','sin','cos','tanh')
PARAMETER = re.compile(r'\bp\b')


class BudgetExceeded(Exception):
    pass


class Ledger:
    def __init__(self, limits=None):
        self.count = Counter()
        self.limits = dict(LIMITS if limits is None else limits)
        self.wall = time.perf_counter()
        self.cpu = time.process_time()

    def elapsed(self):
        return dict(cpu_seconds=time.process_time()-self.cpu,
                    wall_seconds=time.perf_counter()-self.wall)

    def charge(self, key):
        if self.count[key] >= self.limits[key] or any(
            spent >= self.limits[name] for name,spent in self.elapsed().items()
        ):
            raise BudgetExceeded(key)
        self.count[key] += 1


def instantiate(template, parameter=0.75):
    return PARAMETER.sub(repr(float(parameter)), template)


def checked(expr, domain, ledger, *, reserve=0):
    ledger.charge('ast_attempts')
    tree, nodes, variables = core.parse(expr,len(domain))
    if nodes+reserve>NODE_CAP:
        ledger.count['CAP'] += 1
        return None
    cert = core.proof_on(expr,domain)
    if cert['status']!='PROVEN_ON_DOMAIN':
        ledger.count['NOT_PROVEN'] += 1
        for reason in {a['requirement'] for a in cert['issues']}:
            ledger.count[reason] += 1
        return None
    return tree,nodes,tuple(cert['output_signs']),tuple(sorted(variables))


def operations(expr, primitives, permit_parameter):
    for name in FUNCTIONS:
        yield f'{name}({expr})'
        if permit_parameter:
            yield f'{name}(p*({expr}))'
            yield f'{name}(p+({expr}))'
    for exp in (2, 3, 0.5, -1, -2):
        yield f'({expr})**{exp}'
    for term in primitives:
        for op in OPERATORS:
            if op in ('+','*'):
                left,right=sorted((expr,term))
            else:
                left,right=expr,term
            yield f'({left}){op}({right})'
            if op in ('-','/'):
                yield f'({right}){op}({left})'


def recursive_edits(template, primitives):
    tree=ast.parse(template,mode='eval').body
    text=ast.unparse(tree)
    slots=[(node.col_offset,node.end_col_offset) for node in
           ast.walk(ast.parse(text,mode='eval').body)
           if isinstance(node,(ast.Call,ast.BinOp,ast.Name)) and (
                isinstance(node, (ast.Call,ast.BinOp)) or re.fullmatch(r'x\d+',node.id))]
    for start,end in sorted(set(slots)):
        for replacement in operations(text[start:end],primitives,'p' not in text):
            yield f'{text[:start]}({replacement}){text[end:]}'


def select_order(rng, items, n):
    order=rng.permutation(len(items))
    return [items[i] for i in order[:n]]


def make_folds(X,seed):
    _, inverse=np.unique(X,axis=0,return_inverse=True)
    inverse=inverse.reshape(-1)
    ids=np.random.default_rng(seed).permutation(int(inverse.max())+1)
    if len(ids)<3:
        raise ValueError('Insufficient distinct input rows')
    folds=np.empty(len(ids),dtype=int)
    folds[ids]=np.arange(len(ids))%3
    return folds[inverse]


def design(expr, X, ledger):
    ledger.charge('designs')
    h=core.pred(expr,X)
    if not np.isfinite(h).all():
        raise ValueError('Nonfinite inner term')
    return np.column_stack((np.ones(len(X)),h))


def fit(template,X,y,domain,ledger,calibrate):
    def certify(expr):
        return checked(expr,domain,ledger,reserve=4)
    def matrix(expr):
        return design(expr,X,ledger)
    best=None
    if calibrate and PARAMETER.search(template):
        for start in STARTS:
            ledger.charge('optimizer')
            def build(theta):
                ledger.charge('svd')
                return matrix(instantiate(template,theta[0]))
            r=calibrate_profile(build,lambda t: bool(certify(instantiate(template,t[0]))),
                                y,[BOUNDS],[[start]],CALLS_PER_START)
            ledger.count['objective_calls'] += r['calls']
            ledger.count.update(r['rejections'])
            if r['best'] and (best is None or r['best']['mse']<best['mse']):
                best=r['best']
        if best is None:
            raise ValueError('No feasible calibrated iterate')
        expr=instantiate(template,best['theta'][0]); coef=best['coef']
    else:
        expr=instantiate(template)
        if not certify(expr):
            raise ValueError('Fixed expression failed proof')
        ledger.charge('svd')
        coef=profile(matrix(expr),y)['coef']
    return expr,coef


def folded(template,X,y,domain,folds,ledger,calibrate):
    held_predictions=np.empty(len(X))
    models=[]
    for k in range(3):
        held=folds==k
        expr,coef=fit(template,X[~held],y[~held],domain,ledger,calibrate)
        held_predictions[held]=design(expr,X[held],ledger)@coef
        models.append((expr,coef))
    error=held_predictions-y
    loss=float(error@error)
    if not np.isfinite(loss):
        raise ValueError('Nonfinite fold loss')
    return loss,models


def projection_credit(parent,child,coef,X,y,ledger):
    matrix=design(parent,X,ledger)
    difference=coef[-1]*(design(child,X,ledger)[:,1]-matrix[:,1])
    ledger.charge('svd')
    result=profile(matrix,y)
    Q=result['Q']
    z=difference-Q@(Q.T@difference)
    zz=float(z@z); rz=float(result['residual']@z)
    if not np.isfinite([zz,rz]).all() or zz<=1e-22*float(difference@difference):
        ledger.count['LOCAL_DIRECTION_UNRESOLVED'] += 1
        return 0.0
    step=np.clip(rz/zz,0.,0.25)  # secant, only steps toward the proposed discrete edit
    return float(2*step*rz-step**2*zz)


def exported(template,X,y,domain,ledger,calibrate):
    expr,coef=fit(template,X,y,domain,ledger,calibrate)
    formula=render(['1',expr],coef)
    info=checked(formula,domain,ledger)
    if info is None:
        return None
    ledger.charge('designs')
    fitted=core.pred(formula,X)
    if not np.allclose(fitted,design(expr,X,ledger)@coef,rtol=1e-9,atol=1e-10):
        ledger.count['EXPORT_MISMATCH']+=1
        return None
    return dict(expression=formula,nodes=info[1],template=template)


def search(X,y,domain,dictionary,seed,arm,limits=None):
    ledger=Ledger(limits)
    rng=np.random.default_rng(seed)
    placebo=np.random.default_rng(seed+1)
    folds=make_folds(X,seed)
    calibrate=arm in ('G2','G3','G4')
    old=sorted(set(row['expression'] for row in dictionary if row['mask']))
    primitives=[str(j) for j in (1,2)]+[f'x{i}' for i in range(X.shape[1])]
    starts=select_order(rng,old,min(12,len(old)))
    # Both language arms evaluate as many initial entries. The recursive arm
    # reserves half the initial entries for novel, proof-checked expressions.
    initial=starts if arm=='G0' else starts[:6]
    result={}; trials=[]; tested=set(); skeletons=[]

    def normalized(t):
        return ast.unparse(ast.parse(t,mode='eval').body)

    def consider(t,depth,parent=None):
        t=normalized(t)
        if t in tested:
            return None
        tested.add(t)
        info=checked(instantiate(t),domain,ledger,reserve=4)
        if not info:
            return None
        try:
            loss,models=folded(t,X,y,domain,folds,ledger,calibrate)
            entry=exported(t,X,y,domain,ledger,calibrate)
        except REJECT as e:
            ledger.count['FIT_REJECT']+=1
            trials.append(dict(depth=depth,template=t,failure=str(e),cost=dict(ledger.count)))
            return None
        if entry:
            entry.update(depth=depth,parent=parent,cv_sse=loss,cost=dict(ledger.count),
                         elapsed=ledger.elapsed())
            result.setdefault(entry['expression'],entry)
            skeletons.append(dict(template=t,cv_sse=loss,depth=depth,parent=parent))
        return dict(t=t,loss=loss,models=models)

    frontier=[]
    status='COMPLETE'
    try:
        if arm!='G0':
            candidates=sorted({t for p in starts for t in operations(p,primitives,True)})
            for t in select_order(rng,candidates,100):
                if len(initial)==12:
                    break
                if checked(instantiate(t),domain,ledger,reserve=4):
                    initial.append(t)
        for t in initial:
            item=consider(t,0)
            if item:
                frontier.append(item)
        for depth in (1,2):
            parents=sorted(frontier,key=lambda a:(a['loss'],a['t']))[:4]
            proposals={}
            for parent in parents:
                t=parent['t']
                candidates=old if arm=='G0' else sorted(set(recursive_edits(t,primitives)))
                for child in select_order(rng,candidates,min(50,len(candidates))):
                    child=normalized(child)
                    if child in tested or child in proposals:
                        continue
                    info=checked(instantiate(child),domain,ledger,reserve=4)
                    if info:
                        proposals[child]=(parent,info)
                    if sum(p is parent for p,i in proposals.values())==8:
                        break
            evaluated=[]
            for child,(parent,info) in proposals.items():
                try:
                    loss,_=folded(child,X,y,domain,folds,ledger,False)
                    # Pre-ranking uses a single common fixed-literal fit.
                    # Calibrated exact evaluation is reserved for selected edits.
                    credit=sum(projection_credit(expr,instantiate(child),coef,X[folds!=k],
                                                 y[folds!=k],ledger)
                               for k,(expr,coef) in enumerate(parent['models']))
                except REJECT as e:
                    ledger.count['PROBE_REJECT']+=1
                    trials.append(dict(depth=depth,template=child,failure=str(e)))
                    continue
                evaluated.append(dict(child=child,parent=parent['t'],fixed_loss=loss,
                    credit=credit, stratum=(info[1],info[2],bool(PARAMETER.search(child)))))
            if arm=='G4':
                strata=defaultdict(list)
                for row in evaluated:
                    strata[row['stratum']].append(row)
                for group in strata.values():
                    values=placebo.permutation([row['credit'] for row in group])
                    for row,value in zip(group,values):
                        row['shuffled']=float(value)
                        ledger.count['PLACEBO_MOVED']+=int(value!=row['credit'])
            reservoir=select_order(rng,evaluated,2)
            remaining=[r for r in evaluated if r not in reservoir]
            def priority(row):
                if arm=='G3':
                    return (-row['credit'],row['fixed_loss'],row['child'])
                if arm=='G4':
                    return (-row['shuffled'],row['fixed_loss'],row['child'])
                return (row['fixed_loss'],row['child'])
            chosen=reservoir+sorted(remaining,key=priority)[:6]
            trials.extend(dict(r,depth=depth,chosen=r in chosen) for r in evaluated)
            frontier=list(frontier)
            for row in chosen:
                item=consider(row['child'],depth,row['parent'])
                if item:
                    frontier.append(item)
    except BudgetExceeded as e:
        status=f'BUDGET_EXHAUSTED:{e}'
    return dict(status=status,candidates=list(result.values()),skeletons=skeletons,trials=trials,
                cost=dict(ledger.count),elapsed=ledger.elapsed())
