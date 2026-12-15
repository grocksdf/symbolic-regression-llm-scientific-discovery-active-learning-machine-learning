"""Bounded, parameter-aware diagnostics; no dataset/provider readers or fitting.

Canonical equality is sufficient but incomplete; failure to prove equality is
UNRESOLVED, never proof of inequivalence. Numeric fidelity is reported apart
from symbolic recovery. This is not the benchmark's LLM-judge symbolic accuracy.
"""
from dataclasses import asdict,dataclass,fields
import ast
import math
import numpy as np
import sympy as sp
from hypothesis_mvp.discovery.formula_recovery import _parse,_topology,FormulaNotEvaluable
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import (
    compile_fixed_formula_support,decode_fixed_formula_term)
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from scripts.reference_regression_predictive import ReferenceRegression
from scripts.fitted_formula_export import export_component

@dataclass(frozen=True)
class EvaluationPolicy:
    raw_ast_nodes:int=512
    max_component_terms:int=32
    relative_tolerance:float=.1
    relative_denominator_floor:float=1e-12
    def __post_init__(self):
        if (type(self.raw_ast_nodes) is not int or not 1<=self.raw_ast_nodes<=512
                or type(self.max_component_terms) is not int or not 1<=self.max_component_terms<=32
                or isinstance(self.relative_tolerance,bool) or not math.isfinite(self.relative_tolerance)
                or not 0<self.relative_tolerance<1
                or not math.isfinite(self.relative_denominator_floor) or self.relative_denominator_floor<=0):
            raise ValueError('explicit bounded evaluation policy required')
    @property
    def identity(self):return digest(asdict(self))

def _component(component,n_features,policy):
    exported=export_component(component,n_features=n_features)
    support=component['support']
    if len(support)>policy.max_component_terms:raise FormulaNotEvaluable('component-term-budget')
    model=ReferenceRegression(**{f.name:component['predictor'][f.name] for f in fields(ReferenceRegression)})
    pieces=[];nodes=0
    names=tuple(f'x{i}' for i in range(n_features))
    for term,coefficient,scale in zip(support,model.coefficients,model.column_scales):
        expression='1' if term=='intercept' else decode_fixed_formula_term(term,n_features)
        basis,_=_parse(expression,names,truth=False,max_ast_nodes=policy.raw_ast_nodes)
        amplitude=float(coefficient)/float(scale)
        if not math.isfinite(amplitude):raise FormulaNotEvaluable('nonfinite-export-amplitude')
        pieces.append(sp.Rational(str(amplitude))*basis)
        nodes+=len(list(ast.walk(ast.parse(expression,mode='eval'))))
    return sp.Add(*pieces),model,exported,exported['ast_nodes']

def assess_symbolic(candidate,truth,input_symbols,*,parameter_bindings=None,policy=EvaluationPolicy()):
    """candidate is raw text OR one reference component, not a whole mixture.

    Registered parameter bindings may instantiate truth; never estimate them
    from the candidate or any evaluation response. No simplification search.
    """
    if not isinstance(policy,EvaluationPolicy):raise ValueError('typed policy required')
    try:
        reference,parameters=_parse(truth,input_symbols,truth=True,max_ast_nodes=policy.raw_ast_nodes)
        if isinstance(candidate,str):
            compile_fixed_formula_support(candidate,len(input_symbols))
            proposal,_=_parse(candidate,input_symbols,truth=False,max_ast_nodes=policy.raw_ast_nodes)
            complexity=len(list(ast.walk(ast.parse(candidate,mode='eval'))))
            origin='raw_formula';identity=digest(candidate)
        else:
            proposal,_,exported,complexity=_component(candidate,len(input_symbols),policy)
            origin='reference_fitted_component';identity=digest(exported)
        target=reference
        if parameter_bindings is not None:
            if (not isinstance(parameter_bindings,dict) or set(parameter_bindings)!=set(parameters)
                    or any(type(v) not in (int,float) or not math.isfinite(v) for v in parameter_bindings.values())):
                raise FormulaNotEvaluable('invalid-registered-parameter-bindings')
            target=reference.subs({sp.Symbol(k):sp.Rational(str(v)) for k,v in parameter_bindings.items()})
        exact=None if parameters and parameter_bindings is None else (
            True if proposal==target or proposal-target==0 else None)
        inputs=frozenset(sp.Symbol(f'x{i}') for i in range(len(input_symbols)))
        topology=_topology(proposal,inputs)==_topology(reference,inputs)
        return {'schema':'bounded-fitted-formula-assessment-v1','policy_identity':policy.identity,
            'candidate_identity':identity,'candidate_origin':origin,
            'canonical_exact':exact,'exact_status':'proven_equal' if exact else 'unresolved',
            'topology_match':topology,'topology_is_parameter_recovery':False,
            'unbound_truth_parameters':list(parameters),'parameter_bindings_registered':parameter_bindings is not None,
            'returned_expression_ast_nodes':complexity,'applicability':'evaluated',
            'official_llm_judge_accuracy':False,'recovery_success_claimed':False}
    except (FormulaNotEvaluable,ValueError,TypeError,KeyError,SyntaxError,RecursionError) as error:
        return {'schema':'bounded-fitted-formula-assessment-v1','policy_identity':policy.identity,
            'applicability':'not_evaluable','reason':str(error),'canonical_exact':None,
            'topology_match':None,'recovery_success_claimed':False}

def numeric_fidelity(prediction,targets,*,policy=EvaluationPolicy()):
    """Failure-inclusive arrays; all-point and pointwise accuracy are distinct.

    NMSE is untrimmed MSE / empirical target variance, with no variance floor or
    clipping. Constant targets yield NMSE unresolved. Zero-target handling for
    relative error uses the explicitly registered floor, not an accuracy claim.
    """
    y=np.asarray(targets,dtype=float);p=np.asarray(prediction,dtype=float)
    if y.ndim!=1 or not len(y) or not np.isfinite(y).all():raise ValueError('finite nonempty vector targets required')
    if p.shape!=y.shape or not np.isfinite(p).all():
        return {'status':'prediction_failure','all_point_accuracy':0.,'pointwise_accuracy':0.,
            'nmse':None,'rmse':None,'policy_identity':policy.identity,'rows_dropped':0}
    try:
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            mse=float(np.mean((p-y)**2));variance=float(np.var(y))
            relative=np.abs(p-y)/np.maximum(np.abs(y),policy.relative_denominator_floor)
            nmse=mse/variance if variance>0 else None
        if not np.isfinite(mse) or not np.isfinite(variance) or (nmse is not None and not math.isfinite(nmse)):
            raise FloatingPointError('nonfinite metric')
    except FloatingPointError:
        return {'status':'numerical_failure','all_point_accuracy':0.,'pointwise_accuracy':0.,
            'nmse':None,'rmse':None,'policy_identity':policy.identity,'rows_dropped':0}
    return {'status':'evaluated','nmse':nmse,'rmse':math.sqrt(mse),
        'all_point_accuracy':float(np.all(relative<=policy.relative_tolerance)),
        'pointwise_accuracy':float(np.mean(relative<=policy.relative_tolerance)),
        'maximum_relative_error':float(relative.max()),'zero_target_count':int(np.sum(y==0)),
        'nmse_status':'evaluated' if variance>0 else 'constant_target_unresolved',
        'policy_identity':policy.identity,'rows_dropped':0,'nmse_clipped':False,
        'symbolic_equivalence_proven':False}

def predict_component(component,inputs,*,policy=EvaluationPolicy()):
    x=np.asarray(inputs,dtype=float)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():raise ValueError('finite covariate matrix required')
    _,model,_,_=_component(component,x.shape[1],policy)
    return model.location_scale(design_matrix(x,component['support']))[0]
