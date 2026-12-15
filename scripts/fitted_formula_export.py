"""Export reference-fitted means for discovery evaluation, without refitting.

This exports a SINGLE component, never a density mixture masquerading as one
physical law. No coefficients are thresholded or inferred from ground truth.
The full exported expression still needs a separately frozen evaluator budget.
"""
import ast
from dataclasses import fields
import numpy as np
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import decode_fixed_formula_term
from scripts.reference_regression_predictive import ReferenceRegression

def export_component(component,*,n_features):
    if (not isinstance(component,dict) or set(component)!={'support','predictor'}
            or type(n_features) is not int or n_features<1):
        raise ValueError('one identified reference component and feature dimension required')
    support=tuple(component['support']);state=component['predictor']
    if not support or len(set(support))!=len(support):raise ValueError('unique nonempty support required')
    model=ReferenceRegression(**{f.name:state[f.name] for f in fields(ReferenceRegression)})
    if digest(model.snapshot())!=digest(state):raise ValueError('reference predictor snapshot mismatch')
    beta=np.asarray(model.coefficients,dtype=float);scales=np.asarray(model.column_scales,dtype=float)
    if beta.shape!=(len(support),) or scales.shape!=beta.shape or not np.isfinite(beta).all() or not np.isfinite(scales).all() or np.any(scales<=0):
        raise ValueError('finite aligned fitted coefficients/scales required')
    with np.errstate(over='raise',invalid='raise',divide='raise'):amplitudes=beta/scales
    parts=[]
    for term,coefficient in zip(support,amplitudes):
        basis='1' if term=='intercept' else decode_fixed_formula_term(term,n_features)
        parts.append(f'({repr(float(coefficient))})*({basis})')
    expression='+'.join(parts)
    return {'schema':'reference-fitted-component-formula-v1','expression':expression,
        'source_component_identity':model.identity,'support_identity':digest(support),
        'fitting_identity':model.fitting_identity,'coefficient_policy':'all_fitted_amplitudes_no_thresholding',
        'ast_nodes':len(list(ast.walk(ast.parse(expression,mode='eval')))),
        'raw_generation_coefficients_used':False,'mixture_exported_as_formula':False,
        'numerical_roundoff_equivalence_only':True,'recovery_claimed':False}
