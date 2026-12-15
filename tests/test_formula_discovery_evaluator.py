"""Artificial, truth-known correctness only; no real recovery scoring."""
import ast,json
import numpy as np
import pytest
from scripts.formula_discovery_evaluator import assess_symbolic,numeric_fidelity,predict_component,EvaluationPolicy
from scripts.reference_regression_predictive import fit_reference_regression
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts.formula_recovery_contract import assess_formula_recovery

def test_extended_budget_is_explicit_and_legacy_contract_unchanged():
    expression='+'.join(f'sin(x0+{i})' for i in range(1,31));names=('t',)
    assert 256<len(list(ast.walk(ast.parse(expression,mode='eval'))))<512
    assert assess_formula_recovery(expression,expression,names)['applicability']=='not-evaluable'
    r=assess_symbolic(expression,expression,names)
    assert r['canonical_exact'] is True and r['returned_expression_ast_nodes']>256
    too_large='+'.join(f'x{i}' for i in range(150))
    assert assess_symbolic(too_large,too_large,tuple(f'z{i}' for i in range(150)))['applicability']=='not_evaluable'

def test_unbound_parameters_and_no_posthoc_coefficient_rounding():
    assert assess_symbolic('2*x0','a*t',('t',))['canonical_exact'] is None
    assert assess_symbolic('2*x0','a*t',('t',),parameter_bindings={'a':2})['canonical_exact'] is True
    assert assess_symbolic('1.999999*x0','2*t',('t',))['canonical_exact'] is None
    assert assess_symbolic('2*x0','a*t',('t',),parameter_bindings={'a':float('nan')})['applicability']=='not_evaluable'

def test_topology_match_does_not_prove_parameter_accuracy():
    r=assess_symbolic('sin(1.7*x0)','sin(1.8*t)',('t',))
    assert r['topology_match'] and r['canonical_exact'] is None and not r['recovery_success_claimed']

@pytest.mark.parametrize('candidate',["__import__('os').system('x')",'x0.real','unknown*x0','x0**9'])
def test_unsafe_or_unregistered_candidate_rejected(candidate):
    assert assess_symbolic(candidate,'t',('t',))['applicability']=='not_evaluable'

def test_frozen_component_matches_mean_and_has_distinct_symbolic_endpoint():
    x=np.linspace(.1,2,70)[:,None];y=3*x[:,0]**2+.05*np.sin(13*x[:,0])
    support=compile_fixed_formula_support('99*x0**2',1)
    model=fit_reference_regression(design_matrix(x,support),y)
    c={'support':support,'predictor':model.snapshot()}
    np.testing.assert_allclose(predict_component(c,x),model.location_scale(design_matrix(x,support))[0])
    r=assess_symbolic(c,'3*t**2',('t',))
    assert r['topology_match'] and r['candidate_origin']=='reference_fitted_component'
    assert not r['recovery_success_claimed']

def test_numeric_nmse_and_allpoint_are_not_pointwise_or_trimmed():
    y=np.arange(1.,101.);pred=y.copy();pred[-1]=200
    r=numeric_fidelity(pred,y)
    assert r['all_point_accuracy']==0 and r['pointwise_accuracy']==.99
    assert r['nmse']==pytest.approx(np.mean((pred-y)**2)/np.var(y))
    assert r['rows_dropped']==0 and not r['nmse_clipped']
    json.dumps(r,allow_nan=False)

def test_invalid_prediction_and_constant_target_are_explicit():
    assert numeric_fidelity([1,np.nan],[1,2])['status']=='prediction_failure'
    r=numeric_fidelity([1,1],[1,1]);assert r['nmse'] is None and r['all_point_accuracy']==1
    assert numeric_fidelity([1e308,1e308],[1,2])['status']=='numerical_failure'
    r=numeric_fidelity([0,1],[0,1]);assert r['all_point_accuracy']==1 and r['zero_target_count']==1

def test_numerical_pass_does_not_assert_symbolic_recovery():
    r=numeric_fidelity([1,2,3],[1,2,3])
    assert r['nmse']==0 and not r['symbolic_equivalence_proven']
    assert EvaluationPolicy().identity!=EvaluationPolicy(relative_tolerance=.01).identity
