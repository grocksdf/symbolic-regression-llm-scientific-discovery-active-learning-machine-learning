"""Artificial export/design agreement; no benchmark recovery evaluation."""
import numpy as np
import pytest
import sympy as sp
from scripts.fitted_formula_export import export_component
from scripts.reference_regression_predictive import fit_reference_regression
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support

def fixture():
    x=np.linspace(.1,2,70)[:,None];y=4*x[:,0]**2-2*np.sin(x[:,0])+.03*np.cos(17*x[:,0])
    support=compile_fixed_formula_support('99*x0**2+82*sin(x0)',1)
    model=fit_reference_regression(design_matrix(x,support),y)
    return x,support,model

def test_export_is_fitted_component_mean_not_generation_amplitudes():
    x,support,model=fixture()
    result=export_component({'support':support,'predictor':model.snapshot()},n_features=1)
    fn=sp.lambdify(sp.Symbol('x0'),sp.sympify(result['expression']),'numpy')
    expected=model.location_scale(design_matrix(x,support))[0]
    np.testing.assert_allclose(fn(x[:,0]),expected,rtol=1e-13,atol=1e-13)
    assert not result['raw_generation_coefficients_used'] and not result['recovery_claimed']

def test_snapshot_tamper_and_mixture_rejected():
    _,support,model=fixture();state=model.snapshot();state['contract']='different'
    with pytest.raises(ValueError):export_component({'support':support,'predictor':state},n_features=1)
    with pytest.raises(ValueError):export_component({'children':[],'weights':[]},n_features=1)
