"""Artificial high-dimensional fit/compiler contract; not efficacy evidence."""
import numpy as np
import pytest
import sympy as sp
from hypothesis_mvp.symbolic.pysr_wrapper import PolynomialLassoRegressor
from hypothesis_mvp.symbolic.scheduler import _normalize_expression
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import SUPPORT_TERM_BUDGET


def test_expanded_lasso_reserves_ast_budget_before_single_fit():
    x=np.random.default_rng(42).normal(size=(80,8))
    y=np.sin(x).sum(axis=1)+np.prod(x[:,:3],axis=1)
    model=PolynomialLassoRegressor(expression_contract='pcpi-expanded-fixed-inner-v1').fit(x,y)
    support=compile_fixed_formula_support(_normalize_expression(model.best_expression()),8)
    assert support and model.info()['selected_feature_count']<model._poly.n_output_features_
    assert model.info()['lasso_fit_count']==1


@pytest.mark.parametrize('dimensions,degree,scale',[(2,1,.001),(5,2,1),(8,4,100)])
def test_general_dimensions_degrees_and_scales_match_fitted_predictor(dimensions,degree,scale):
    rng=np.random.default_rng(731)
    x=rng.normal(size=(96,dimensions))*scale
    y=np.sin(x/scale).sum(axis=1)+.1*rng.normal(size=len(x))
    model=PolynomialLassoRegressor(degree=degree,expression_contract='pcpi-expanded-fixed-inner-v1').fit(x,y)
    expression=_normalize_expression(model.best_expression())
    support=compile_fixed_formula_support(expression,dimensions)
    assert len(support)<=SUPPORT_TERM_BUDGET
    fn=sp.lambdify(tuple(sp.Symbol(f'x{i}') for i in range(dimensions)),sp.sympify(expression),'numpy')
    np.testing.assert_allclose(np.broadcast_to(fn(*x.T),(len(x),)),model.predict(x).ravel(),rtol=1e-9,atol=1e-9)
    assert model.info()['lasso_fit_count']==1


def test_expanded_never_uses_closed_basis_validator(monkeypatch):
    from hypothesis_mvp.discovery import pcpi_adapter
    def forbid(*args):raise AssertionError('expanded reached closed validator')
    monkeypatch.setattr(pcpi_adapter,'structural_terms',forbid)
    x=np.random.default_rng(13).normal(size=(48,2));y=x[:,0]*x[:,1]+.01*np.cos(x[:,0])
    model=PolynomialLassoRegressor(degree=2,expression_contract='pcpi-expanded-fixed-inner-v1').fit(x,y)
    assert compile_fixed_formula_support(_normalize_expression(model.best_expression()),2)


def test_nonfinite_inputs_are_not_sanitized():
    x=np.ones((20,2));x[0,0]=np.inf
    with pytest.raises(ValueError):
        PolynomialLassoRegressor(expression_contract='pcpi-expanded-fixed-inner-v1').fit(x,np.arange(20))
