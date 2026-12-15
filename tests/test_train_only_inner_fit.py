import numpy as np
import pytest
from scripts.train_only_inner_fit import InnerFitPolicy, fit_inner_parameters
from scripts.fitted_formula_export import export_component


def test_train_only_frequency_fit_is_deterministic_and_exportable():
    x = np.linspace(-2, 2, 121)[:, None]
    y = 2.3*np.sin(1.7*x[:, 0]) + .001*np.sin(13*x[:, 0])
    policy = InnerFitPolicy((0,), (.2,), (3.,), 100)
    a = fit_inner_parameters('sin(1.0*x0)', x, y, policy=policy)
    b = fit_inner_parameters('sin(1.0*x0)', x, y, policy=policy)
    assert a == b and a['status'] == 'success'
    assert abs(a['parameters'][0]-1.7) < .001
    assert a['train_sse_after'] < a['train_sse_before']
    assert a['design_evaluations'] <= 100
    assert export_component(a['component'], n_features=1)['fitting_identity']


def test_hard_budget_fails_without_component():
    x = np.linspace(-2, 2, 60)[:, None]
    result = fit_inner_parameters('sin(1.0*x0)', x, np.sin(1.7*x[:, 0]),
                                 policy=InnerFitPolicy((0,), (.2,), (3.,), 2))
    assert result['status'] == 'failed' and result['component'] is None
    assert result['design_evaluations'] == 2


def test_exponents_and_unsafe_syntax_rejected():
    x = np.linspace(.1, 2, 30)[:, None]
    with pytest.raises(ValueError):
        fit_inner_parameters('x0**2', x, x[:, 0], policy=InnerFitPolicy((0,), (1.,), (3.,)))
    with pytest.raises(ValueError):
        fit_inner_parameters('__import__("os")', x, x[:, 0], policy=InnerFitPolicy((0,), (1.,), (3.,)))


def test_domain_error_is_failure_not_clipped():
    x = np.linspace(-2, 2, 30)[:, None]
    result = fit_inner_parameters('log(1.0*x0)', x, x[:, 0],
                                 policy=InnerFitPolicy((0,), (.2,), (3.,)))
    assert result['status'] == 'failed' and result['component'] is None


@pytest.mark.parametrize('expression,function', [
    ('exp(-1.0*x0)', lambda x: np.exp(-1.7*x)),
    ('1/(1+1.0*x0**2)', lambda x: 1/(1+1.7*x*x)),
])
def test_other_internal_parameters(expression, function):
    import ast
    literals = [n for n in ast.walk(ast.parse(expression, mode='eval'))
                if isinstance(n, ast.Constant) and type(n.value) in (int, float)]
    index = next(i for i, n in enumerate(literals) if type(n.value) is float)
    x = np.linspace(-2, 2, 121)[:, None]
    y = 2.3*function(x[:, 0]) + .001*np.sin(13*x[:, 0])
    result = fit_inner_parameters(expression, x, y,
        policy=InnerFitPolicy((index,), (.2,), (3.,), 100))
    assert result['status'] == 'success'
    assert abs(result['parameters'][0]-1.7) < .001
