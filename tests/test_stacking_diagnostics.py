import numpy as np
import pytest

from scripts.stacking_diagnostics import (
    fit_stacking_weights,
    mixture_log_density,
)


def test_only_core_is_valid():
    lpd = np.column_stack([
        np.zeros(20),
        np.full(20, -100.0),
    ])
    weights, audit = fit_stacking_weights(lpd)
    assert weights[0] > .999
    assert audit["simplex_error"] < 1e-9


def test_only_candidate_is_valid():
    lpd = np.column_stack([
        np.full(20, -100.0),
        np.zeros(20),
    ])
    weights, _ = fit_stacking_weights(lpd)
    assert weights[1] > .999


def test_complementary_candidates_receive_weight():
    left = np.r_[np.zeros(10), np.full(10, -5.0)]
    right = np.r_[np.full(10, -5.0), np.zeros(10)]
    weights, _ = fit_stacking_weights(np.column_stack([left, right]))
    assert np.all(weights > .1)


def test_all_candidates_worse_keeps_core():
    core = np.zeros(20)
    lpd = np.column_stack([
        core, np.full(20, -1.0), np.full(20, -2.0)])
    weights, _ = fit_stacking_weights(lpd)
    assert weights[0] > .999


def test_duplicate_candidates_are_numerically_stable():
    candidate = np.linspace(-1, 1, 30)
    weights, audit = fit_stacking_weights(
        np.column_stack([candidate, candidate]))
    assert np.isclose(weights.sum(), 1.0)
    assert audit["objective_range"] < 1e-7


def test_extreme_log_density_is_stable():
    lpd = np.array([
        [-10000.0, -10001.0],
        [-20000.0, -19999.0],
    ])
    weights, _ = fit_stacking_weights(lpd)
    mixture = mixture_log_density(lpd, weights)
    assert np.all(np.isfinite(mixture))


def test_overflow_at_trial_vertex_uses_existing_em_fallback(monkeypatch):
    from scripts import stacking_diagnostics as module

    def trial_vertex(fun, start, *, jac, **kwargs):
        jac(np.array([1., 0.]))
        pytest.fail('trial at the wrong vertex should overflow before returning')

    monkeypatch.setattr(module, 'minimize', trial_vertex)
    density = np.array([[0., -1000.], [-1000., 0.]])
    weights, audit = fit_stacking_weights(density)
    np.testing.assert_allclose(weights, [0.5, 0.5])
    assert audit['selected_solver'] == 'EM'
    assert audit['stationarity_gap_mean_logscore'] <= audit['stationarity_tolerance']


def test_zero_weight_is_valid_simplex_member():
    lpd = np.column_stack([np.zeros(10), np.full(10, -1000.0)])
    values = mixture_log_density(lpd, np.array([1.0, 0.0]))
    assert np.allclose(values, 0.0)


def test_optimizer_can_select_exact_simplex_boundary():
    lpd = np.column_stack([
        np.zeros(50),
        np.full(50, -1000.0),
        np.full(50, -2000.0),
    ])
    weights, audit = fit_stacking_weights(lpd)
    assert weights[0] > 1 - 1e-8
    assert weights[1] < 1e-8
    assert weights[2] < 1e-8
    assert audit["objective_range"] < 1e-6


def test_large_offset_many_rows_cannot_select_worse_than_any_component():
    # Generic peaked component versus broad alternatives, not a saved task.
    values=np.tile([12.,5.,4.,3.,2.,1.,0.],(4000,1))
    weights,audit=fit_stacking_weights(values,seed=17)
    assert weights[0]>1-1e-8
    assert np.mean(mixture_log_density(values,weights))>=12-1e-8
    assert audit['stationarity_gap_mean_logscore']<=audit['stationarity_tolerance']


def test_row_offsets_and_row_repetition_do_not_change_optimal_predictions():
    values=np.array([[1.,0.],[0.,1.],[1.,0.]])
    first,_=fit_stacking_weights(values)
    shifted,_=fit_stacking_weights(values+np.array([1000.,-1000.,2000.])[:,None])
    repeated,_=fit_stacking_weights(np.tile(values,(100,1)))
    np.testing.assert_allclose(first,shifted,atol=1e-5)
    np.testing.assert_allclose(first,repeated,atol=1e-5)


def test_false_success_is_not_accepted(monkeypatch):
    from types import SimpleNamespace
    from scripts import stacking_diagnostics as module
    def fake(fun,start,**kwargs):
        weights=np.array([.99,.01])
        return SimpleNamespace(success=True,x=weights,fun=fun(weights),message='false success',nit=0)
    monkeypatch.setattr(module,'minimize',fake)
    weights, audit = fit_stacking_weights(np.array([[0.,-5.],[-5.,0.]]))
    np.testing.assert_allclose(weights, [0.5, 0.5], atol=1e-5)
    assert audit['selected_solver'] == 'pairwise'
    assert audit['stationarity_gap_mean_logscore'] <= audit['stationarity_tolerance']


def test_all_negative_infinity_row_fails_closed():
    with pytest.raises(ValueError,match='finite predictive mass'):
        fit_stacking_weights(np.array([[0.,-1.],[-np.inf,-np.inf]]))


def test_solver_can_differentiate_before_reaching_simplex(monkeypatch):
    from scripts import stacking_diagnostics as module

    original = module.minimize

    def check_trial(fun, start, *, jac, **kwargs):
        trial = np.array([.6, .6])
        step = np.array([1e-6, 0.])
        derivative = (fun(trial + step) - fun(trial - step)) / (2 * step[0])
        assert derivative == pytest.approx(jac(trial)[0], abs=1e-8)
        return original(fun, start, jac=jac, **kwargs)

    monkeypatch.setattr(module, 'minimize', check_trial)
    weights, audit = fit_stacking_weights(np.array([[0., -5.], [-5., 0.]]))
    np.testing.assert_allclose(weights, [.5, .5], atol=1e-5)
    assert audit['stationarity_gap_mean_logscore'] <= audit['stationarity_tolerance']
