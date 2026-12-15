"""Synthetic probability and split correctness; no experiment responses."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm, t

from scripts.predictive_scale_calibration import (
    ScaleCalibrationSpec, fit_scale_multiplier, scaled_logpdf, split_calibration_ids,
)


@pytest.mark.parametrize("family,df", [("normal", None), ("student_t", 3.0)])
def test_scaled_densities_are_normalized(family, df):
    def density(y):
        return float(np.exp(scaled_logpdf(
            [y], [1.5], [2.0], family=family, df=df, log_multiplier=.7))[0])
    value, error = quad(density, -np.inf, np.inf, epsabs=1e-10)
    assert value == pytest.approx(1.0, abs=1e-9)
    assert error < 1e-8


def test_student_t_scale_is_not_standard_deviation():
    actual = scaled_logpdf([0., 1.], [0., 0.], [2., 2.], family="student_t", df=3.)
    assert np.allclose(actual, t.logpdf([0., 1.], 3., scale=2.), atol=1e-14)
    assert not np.allclose(actual, t.logpdf([0., 1.], 3., scale=2. / np.sqrt(3.)))


def test_identity_scale_matches_reference_density():
    assert np.allclose(scaled_logpdf([1., 2.], [0., 1.], [.5, 2.], family="normal"),
                       norm.logpdf([1., 2.], loc=[0., 1.], scale=[.5, 2.]))


def test_normal_calibration_recovers_closed_form_scale_mle():
    y = np.array([-3., -2., 1., 4.])
    scales = np.array([.5, 1., 2., 3.])
    log_s, audit = fit_scale_multiplier(y, np.zeros(4), scales, family="normal")
    expected = np.sqrt(np.mean((y / scales)**2))
    assert np.exp(log_s) == pytest.approx(expected, rel=2e-7)
    assert audit["objective_after"] <= audit["objective_before"]
    assert not audit["boundary_hit"]


def test_boundary_hit_is_recorded_without_expansion():
    spec = ScaleCalibrationSpec(-1., 1.)
    log_s, audit = fit_scale_multiplier([100., -100.], [0., 0.], [1., 1.],
                                       family="normal", spec=spec)
    assert log_s == 1.
    assert audit["boundary_hit"]
    assert audit["spec"]["maximum_log_multiplier"] == 1.


def test_split_is_row_id_only_order_invariant_and_disjoint():
    ids = np.arange(51, 60)
    scale, stack = split_calibration_ids(ids, namespace="synthetic/task/1")
    other_scale, other_stack = split_calibration_ids(ids[::-1], namespace="synthetic/task/1")
    assert np.array_equal(scale, other_scale)
    assert np.array_equal(stack, other_stack)
    assert not set(scale) & set(stack)
    assert set(scale) | set(stack) == set(ids)
    assert len(stack) - len(scale) == 1


@pytest.mark.parametrize("ids", [[1, 1, 2, 3], [1, 2, 3], [1., 2., 3., 4.]])
def test_invalid_row_ids_fail_closed(ids):
    with pytest.raises(ValueError):
        split_calibration_ids(ids, namespace="bad")


@pytest.mark.parametrize("scale", [[0.], [-1.], [np.nan], [np.inf]])
def test_invalid_scales_fail_closed(scale):
    with pytest.raises(ValueError):
        fit_scale_multiplier([1.], [0.], scale, family="normal")


def test_invalid_student_t_df_fails_closed():
    with pytest.raises(ValueError):
        scaled_logpdf([0.], [0.], [1.], family="student_t", df=0)
def test_pit_and_coverage_are_descriptive_and_cdf_matches_distribution():
    from scipy.stats import norm,t
    from scripts.predictive_scale_calibration import scaled_cdf,pit_summary
    y=np.array([-2.,0.,2.]);loc=np.zeros(3);scale=np.ones(3)
    np.testing.assert_allclose(scaled_cdf(y,loc,scale,family='normal',log_multiplier=np.log(2)),norm.cdf(y/2))
    np.testing.assert_allclose(scaled_cdf(y,loc,scale,family='student_t',df=4),t.cdf(y,4))
    summary=pit_summary([.01,.25,.5,.75,.99])
    assert summary['mean']==pytest.approx(.5)
    assert summary['central_interval_coverage']['0.9']==pytest.approx(.6)
    with pytest.raises(ValueError):pit_summary([np.nan])
