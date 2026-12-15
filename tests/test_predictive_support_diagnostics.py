import numpy as np
import pytest
from scripts.predictive_support_diagnostics import design_geometry, prediction_similarity, calibration_diagnostics


def test_large_scaled_columns_and_rank_are_not_equivalence():
    x=np.array([[1.,2.],[2.,4.],[3.,6.]])*1e200
    d=design_geometry(x)
    assert d['numerical_rank']==1 and d['condition_number'] is None
    assert not d['mathematical_equivalence_established']


def test_wide_and_zero_design_are_explicit():
    assert design_geometry(np.eye(2,3))['column_rank_deficient']
    assert design_geometry(np.zeros((5,2)))['zero_columns']==2
    assert design_geometry(np.eye(3))['condition_number']==1


def test_similarity_does_not_prune_and_handles_constant_predictions():
    x=np.arange(8,dtype=float)
    d=prediction_similarity(np.column_stack((x,np.ones(8))),2*x+3)
    assert d['max_absolute_correlation']==pytest.approx(1)
    assert d['centered_correlations'][1] is None
    assert not d['automatic_rejection_authorized']
    assert prediction_similarity(x[:,None],np.ones(8))['max_absolute_correlation'] is None


def test_density_equal_is_unresolved_not_a_winner():
    d=calibration_diagnostics([0.,0.],[0.,0.],.5)
    assert d['weight_zero_derivative_direction']=='unresolved'
    assert d['stored_mixture_mean_gain']==0
    assert not d['numerical_certificate']


def test_mixture_complementarity_not_standalone_mean():
    d=calibration_diagnostics([0.,0.],[-10.,2.],.01)
    assert d['candidate_minus_bank_mean_logpdf'] < 0
    assert d['weight_zero_derivative_direction']=='positive'
    assert d['stored_mixture_mean_gain'] > 0


@pytest.mark.parametrize('w',[0.,.3,1.])
def test_constant_density_difference_matches_analytic_mixture(w):
    d=calibration_diagnostics([-3.,4.],[-5.,2.],w)
    assert d['weight_zero_derivative_direction']=='negative'
    assert d['stored_mixture_mean_gain']==pytest.approx(np.log(1-w+w*np.exp(-2)))


@pytest.mark.parametrize('bad',[np.nan,np.inf])
def test_nonfinite_does_not_become_zero(bad):
    with pytest.raises(ValueError):calibration_diagnostics([0],[bad],0)
    with pytest.raises(ValueError):design_geometry([[bad]])


def test_alignment_is_required():
    with pytest.raises(ValueError):calibration_diagnostics([0,1],[0],.5)
    with pytest.raises(ValueError):prediction_similarity([[1],[2]],[0])


def test_large_finite_log_densities_remain_finite_diagnostics():
    d=calibration_diagnostics([0.,0.],[1e308,-1e308],.5)
    assert d['candidate_minus_bank_mean_logpdf']==0
    assert d['delta_std']==pytest.approx(1e308)
    assert np.isfinite(d['stored_mixture_mean_gain'])
