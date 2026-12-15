import numpy as np
import pytest
from scripts.conjugate_scale_diagnostics import decompose_noise_scale


def test_exact_conjugate_identity_separates_residual_and_prior():
    x=np.array([[1.,0.],[1.,1.],[1.,2.],[1.,3.]])
    y=np.array([1.,3.,5.,7.]);precision=1.;mean0=.2;b0=.3;a0=2.5
    m=np.linalg.solve(x.T@x+precision*np.eye(2),x.T@y+precision*mean0*np.ones(2))
    beta=b0+.5*(y@y+precision*2*mean0**2-m@(x.T@x+precision*np.eye(2))@m)
    d=decompose_noise_scale(x,y,m,coefficient_mean=mean0,coefficient_precision=precision,
        prior_noise_scale=b0,posterior_noise_scale=beta,posterior_noise_shape=a0+len(y)/2)
    assert d['relative_reconstruction_error']<1e-13
    assert sum(d[k] for k in ('prior_noise_fraction','prior_penalty_fraction','training_residual_fraction'))==pytest.approx(1)


def test_accurate_location_can_still_have_nonzero_noise_scale():
    x=np.ones((100,1));y=np.ones(100);m=np.ones(1)
    d=decompose_noise_scale(x,y,m,coefficient_mean=0,coefficient_precision=1,
        prior_noise_scale=.2,posterior_noise_scale=.7,posterior_noise_shape=52.5)
    assert d['training_location_rmse']==0
    assert d['posterior_noise_location_scale']>0
    assert d['prior_penalty_fraction']==pytest.approx(5/7)


def test_mismatch_is_reported_instead_of_silently_renormalized():
    d=decompose_noise_scale([[1]],[1],[1],coefficient_mean=0,coefficient_precision=1,
        prior_noise_scale=.2,posterior_noise_scale=2,posterior_noise_shape=3)
    assert d['relative_reconstruction_error']>.5


def test_nonfinite_or_misaligned_fails_closed():
    with pytest.raises(ValueError):
        decompose_noise_scale([[1]],[np.nan],[1],coefficient_mean=0,coefficient_precision=1,
            prior_noise_scale=.2,posterior_noise_scale=.7,posterior_noise_shape=3)
