"""Decompose saved conjugate noise scale without changing or refitting a model."""
import numpy as np


def decompose_noise_scale(design, targets, posterior_mean, *, coefficient_mean,
                         coefficient_precision, prior_noise_scale, posterior_noise_scale,
                         posterior_noise_shape):
    x=np.asarray(design,dtype=float);y=np.asarray(targets,dtype=float);m=np.asarray(posterior_mean,dtype=float)
    parameters=np.asarray([coefficient_mean,coefficient_precision,prior_noise_scale,
                           posterior_noise_scale,posterior_noise_shape],dtype=float)
    if (x.ndim!=2 or not len(x) or y.shape!=(len(x),) or m.shape!=(x.shape[1],)
            or not all(np.all(np.isfinite(a)) for a in (x,y,m,parameters))
            or np.any(parameters[1:]<=0)):
        raise ValueError('finite aligned design, observations, mean and positive prior/scales required')
    # Algebraic identity at likelihood power one:
    # b_n = b_0 + .5 ||y-Xm_n||^2 + .5 lambda ||m_n-m_0||^2.
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        residual=y-x@m
        residual_term=float(.5*np.dot(residual,residual))
        displacement=m-coefficient_mean
        prior_penalty=float(.5*coefficient_precision*np.dot(displacement,displacement))
        reconstructed=prior_noise_scale+residual_term+prior_penalty
    if not np.isfinite(reconstructed):raise FloatingPointError('nonfinite noise-scale decomposition')
    discrepancy=reconstructed-posterior_noise_scale
    return {'likelihood_power':1.,'prior_noise_scale':float(prior_noise_scale),
        'training_residual_term':residual_term,'coefficient_prior_penalty':prior_penalty,
        'posterior_noise_scale':float(posterior_noise_scale),'reconstructed_noise_scale':reconstructed,
        'relative_reconstruction_error':float(abs(discrepancy)/posterior_noise_scale),
        'prior_noise_fraction':float(prior_noise_scale/posterior_noise_scale),
        'prior_penalty_fraction':float(prior_penalty/posterior_noise_scale),
        'training_residual_fraction':float(residual_term/posterior_noise_scale),
        'posterior_noise_location_scale':float(np.sqrt(posterior_noise_scale/posterior_noise_shape)),
        'training_location_rmse':float(np.linalg.norm(residual)/np.sqrt(len(y))),
        'parameter_predictive_uncertainty_included':False,
        'claim_boundary':'Algebraic saved-model diagnosis only; fractions do not prove a prior change improves prediction.'}
