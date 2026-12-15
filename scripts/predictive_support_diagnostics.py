"""Numerical diagnostics, never an admission or mathematical equivalence rule.

Inputs must already be restricted to fitting/search or calibration roles by the
caller. No reporting reader, optimizer, provider, or candidate rewriting lives
here. Predictive similarity on a finite sample is not symbolic equivalence.
"""
import numpy as np


def _matrix(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.all(np.isfinite(x)):
        raise ValueError('nonempty finite matrix required')
    return x


def design_geometry(values):
    x = _matrix(values)
    # Two-stage scaling avoids overflow in norm(x) for legal large columns.
    maxima = np.max(np.abs(x), axis=0)
    scaled = x / np.where(maxima > 0, maxima, 1.)
    norms = np.linalg.norm(scaled, axis=0)
    normalized = scaled / np.where(norms > 0, norms, 1.)
    singular = np.linalg.svd(normalized, compute_uv=False)
    tolerance = float(max(x.shape) * np.finfo(float).eps * singular[0])
    rank = int(np.sum(singular > tolerance))
    return {'rows':x.shape[0], 'columns':x.shape[1],
        'zero_columns':int(np.sum(maxima == 0)), 'normalized_singular_values':singular.tolist(),
        'rank_tolerance':tolerance, 'numerical_rank':rank,
        'column_rank_deficient':rank < x.shape[1],
        'condition_number':float(singular[0]/singular[-1]) if rank == x.shape[1] else None,
        'condition_number_unavailable_reason':None if rank == x.shape[1] else 'column_rank_deficient',
        'mathematical_equivalence_established':False}


def prediction_similarity(bank_locations, candidate_location):
    bank = _matrix(bank_locations)
    candidate = np.asarray(candidate_location, dtype=float)
    if candidate.shape != (len(bank),) or not np.all(np.isfinite(candidate)):
        raise ValueError('finite aligned candidate location required')
    values = np.column_stack((bank,candidate))
    maxima = np.max(np.abs(values),axis=0)
    unit = values / np.where(maxima > 0,maxima,1.)
    unit -= unit.mean(axis=0)
    norms = np.linalg.norm(unit,axis=0)
    available = (norms[:-1] > 0) & (norms[-1] > 0)
    correlations = [float(np.clip(unit[:,i] @ unit[:,-1] / (norms[i]*norms[-1]),-1,1))
                    if available[i] else None for i in range(bank.shape[1])]
    defined = [abs(v) for v in correlations if v is not None]
    return {'centered_correlations':correlations,
        'max_absolute_correlation':max(defined) if defined else None,
        'constant_candidate':bool(norms[-1] == 0),
        'mathematical_equivalence_established':False,
        'automatic_rejection_authorized':False}


def calibration_diagnostics(base_logpdf, candidate_logpdf, candidate_weight):
    base,candidate = (np.asarray(v,dtype=float) for v in (base_logpdf,candidate_logpdf))
    if (base.ndim != 1 or not len(base) or base.shape != candidate.shape
            or not np.all(np.isfinite(base)) or not np.all(np.isfinite(candidate))
            or isinstance(candidate_weight,(bool,np.bool_)) or not np.isfinite(candidate_weight)
            or not 0 <= candidate_weight <= 1):
        raise ValueError('finite aligned densities and simplex weight required')
    with np.errstate(over='raise',invalid='raise'):
        delta = candidate-base
    # Avoid overflowing delta-peak for finite extreme doubles. Contributions
    # below the smallest representable subnormal exponential are already zero
    # in float64; do not form their potentially overflowing differences.
    peak = float(np.max(delta))
    representable = delta >= peak + np.log(np.nextafter(0.,1.))
    shifted_exp = np.zeros_like(delta)
    with np.errstate(under='ignore'):
        shifted_exp[representable] = np.exp(delta[representable]-peak)
    log_ratio = float(peak + np.log(np.mean(shifted_exp)))
    # Diagnostic roundoff screen, not a rigorous numerical certification.
    envelope = float(64*np.finfo(float).eps*(1+np.max(np.abs(delta))+np.log(len(delta))))
    direction = 'unresolved' if abs(log_ratio) <= envelope else ('positive' if log_ratio > 0 else 'negative')
    if candidate_weight == 0: gain = np.zeros_like(delta)
    elif candidate_weight == 1: gain = delta
    else: gain = np.logaddexp(np.log1p(-candidate_weight),np.log(candidate_weight)+delta)
    magnitude = float(np.max(np.abs(delta)))
    delta_std = float(np.std(delta / magnitude)*magnitude) if magnitude else 0.
    return {'candidate_minus_bank_mean_logpdf':float(np.sum(delta/len(delta))),
        'delta_std':delta_std, 'log_mean_density_ratio':log_ratio,
        'weight_zero_derivative_direction':direction, 'roundoff_screen':envelope,
        'numerical_certificate':False, 'stored_mixture_mean_gain':float(np.sum(gain/len(gain))),
        'candidate_better_row_fraction':float(np.mean(delta > 0))}
