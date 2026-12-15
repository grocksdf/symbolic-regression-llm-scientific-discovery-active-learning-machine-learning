"""Split-calibration primitives for a diagnostic; no posterior target changes.

The scale is the distribution's location-scale parameter, NOT its standard
deviation (in particular for Student-t). Calibration fits one positive
multiplier per component by normalized predictive log likelihood.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, t


@dataclass(frozen=True)
class ScaleCalibrationSpec:
    # A broad, shared, pre-specified numerical domain. Hits are reported, never
    # used to expand the bounds on a particular task.
    minimum_log_multiplier: float = -8.0
    maximum_log_multiplier: float = 8.0
    xatol: float = 1e-8
    maxiter: int = 500

    def __post_init__(self):
        if (not np.all(np.isfinite([self.minimum_log_multiplier,
                                    self.maximum_log_multiplier, self.xatol]))
                or self.minimum_log_multiplier >= self.maximum_log_multiplier
                or not self.minimum_log_multiplier <= 0 <= self.maximum_log_multiplier
                or self.xatol <= 0 or self.maxiter < 1):
            raise ValueError("invalid frozen scale-calibration bounds")


def split_calibration_ids(row_ids, *, namespace: str):
    """Disjoint equal-sized (up to one) split; hashes use row IDs, never values."""
    ids = np.asarray(row_ids)
    if (ids.ndim != 1 or len(ids) < 4 or ids.dtype.kind not in "iu"
            or len(set(map(int, ids))) != len(ids)):
        raise ValueError("calibration requires >=4 unique integer row IDs")
    order = sorted(map(int, ids), key=lambda i: (
        sha256(f"split-scale-stack-v1|{namespace}|{i}".encode()).hexdigest(), i))
    middle = len(order) // 2
    return np.asarray(order[:middle], dtype=int), np.asarray(order[middle:], dtype=int)


def _parameters(targets, locations, scales, family, df):
    y, loc, scale = (np.asarray(v, dtype=float) for v in (targets, locations, scales))
    if (y.ndim != 1 or not len(y) or loc.shape != y.shape or scale.shape != y.shape
            or not all(np.all(np.isfinite(v)) for v in (y, loc, scale))
            or np.any(scale <= 0)):
        raise ValueError("predictive arrays must be aligned, finite, positive-scale vectors")
    if family not in ("normal", "student_t"):
        raise ValueError("unsupported predictive family")
    if family == "student_t" and (df is None or not np.isfinite(df) or df <= 0):
        raise ValueError("Student-t degrees of freedom must be finite and positive")
    return y, loc, scale


def scaled_logpdf(targets, locations, scales, *, family, df=None, log_multiplier=0.0):
    y, loc, scale = _parameters(targets, locations, scales, family, df)
    if not np.isfinite(log_multiplier):
        raise ValueError("nonfinite log scale multiplier")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        adjusted = scale * np.exp(log_multiplier)
        if not np.all(np.isfinite(adjusted)) or np.any(adjusted <= 0):
            raise FloatingPointError("scaled predictive scale outside finite domain")
        result = (norm.logpdf(y, loc=loc, scale=adjusted) if family == "normal"
                  else t.logpdf(y, df=df, loc=loc, scale=adjusted))
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("nonfinite calibrated predictive density")
    return result


def fit_scale_multiplier(targets, locations, scales, *, family, df=None,
                         spec=ScaleCalibrationSpec()):
    y, loc, scale = _parameters(targets, locations, scales, family, df)

    def objective(log_s):
        return -float(np.mean(scaled_logpdf(
            y, loc, scale, family=family, df=df, log_multiplier=log_s)))

    fit = minimize_scalar(objective, method="bounded",
                          bounds=(spec.minimum_log_multiplier, spec.maximum_log_multiplier),
                          options={"xatol": spec.xatol, "maxiter": spec.maxiter})
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError("frozen scale optimizer failed")
    # Including identity and endpoints prevents a bounded solver from silently
    # missing a boundary optimum; it is the same declared rule in every arm.
    candidates = [float(fit.x), 0.0, spec.minimum_log_multiplier, spec.maximum_log_multiplier]
    selected = min(candidates, key=lambda v: (objective(v), abs(v), v))
    hit = min(abs(selected - spec.minimum_log_multiplier),
              abs(selected - spec.maximum_log_multiplier)) <= 10 * spec.xatol
    return selected, {
        "schema": "split-predictive-scale-calibration-v1", "family": family,
        "degrees_of_freedom": df, "scale_parameter_is_not_standard_deviation": True,
        "log_multiplier": selected, "multiplier": float(np.exp(selected)),
        "boundary_hit": bool(hit), "objective_before": objective(0.0),
        "objective_after": objective(selected), "solver": "bounded-minimize-scalar",
        "solver_success": True, "solver_evaluations": int(fit.nfev),
        "spec": asdict(spec), "row_count": len(y),
    }


def scaled_cdf(targets, locations, scales, *, family, df=None, log_multiplier=0.0):
    """Normalized CDF of the same location/scale law used by scaled_logpdf."""
    y,loc,scale=_parameters(targets,locations,scales,family,df)
    if not np.isfinite(log_multiplier):raise ValueError('nonfinite log scale multiplier')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        adjusted=scale*np.exp(log_multiplier)
        if not np.all(np.isfinite(adjusted)) or np.any(adjusted<=0):
            raise FloatingPointError('scaled predictive scale outside finite domain')
        values=norm.cdf(y,loc=loc,scale=adjusted) if family=='normal' else t.cdf(y,df=df,loc=loc,scale=adjusted)
    if not np.all(np.isfinite(values)) or np.any(values<0) or np.any(values>1):
        raise FloatingPointError('invalid calibrated predictive CDF')
    return values


def pit_summary(values):
    """Descriptive PIT and central-interval coverage; no pass threshold/tuning."""
    pit=np.asarray(values,dtype=float)
    if pit.ndim!=1 or not len(pit) or not np.all(np.isfinite(pit)) or np.any(pit<0) or np.any(pit>1):
        raise ValueError('finite PIT vector in [0,1] required')
    ordered=np.sort(pit);n=len(pit)
    return {'count':n,'mean':float(np.mean(pit)),'variance':float(np.var(pit)),
        'ks_distance_from_uniform':float(max(np.max(np.arange(1,n+1)/n-ordered),np.max(ordered-np.arange(n)/n))),
        'central_interval_coverage':{str(level):float(np.mean((pit>=(1-level)/2)&(pit<=1-(1-level)/2))) for level in (.5,.8,.9,.95)},
        'claim_boundary':'Descriptive reporting diagnostics; no calibration guarantee or additional gate.'}


def array_identity(value):
    array = np.asarray(value)
    # Includes dtype/shape so row IDs and observations cannot alias.
    payload = json.dumps({"shape": array.shape, "dtype": str(array.dtype)}, sort_keys=True).encode()
    return sha256(payload + np.ascontiguousarray(array).tobytes()).hexdigest()
