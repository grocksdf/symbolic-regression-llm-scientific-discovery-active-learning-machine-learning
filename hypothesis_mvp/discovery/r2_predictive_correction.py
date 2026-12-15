"""Frozen R2 prediction alternatives with independent calibration parameters."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t as student_t

from .r2_structural_analysis import calibrate_alpha, logpdf, mixture


SCALE_GRID = (.25, .5, .75, 1., 1.5, 2., 4.)
SHIFT_GRID = (0., .25, .5, .75, 1.)
ALPHA_CAP = .5
ARMS = ('bank', 'translated_scale', 'translated_residual', 'expanded_scale', 'expanded_residual')


def _vector(values, length):
    values = np.asarray(values, dtype=float)
    if values.shape != (length,) or not np.isfinite(values).all():
        raise ValueError('finite row-aligned vector required')
    return values


@dataclass(frozen=True)
class StudentBank:
    """Row-wise Student-t atoms, retaining component identities and weights."""

    locations: np.ndarray
    scales: np.ndarray
    degrees: np.ndarray
    log_masses: np.ndarray

    def __post_init__(self):
        mu, scales, degrees, masses = (
            np.array(getattr(self, name), dtype=float, copy=True)
            for name in ('locations', 'scales', 'degrees', 'log_masses')
        )
        if (mu.ndim != 2 or not mu.size or scales.shape != mu.shape
                or degrees.shape != (mu.shape[1],) or masses.shape != degrees.shape
                or any(not np.isfinite(x).all() for x in (mu, scales, degrees))
                or np.any(scales <= 0) or np.any(degrees <= 1)
                or np.any(np.isnan(masses)) or np.any(np.isposinf(masses))
                or not np.isfinite(masses).any() or abs(float(logsumexp(masses))) > 1e-10):
            raise ValueError('normalized finite-mean Student-t Bank required')
        for name, value in zip(('locations', 'scales', 'degrees', 'log_masses'), (mu, scales, degrees, masses)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @classmethod
    def from_atoms(cls, atoms):
        locations, scales, degrees, masses = zip(*atoms, strict=True)
        return cls(np.column_stack(locations), np.column_stack(scales), degrees, masses)

    def mean(self):
        return self.locations @ np.exp(self.log_masses)

    def density(self, targets, shift, *, scale_multiplier):
        if not math.isfinite(scale_multiplier) or scale_multiplier <= 0:
            raise ValueError('positive finite scale multiplier required')
        y = _vector(targets, len(self.locations))
        delta = _vector(shift, len(self.locations))
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            components = student_t.logpdf(
                y[:, None], df=self.degrees, loc=self.locations + delta[:, None],
                scale=self.scales * scale_multiplier,
            )
            density = logsumexp(components+self.log_masses, axis=1)
        return _vector(density, len(y))


def calibrate(bank, targets, correction, *, sigma_anchor, sigma_floor):
    """Calibrate all arms on the supplied development rows alone.

    Translated arms retain the Bank's mixture geometry. Expanded arms use a
    Gaussian new component and leave the native Bank density untouched.
    """
    n = len(bank.locations)
    y = _vector(targets, n)
    delta = None if correction is None else _vector(correction, n)
    if (not math.isfinite(sigma_anchor) or sigma_anchor < 0
            or not math.isfinite(sigma_floor) or sigma_floor <= 0):
        raise ValueError('nonnegative finite scale anchor and positive floor required')
    zeros = np.zeros(n)
    baseline = bank.density(y, zeros, scale_multiplier=1.)
    mean = bank.mean()
    # The no-op leads ties for each arm.
    scaled = {'beta':0., 'scale_multiplier':1., 'calibration_gain':0.}
    for scale in SCALE_GRID:
        gain = float(np.mean(bank.density(y, zeros, scale_multiplier=scale)-baseline))
        if gain > scaled['calibration_gain']:
            scaled = {'beta':0., 'scale_multiplier':scale, 'calibration_gain':gain}
    translated = dict(scaled)
    if delta is not None:
        for beta in SHIFT_GRID[1:]:
            for scale in SCALE_GRID:
                gain = float(np.mean(bank.density(y, beta*delta, scale_multiplier=scale)-baseline))
                if gain > translated['calibration_gain']:
                    translated = {'beta':beta, 'scale_multiplier':scale, 'calibration_gain':gain}
    arms = {'bank':{}, 'translated_scale':scaled, 'translated_residual':translated if delta is not None else None}
    for name, center in (('expanded_scale',mean), ('expanded_residual',None if delta is None else mean+delta)):
        if center is None:
            arms[name] = None
            continue
        selected = {'sigma':max(sigma_floor,sigma_anchor),'alpha':0.,'calibration_gain':0.}
        for multiplier in SCALE_GRID:
            sigma = max(sigma_floor, sigma_anchor*multiplier)
            density = logpdf(y, center, sigma)
            alpha = calibrate_alpha(baseline, density, ALPHA_CAP)
            gain = float(np.mean(mixture(baseline,density,alpha)-baseline))
            if gain > selected['calibration_gain']:
                selected = {'sigma':sigma,'alpha':alpha,'calibration_gain':gain}
        arms[name] = selected
    return arms


def predict(bank, targets, correction, arm, frozen):
    """Return predictive mean and log density using committed parameters."""
    n = len(bank.locations)
    y = _vector(targets, n)
    delta = _vector(correction, n)
    mean = bank.mean()
    zeros = np.zeros(n)
    if arm == 'bank':
        return mean, bank.density(y, zeros, scale_multiplier=1.)
    if arm in ('translated_scale','translated_residual'):
        beta = frozen['beta']
        if beta not in SHIFT_GRID or (arm == 'translated_scale' and beta != 0):
            raise ValueError('invalid frozen shift strength')
        shift = beta*delta
        return mean+shift, bank.density(y,shift,scale_multiplier=frozen['scale_multiplier'])
    if arm in ('expanded_scale','expanded_residual'):
        alpha = frozen['alpha']
        if not 0 <= alpha <= ALPHA_CAP or not math.isfinite(frozen['sigma']) or frozen['sigma'] <= 0:
            raise ValueError('invalid frozen expansion weight or scale')
        log_bank = bank.density(y, zeros, scale_multiplier=1.)
        if alpha == 0:
            return mean, log_bank
        shift = delta if arm=='expanded_residual' else zeros
        candidate = logpdf(y,mean+shift,frozen['sigma'])
        return mean+alpha*shift, _vector(mixture(log_bank,candidate,alpha),n)
    raise ValueError(f'unknown R2 predictive arm: {arm}')
