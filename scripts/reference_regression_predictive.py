"""Opt-in reference regression predictive; not structure model evidence.

Gaussian regression with pi(beta,sigma^2) proportional to 1/sigma^2.
The prior is improper. Conditional posterior/predictive are proper only for
full column rank, n>p and resolved positive SSE. We require n-p>2 as well so
the predictive variance exists. Never use this prior to compute Bayes factors
between symbolic structures; external stacking remains a separate operation.
"""
from dataclasses import asdict,dataclass
import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import t
from scripts.predictive_scale_calibration import array_identity
from hypothesis_mvp.discovery.region_site_attribution import digest

CONTRACT='reference-flat-coefficients-scale-invariant-noise-v1'


class UnsupportedReferenceRegression(ValueError):
    """Declared posterior-propriety/resolution failure; not infrastructure."""
    def __init__(self,reason,message):
        super().__init__(message);self.reason=reason


def _matrix(values):
    x=np.asarray(values,dtype=float)
    if x.ndim!=2 or not len(x) or not x.shape[1] or not np.all(np.isfinite(x)):
        raise ValueError('nonempty finite design matrix required')
    return x


@dataclass(frozen=True)
class ReferenceRegression:
    column_scales:tuple
    coefficients:tuple
    qr_upper:tuple
    residual_sigma:float
    degrees_of_freedom:int
    observation_count:int
    singular_values:tuple
    rank_tolerance:float
    residual_resolution_bound:float
    fitting_identity:str

    def snapshot(self):
        return {'contract':CONTRACT,'prior':'improper pi(beta,sigma_squared) proportional to 1/sigma_squared',
            'posterior_proper':True,'structure_evidence_authorized':False,**asdict(self)}

    @property
    def identity(self):return digest(self.snapshot())

    def location_scale(self,design):
        x=_matrix(design)
        if x.shape[1]!=len(self.coefficients):raise ValueError('predictive design dimension mismatch')
        with np.errstate(over='raise',invalid='raise',divide='raise'):
            z=x/np.asarray(self.column_scales)
            location=z@np.asarray(self.coefficients)
            projected=solve_triangular(np.asarray(self.qr_upper).T,z.T,lower=True).T
            leverage=np.sum(projected*projected,axis=1)
            scale=self.residual_sigma*np.sqrt(1+leverage)
        if not np.all(np.isfinite(location)) or not np.all(np.isfinite(scale)) or np.any(scale<=0):
            raise FloatingPointError('nonfinite reference predictive parameters')
        return location,scale,self.degrees_of_freedom

    def logpdf(self,design,targets):
        location,scale,df=self.location_scale(design);y=np.asarray(targets,dtype=float)
        if y.shape!=location.shape or not np.all(np.isfinite(y)):raise ValueError('finite aligned targets required')
        values=t.logpdf(y,df=df,loc=location,scale=scale)
        if not np.all(np.isfinite(values)):raise FloatingPointError('nonfinite reference predictive density')
        return values


def fit_reference_regression(design,targets):
    x=_matrix(design);y=np.asarray(targets,dtype=float);n,p=x.shape
    if y.shape!=(n,) or not np.all(np.isfinite(y)):raise ValueError('finite aligned targets required')
    if n-p<=2:raise UnsupportedReferenceRegression('reference_degrees_of_freedom','reference predictive requires n-p>2 for finite variance')
    scales=np.max(np.abs(x),axis=0)
    if np.any(scales==0):raise UnsupportedReferenceRegression('reference_rank_deficient','reference prior unsupported: zero/rank-deficient design column')
    z=x/scales
    singular=np.linalg.svd(z,compute_uv=False)
    tolerance=float(max(n,p)*np.finfo(float).eps*singular[0])
    if singular[-1]<=tolerance:raise UnsupportedReferenceRegression('reference_rank_deficient','reference prior unsupported: numerical rank deficiency')
    q,r=np.linalg.qr(z,mode='reduced')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        coefficients=solve_triangular(r,q.T@y)
        prediction=z@coefficients;residual=y-prediction
        residual_norm=float(np.linalg.norm(residual))
        resolution=float(np.finfo(float).eps*max(n,p)*(np.linalg.norm(y)+singular[0]*np.linalg.norm(coefficients)))
        sigma=residual_norm/np.sqrt(n-p)
    if not np.isfinite(sigma) or not np.isfinite(resolution):
        raise FloatingPointError('nonfinite reference residual or resolution bound')
    if residual_norm<=resolution:
        raise UnsupportedReferenceRegression('reference_residual_unresolved','reference prior unsupported: zero or numerically unresolved residual SSE')
    return ReferenceRegression(tuple(map(float,scales)),tuple(map(float,coefficients)),
        tuple(tuple(map(float,row)) for row in r),float(sigma),n-p,n,tuple(map(float,singular)),
        tolerance,resolution,digest({'design':array_identity(x),'targets':array_identity(y)}))


RANK_REDUCED_CONTRACT = 'reference-identifiable-subspace-scale-invariant-noise-v1'


@dataclass(frozen=True)
class RankReducedReferenceRegression:
    """Reference predictive on the fit-identified coefficient subspace."""
    column_scales: tuple
    basis: tuple
    regression: ReferenceRegression
    fitting_identity: str

    def __post_init__(self):
        scales = np.asarray(self.column_scales, dtype=float)
        basis = np.asarray(self.basis, dtype=float)
        if (scales.ndim != 1 or basis.shape != (len(scales), len(self.regression.coefficients))
                or not 0 < basis.shape[1] < len(scales)
                or not np.all(np.isfinite(scales)) or np.any(scales <= 0)
                or not np.all(np.isfinite(basis))
                or not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-12, rtol=0)):
            raise ValueError('invalid identifiable subspace')

    def snapshot(self):
        return {'contract': RANK_REDUCED_CONTRACT, 'column_scales': self.column_scales,
                'basis': self.basis, 'regression': self.regression.snapshot(),
                'fitting_identity': self.fitting_identity, 'structure_evidence_authorized': False}

    @property
    def identity(self):
        return digest(self.snapshot())

    def _project(self, design):
        x = _matrix(design)
        if x.shape[1] != len(self.column_scales):
            raise ValueError('predictive design dimension mismatch')
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            return (x / self.column_scales) @ self.basis

    def location_scale(self, design):
        return self.regression.location_scale(self._project(design))

    def logpdf(self, design, targets):
        return self.regression.logpdf(self._project(design), targets)


def fit_rank_reduced_reference_regression(design, targets):
    """Preserve the strict model on full-rank designs, otherwise project on fit only."""
    try:
        return fit_reference_regression(design, targets)
    except UnsupportedReferenceRegression as error:
        if error.reason != 'reference_rank_deficient':
            raise
    x = _matrix(design)
    y = np.asarray(targets, dtype=float)
    scales = np.max(np.abs(x), axis=0)
    scales[scales == 0] = 1.
    z = x / scales
    _, singular, right = np.linalg.svd(z, full_matrices=False)
    tolerance = max(x.shape) * np.finfo(float).eps * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    if rank == 0 or rank == x.shape[1]:
        raise UnsupportedReferenceRegression('reference_rank_deficient',
                                             'unable to isolate a nonempty reduced subspace')
    basis = right[:rank].T
    regression = fit_reference_regression(z @ basis, y)
    return RankReducedReferenceRegression(tuple(scales), tuple(map(tuple, basis)), regression,
                                          digest({'design': array_identity(x), 'targets': array_identity(y)}))
