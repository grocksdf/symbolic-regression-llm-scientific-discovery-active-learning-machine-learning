import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import t
from scripts.reference_regression_predictive import fit_reference_regression


def fixture():
    v=np.linspace(-2,2,50);x=np.column_stack((np.ones(50),v));y=1+2*v+.1*np.sin(7*v)
    return x,y


def test_matches_closed_form_and_preserves_coefficient_uncertainty():
    x,y=fixture();fit=fit_reference_regression(x,y)
    beta=np.linalg.lstsq(x,y,rcond=None)[0];s=np.linalg.norm(y-x@beta)/np.sqrt(len(y)-x.shape[1])
    query=np.array([[1.,0.],[1.,4.]])
    loc,scale,df=fit.location_scale(query)
    np.testing.assert_allclose(loc,query@beta,atol=1e-13)
    expected=s*np.sqrt(1+np.einsum('ij,jk,ik->i',query,np.linalg.inv(x.T@x),query))
    np.testing.assert_allclose(scale,expected,rtol=1e-13)
    assert df==48 and scale[1]>scale[0]>s
    assert not fit.snapshot()['structure_evidence_authorized']


def test_predictive_density_integrates_to_one():
    x,y=fixture();fit=fit_reference_regression(x,y);query=np.array([[1.,.3]])
    loc,scale,df=fit.location_scale(query)
    value,error=quad(lambda z:float(np.exp(fit.logpdf(query,[z])[0])),loc[0]-1000*scale[0],loc[0]+1000*scale[0],epsabs=1e-9)
    assert value==pytest.approx(1,abs=1e-8)
    assert error<1e-8


def test_design_units_and_basis_permutation_preserve_prediction():
    x,y=fixture();query=np.array([[1.,3.],[1.,-1.]])
    first=fit_reference_regression(x,y).location_scale(query)
    factors=np.array([1e-20,-1e20])
    other=fit_reference_regression((x*factors)[:,::-1],y).location_scale((query*factors)[:,::-1])
    np.testing.assert_allclose(first[0],other[0],atol=1e-12)
    np.testing.assert_allclose(first[1],other[1],rtol=1e-12)


def test_response_units_transform_density_by_jacobian():
    x,y=fixture();query=x[:4];factor=1e-8
    first=fit_reference_regression(x,y);second=fit_reference_regression(x,y*factor)
    np.testing.assert_allclose(second.logpdf(query,y[:4]*factor),first.logpdf(query,y[:4])-np.log(factor),atol=1e-10)


@pytest.mark.parametrize('kind',['rank','zero','exact','short','nonfinite'])
def test_improper_or_unresolved_cases_are_not_repaired_by_jitter(kind):
    x,y=fixture()
    if kind=='rank':x=np.column_stack((x,x[:,1]))
    elif kind=='zero':x[:,1]=0
    elif kind=='exact':y=x@np.array([1.,2.])
    elif kind=='short':x=x[:4];y=y[:4]
    else:y[0]=np.nan
    with pytest.raises(ValueError):fit_reference_regression(x,y)



def test_opt_in_keeps_full_rank_reference_snapshot_exact():
    from scripts.reference_regression_predictive import fit_rank_reduced_reference_regression

    x, y = fixture()
    assert fit_rank_reduced_reference_regression(x, y).snapshot() == fit_reference_regression(x, y).snapshot()


def test_projected_prediction_matches_identifiable_design():
    from scripts.reference_regression_predictive import fit_rank_reduced_reference_regression

    x, y = fixture()
    duplicate = np.column_stack((x, 3*x[:, 1], np.zeros(len(x))))
    model = fit_rank_reduced_reference_regression(duplicate, y)
    expected = fit_reference_regression(x, y)
    np.testing.assert_allclose(model.logpdf(duplicate, y), expected.logpdf(x, y), atol=1e-10)
    assert model.location_scale(duplicate)[2] == len(x)-2
    with pytest.raises(ValueError, match='dimension mismatch'):
        model.location_scale(x)


def test_projected_bank_snapshot_roundtrip_and_development_role():
    import json
    from hypothesis_mvp.data.roles import DataRole, RoleDataset
    from scripts.s2_frozen_recovery import restore_law
    from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND, RANK_REDUCED_BACKEND

    x, y = fixture()
    x = np.column_stack((x[:, 1], x[:, 1]))
    rows = [{'expression':'x0+x1', 'source':'engine:fixture'}]
    ids = tuple(map(str, range(len(x))))
    fit = RoleDataset(DataRole.DEVELOPMENT, x, y)
    with pytest.raises(ValueError, match='rank deficiency'):
        Law(rows, fit, ids, backend=REFERENCE_BACKEND)
    validation = RoleDataset(DataRole.VALIDATION, x, y)
    with pytest.raises(ValueError, match='development fitting rows'):
        Law(rows, validation, ids, backend=RANK_REDUCED_BACKEND)
    law = Law(rows, fit, ids, backend=RANK_REDUCED_BACKEND)
    snapshot = json.loads(json.dumps(law.snapshot()))
    restored = restore_law(snapshot)
    assert restored.identity == law.identity and restored.backend == RANK_REDUCED_BACKEND
    np.testing.assert_array_equal(restored.logpdf(validation), law.logpdf(validation))
    snapshot['components'][0]['predictor']['basis'][0][0] += 0.01
    with pytest.raises(ValueError, match='subspace|identity'):
        restore_law(snapshot)
