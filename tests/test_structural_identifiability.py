"""H1 correctness, numerical identities, leakage and fail-closed controls."""
from dataclasses import replace
import numpy as np
import pytest
from hypothesis_mvp.data.roles import RoleDataset, DataRole, AcquisitionCovariates, covariate_fingerprint
from hypothesis_mvp.discovery.structural_identifiability import (
    Candidate, H1Policy, H1Input, analyze, fixed_formula_relation, freeze_candidate_identity,
    pcpi_reference_view, _fit, _gap, _adequacy)
from hypothesis_mvp.pcpi.reference import NormalInverseGammaPrior


def case(expressions=("1+x0", "1+x0**2"), sigma=.1):
    rng=np.random.default_rng(4401)
    x=rng.uniform(.2,3,(120,1)); c=rng.uniform(.2,3,(50,1)); a=np.linspace(.1,4,61)[:,None]
    y=1+x[:,0]**2+rng.normal(0,.1,len(x)); cy=1+c[:,0]**2+rng.normal(0,.1,len(c))
    candidates=tuple(Candidate(str(i), e, "engine:pysr" if i%2==0 else "engine:e2e") for i,e in enumerate(expressions))
    d=H1Input(RoleDataset(DataRole.DEVELOPMENT,x,y),RoleDataset(DataRole.VALIDATION,c,cy),
        AcquisitionCovariates(DataRole.ACQUISITION_POOL,a,covariate_fingerprint(a)),
        tuple(f"f{i}" for i in range(len(x))),tuple(f"c{i}" for i in range(len(c))),tuple(f"a{i}" for i in range(len(a))),
        tuple(i%2 for i in range(len(x))),freeze_candidate_identity(candidates))
    p=H1Policy(4,sigma,"known synthetic test" if sigma else "unknown","fixed_design_known_noise" if sigma else "historical_descriptive")
    return candidates,d,p


def test_exact_polynomial_identity_no_symbolic_expansion_runtime():
    a,b=Candidate("a","(x0+1)**2","x"),Candidate("b","x0**2+2*x0+1","y")
    assert fixed_formula_relation(a,b,1)=="proved_equal_real_polynomials"
    assert fixed_formula_relation(a,replace(b,expression="x0**2+1"),1)=="different_real_polynomials"


@pytest.mark.parametrize("expression",["x0/x0","sqrt(x0**2)","sin(x0)","x0**100000000","__import__('os').system('echo BAD')"])
def test_symbolic_unsupported_not_proved(expression):
    a,b=Candidate("a",expression,"x"),Candidate("b","x0","y")
    assert fixed_formula_relation(a,b,1)=="symbolic_equivalence_unknown"


def test_same_model_support_not_same_fixed_formula():
    c,d,p=case(("2*x0+1","3*x0+1"))
    pair=analyze(c,d,p)["pairs"][0]
    assert pair["fixed_formula_relation"]=="different_real_polynomials"
    assert pair["refit_support_relation"]=="same_compiled_support"
    assert pair["action_budget_resolution"]=="below_resolution"
    assert pair["action"]["best_budget_upper"]<1e-10


def test_fixed_formula_equality_does_not_merge_different_refit_support():
    c,d,p=case(("(x0+1)**2","x0**2+2*x0+1"))
    pair=analyze(c,d,p)["pairs"][0]
    assert pair["fixed_formula_relation"]=="proved_equal_real_polynomials"
    assert pair["refit_support_relation"]=="different_compiled_support"


def test_joint_uncertainty_matches_direct_shared_noise_map():
    rng=np.random.default_rng(3)
    x=rng.uniform(.2,3,40); q=rng.uniform(.1,4,25); y=x*x+rng.normal(0,.1,len(x))
    a,b=np.c_[np.ones(len(x)),x],np.c_[np.ones(len(x)),x*x]
    aa,bb=np.c_[np.ones(len(q)),q],np.c_[np.ones(len(q)),q*q]
    f,g=_fit(a,y,aa,aa,1e8),_fit(b,y,bb,bb,1e8)
    point,lo,hi=_gap(f,g,"action",.1,.01)
    from scipy.stats import chi2
    exact=(aa@np.linalg.pinv(a)-bb@np.linalg.pinv(b))
    expected=np.sqrt(chi2.isf(.01,4))*np.linalg.norm(exact,axis=1)
    np.testing.assert_allclose(hi-point,expected,rtol=1e-11,atol=1e-11)
    np.testing.assert_allclose(lo,np.maximum(point-expected,0),rtol=1e-11,atol=1e-11)


def test_adequacy_matches_dense_covariance():
    rng=np.random.default_rng(31)
    a=rng.normal(size=(30,3)); b=rng.normal(size=(16,3)); y=rng.normal(size=30); cy=rng.normal(size=16)
    f=_fit(a,y,b,b,1e8)
    z=(cy-b@np.linalg.lstsq(a,y,rcond=None)[0])/.7
    k=b@np.linalg.pinv(a)
    stat=z@np.linalg.solve(np.eye(len(b))+k@k.T,z)
    assert _adequacy(f,cy,.7,.01)["chi_square"]==pytest.approx(stat,rel=1e-12)


def test_absolute_model_check_rejects_wrong_but_not_true_family():
    c,d,p=case()
    r=analyze(c,d,p)
    assert [x["adequacy"]["status"] for x in r["candidates"]]==["rejected","not_rejected"]
    assert not r["pairs"][0]["both_not_rejected"]
    assert r["potential_competing_pairs"]==0
    assert not r["query_authorized"]


def test_unknown_noise_does_not_invent_separation():
    c,d,p=case(sigma=None)
    r=analyze(c,d,p)
    assert r["adequacy_status"]=="unknown"
    assert r["pairs"][0]["reason"]=="unknown_observation_noise"
    assert r["pairs"][0]["action_budget_resolution"]=="unknown"
    assert r["pairs"][0]["raw_action_mean_gap"]["full_fit_rms"]>0


def test_unsupported_candidate_stays_unknown():
    c,d,p=case(("x0**2", "__import__('os').system('echo BAD')"))
    r=analyze(c,d,p)
    assert r["candidate_count"]==2 and r["evaluated_candidates"]==1
    assert r["pairs"][0]["status"]=="unresolved"
    assert r["candidates"][1]["adequacy"]["status"]=="unknown"


def test_domain_failure_on_action_rows_not_silently_deleted():
    c,d,p=case(("x0","sqrt(x0)"))
    a=np.linspace(-1,4,len(d.action_ids))[:,None]
    d=replace(d,actions=AcquisitionCovariates(DataRole.ACQUISITION_POOL,a,covariate_fingerprint(a)))
    r=analyze(c,d,p)
    assert r["evaluated_candidates"]==1
    assert r["pairs"][0]["status"]=="unresolved"


def test_rank_deficiency_fails_closed():
    a=np.c_[np.ones(10),np.ones(10)]
    with pytest.raises(ValueError,match="rank-deficient"):
        _fit(a,np.ones(10),a,a,1e8)


def test_role_boundaries_and_row_identity():
    c,d,p=case()
    with pytest.raises(ValueError,match="VALIDATION"):
        analyze(c,replace(d,check=RoleDataset(DataRole.UNTOUCHED_HELDOUT,d.check.X,d.check.y)),p)
    with pytest.raises(ValueError,match="response-free"):
        analyze(c,replace(d,actions=RoleDataset(DataRole.ACQUISITION_POOL,d.actions.X,np.zeros(len(d.actions.X)))),p)
    with pytest.raises(ValueError,match="row ID overlap"):
        analyze(c,replace(d,action_ids=(d.refit_ids[0],)+d.action_ids[1:]),p)
    with pytest.raises(ValueError,match="candidate identity"):
        analyze((replace(c[0],expression="x0"),c[1]),d,p)


def test_no_candidate_reordering_changes_result():
    c,d,p=case()
    assert analyze(c,d,p)==analyze(tuple(reversed(c)),d,p)


def test_check_responses_cannot_change_pair_search_evidence_or_coefficients():
    c,d,p=case()
    first=analyze(c,d,p)
    second=analyze(c,replace(d,check=RoleDataset(DataRole.VALIDATION,d.check.X,d.check.y+1000)),p)
    assert first["pairs"][0]["observed"]==second["pairs"][0]["observed"]
    assert first["pairs"][0]["action"]==second["pairs"][0]["action"]
    assert [x["outer_coefficients"] for x in first["candidates"]]==[x["outer_coefficients"] for x in second["candidates"]]
    assert second["adequacy_status"]=="all_tested_rejected"


def test_pcpi_bridge_real_reference_normalization_and_aliases():
    c,d,p=case(("1+x0", "2*x0+1", "1+x0**2"))
    view=pcpi_reference_view(c,d,p,NormalInverseGammaPrior())
    assert len(view["structures"])==2
    assert sum(len(s["aliases"]) for s in view["structures"])==3
    assert all(s["prior_probability"]==pytest.approx(.5) for s in view["structures"])
    assert view["probability_sum"]==pytest.approx(1)
    assert sum(s["probability"] for s in view["operational_classes"])==pytest.approx(1)
    other=pcpi_reference_view(c,replace(d,check=RoleDataset(DataRole.VALIDATION,d.check.X,d.check.y+1000)),p,NormalInverseGammaPrior())
    assert other==view
    assert not view["query_authorized"]


def test_pcpi_bridge_does_not_silently_drop_unadaptable_member():
    c,d,p=case(("x0", "unsupported(x0)"))
    with pytest.raises(ValueError): pcpi_reference_view(c,d,p,NormalInverseGammaPrior())


def test_response_and_noise_scale_equivariance():
    c,d,p=case()
    r=analyze(c,d,p)
    d2=replace(d,refit=RoleDataset(DataRole.DEVELOPMENT,d.refit.X,d.refit.y*7),check=RoleDataset(DataRole.VALIDATION,d.check.X,d.check.y*7))
    s=analyze(c,d2,replace(p,noise_sd=p.noise_sd*7))
    assert s["pairs"][0]["action"]["best_budget_lower"]==pytest.approx(r["pairs"][0]["action"]["best_budget_lower"])
    assert s["candidates"][0]["adequacy"]["p_value"]==pytest.approx(r["candidates"][0]["adequacy"]["p_value"])

def test_observation_only_without_query_pool_preserves_unknown():
    candidates, data, policy = case(sigma=None)
    data = replace(data, actions=None, action_ids=())
    report = analyze(candidates, data, policy)
    pair, = report['pairs']
    assert pair['observed_resolution'] == 'unknown'
    assert 'raw_check_mean_gap' in pair and 'raw_action_mean_gap' not in pair
    assert report['identities']['actions'] is None
    view = pcpi_reference_view(candidates, data, policy, NormalInverseGammaPrior())
    assert view['partition_domain'] == 'historical_check_covariates_only'
    assert view['action_identity'] is None and not view['query_authorized']
