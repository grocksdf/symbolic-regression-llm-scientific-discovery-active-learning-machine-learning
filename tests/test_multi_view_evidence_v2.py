"""Synthetic correctness and contract tests only. No benchmark truth/reporting/API."""
from dataclasses import replace
import numpy as np
import pytest
from hypothesis_mvp.discovery.multi_view_evidence import (
    MultiViewInput, build_multiview_evidence, build_llm_evidence_brief,
    canonical_llm_evidence_payload, audit_llm_evidence_delivery,
)


def input_data(n=80):
    rng=np.random.default_rng(2)
    x=rng.normal(size=(n,2))
    bank=x[:,0]-.3*x[:,1]
    resid=.4*x[:,0]*x[:,1]+rng.normal(0,.01,n)
    cp=np.column_stack([bank-.1,bank+.1])
    return MultiViewInput(X=x, y=bank+resid, bank_prediction=bank,
        residual=resid, fold_ids=np.arange(n)%2, sample_ids=tuple(f'r{i}' for i in range(n)),
        bank_identity='hash-of-bank', source_role='development_search',
        component_predictions=cp, stacking_weights=np.array([.5,.5]),
        probe_features={'x0':x[:,0], 'x0x1':x[:,0]*x[:,1]},
        strict_experiment=True, expected_probe_ids=('x0','x0x1'))


def test_strict_valid_and_all_views_available():
    r=build_multiview_evidence(input_data())
    assert r['strict_experiment'] is True
    assert r['views']['V5_bank_uncertainty']['available']
    assert r['views']['V2_variable_interaction']['coverage_verified']


def test_reject_inconsistent_residual():
    d=input_data()
    with pytest.raises(ValueError, match='inconsistent'):
        build_multiview_evidence(replace(d,residual=d.residual+.3))


def test_reject_missing_probe_and_component_evidence():
    d=input_data()
    with pytest.raises(ValueError, match='registry mismatch'):
        build_multiview_evidence(replace(d,probe_features={'x0':d.X[:,0]}))
    with pytest.raises(ValueError, match='requires Bank component'):
        build_multiview_evidence(replace(d,component_predictions=None, stacking_weights=None))
    with pytest.raises(ValueError, match='requires expected_probe_ids'):
        build_multiview_evidence(replace(d,expected_probe_ids=None))


def test_legacy_mode_reports_v5_missing_but_does_not_fake_it():
    d=input_data()
    r=build_multiview_evidence(replace(d,strict_experiment=False,
        expected_probe_ids=None, component_predictions=None, stacking_weights=None,
        probe_features=None))
    assert not r['views']['V5_bank_uncertainty']['available']
    assert not r['views']['V2_variable_interaction']['coverage_verified']


def test_brief_delivers_pointwise_evidence_and_all_competitor_ids():
    report=build_multiview_evidence(input_data())
    brief=build_llm_evidence_brief(report,max_probe_rows=1,max_point_rows=3,max_region_rows=0)
    assert len(brief['views']['V1_pointwise']['point_input_residual_examples']) == 3
    assert set(brief['views']['V1_pointwise']['point_input_residual_examples'][0]) >= {'x','residual','sample_id','fold_id'}
    assert len(brief['views']['V2_variable_interaction']['full_competitor_index']) == 2
    assert len(brief['views']['V2_variable_interaction']['omitted_competitor_ids']) == 1
    assert brief['delivery_audit']['has_truncation'] is True
    assert brief['delivery_audit']['cannot_claim_unique_symbolic_mechanism'] is True
    assert brief['report_identity'] == report['report_identity']


def test_brief_never_silently_removes_registry():
    r=build_multiview_evidence(input_data())
    b=build_llm_evidence_brief(r,max_probe_rows=0,max_point_rows=0)
    assert len(b['views']['V2_variable_interaction']['full_competitor_index'])==2
    assert b['delivery_audit']['probe_details_delivered']==0


def test_paired_precomputed_bank_logscore_does_not_substitute_ridge_proxy():
    d=input_data(); n=len(d.y)
    d=replace(d,baseline_bank_logpdf_oof=np.full(n,-2.),
        candidate_bank_logpdf_oof={'x0':np.full(n,-1.8)},
        bank_logscore_protocol_id='pre-frozen-search-oof-configuration')
    r=build_multiview_evidence(d)
    a=r['views']['V2_variable_interaction']['bank_conditional_logscore']
    assert a['available']
    assert a['fold_results_by_candidate'][0]['mean_logscore_delta_nats_per_row']==pytest.approx(.2)
    assert r['views']['V2_variable_interaction']['probe_results'][0]['interpretation'].endswith('true symbolic mechanism')


def test_paired_bank_score_requires_identical_frozen_protocol_identity():
    d=input_data()
    with pytest.raises(ValueError,match='provided together'):
        build_multiview_evidence(replace(d,baseline_bank_logpdf_oof=np.zeros(len(d.y))))
    with pytest.raises(ValueError,match='protocol identifier'):
        build_multiview_evidence(replace(d,baseline_bank_logpdf_oof=np.zeros(len(d.y)),
            candidate_bank_logpdf_oof={'x0':np.zeros(len(d.y))}))


def test_no_truth_role_even_with_strict_mode():
    with pytest.raises(ValueError,match='search-side'):
        build_multiview_evidence(replace(input_data(),source_role='reporting'))


def test_actual_prompt_delivery_audit_detects_dropped_or_truncated_brief():
    b=build_llm_evidence_brief(build_multiview_evidence(input_data()))
    full=canonical_llm_evidence_payload(b)
    assert audit_llm_evidence_delivery(b, "instructions\n" + full)['full_payload_present_in_local_request']
    assert not audit_llm_evidence_delivery(b, full[:100])['full_payload_present_in_local_request']
