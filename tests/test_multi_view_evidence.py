import numpy as np
import pytest

from hypothesis_mvp.discovery.multi_view_evidence import (
    MultiViewInput, build_multiview_evidence, build_llm_evidence_brief,
)


def make_input(n=120):
    rng = np.random.default_rng(17)
    x0 = rng.uniform(-2, 2, n)
    x1 = rng.uniform(-2, 2, n)
    X = np.column_stack([x0, x1])
    residual = 0.7 * x0 * x1 + 0.2 * x0**2 + rng.normal(0, .05, n)
    y = 1.5 * x0 - .3 * x1 + residual
    bank = y - residual
    component = np.column_stack([bank, bank + .15 * x0, bank - .1 * x1])
    folds = np.arange(n) % 2
    probes = {"x0": x0, "x1": x1, "x0_sq": x0**2, "x0_x1": x0*x1}
    return MultiViewInput(X, y, bank, residual, folds,
        tuple(f"s{i}" for i in range(n)), "bank-test-v1", "development_search",
        component, np.array([.5, .3, .2]), probes, min_region_count=8)


def test_builds_five_independent_views_and_identity():
    report = build_multiview_evidence(make_input())
    assert report["schema"] == "bank-conditioned-multiview-evidence-v1"
    assert set(report["views"]) == {"V1_pointwise", "V2_variable_interaction", "V3_local_conditional", "V4_functional_shape", "V5_bank_uncertainty"}
    assert report["views"]["V5_bank_uncertainty"]["available"] is True
    assert report["views"]["V5_bank_uncertainty"]["weight_semantics"].startswith("predictive stacking")
    assert len(report["views"]["V1_pointwise"]["largest_absolute_residual_rows"]) == 20


def test_v2_uses_only_supplied_probe_registry():
    report = build_multiview_evidence(make_input())
    rows = report["views"]["V2_variable_interaction"]["probe_results"]
    assert {r["probe_id"] for r in rows} == {"x0", "x1", "x0_sq", "x0_x1"}


def test_llm_brief_is_bound_to_immutable_report():
    report = build_multiview_evidence(make_input())
    brief = build_llm_evidence_brief(report)
    assert brief["report_identity"] == report["report_identity"]
    changed = dict(report)
    changed["bank_identity"] = "tampered"
    with pytest.raises(ValueError):
        build_llm_evidence_brief(changed)


def test_rejects_reporting_role_and_bad_weights():
    data = make_input()
    bad = MultiViewInput(**{**data.__dict__, "source_role": "reporting"})
    with pytest.raises(ValueError):
        build_multiview_evidence(bad)
    bad_weights = MultiViewInput(**{**data.__dict__, "stacking_weights": np.array([.5, .3, .3])})
    with pytest.raises(ValueError):
        build_multiview_evidence(bad_weights)


def test_v5_can_be_explicitly_unavailable():
    data = make_input()
    data = MultiViewInput(**{**data.__dict__, "component_predictions": None, "stacking_weights": None})
    report = build_multiview_evidence(data)
    assert report["views"]["V5_bank_uncertainty"]["available"] is False


def test_requires_multiple_folds_and_aligned_rows():
    data = make_input()
    bad = MultiViewInput(**{**data.__dict__, "fold_ids": np.zeros(len(data.y), dtype=int)})
    with pytest.raises(ValueError):
        build_multiview_evidence(bad)
    bad_ids = MultiViewInput(**{**data.__dict__, "sample_ids": data.sample_ids[:-1]})
    with pytest.raises(ValueError):
        build_multiview_evidence(bad_ids)
