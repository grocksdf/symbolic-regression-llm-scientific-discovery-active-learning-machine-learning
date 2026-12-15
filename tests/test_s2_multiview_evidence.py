"""Offline checks for the R1 representation, independently of proposal generation."""
import json

import numpy as np
import pytest

from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.s2_multiview_evidence import build_evidence


def _bind(d):
    d["identity"] = digest({k: v for k, v in d.items() if k != "identity"})


def _snapshot(n=96):
    rng = np.random.default_rng(41)
    X = rng.normal(size=(n, 2))
    # Disagreement is exactly abs(x0); the residual magnitude is proportional to it.
    cp = np.column_stack([3. - X[:, 0], 3. + X[:, 0]])
    y = 3. + 2. * X[:, 0]
    ids = [f"private-diagnosis-{i}" for i in range(n)]
    records = [
        {"probe": name, "fold_relative_gains": gains, "out_of_fold_relative_gain": np.mean(gains).item(),
         "coefficient_signs": [1, 1], "advisory_location_signal": True}
        for name, gains in [("x0*x1", [.2, .3]), ("x1", [.21, .15]), ("x0", [.1, .1])]]
    diagnostic = {
        "bank_identity": "bank", "fit_identity": "fit", "diagnostic_data_identity": "diagnosis",
        "diagnostic_row_ids": ids.copy(), "diagnostic_count": n,
        "probe_language": {"evaluated_count": 3, "available_count": 4},
        "probe_evidence": records[:2], "evaluated_probe_evidence": records,
        "probe_competition": {"status": "reported_competitors_not_separated_by_fold_order",
                              "unseparated_competitors": ["x1"], "scope": "all_evaluated_probes_before_display_truncation"}}
    _bind(diagnostic)
    fit = [{"x": [81. + i, -32. - i], "y": 17. + i, "bank_location": 16. + i}
           for i in range(5)]
    return dict(X=X, y=y, component_locations=cp, weights=[.5, .5], row_ids=ids, fold_ids=np.arange(n) % 2,
                bank_identity="bank", fit_identity="fit", diagnosis_identity="diagnosis",
                diagnostic=diagnostic, fit_examples=fit)


def test_report_binding_mass_location_and_distinct_prompt_sources():
    source = _snapshot()
    report, brief = build_evidence(**source)
    assert report["identity"] == digest({k: v for k, v in report.items() if k != "identity"})
    assert brief["report_identity"] == report["identity"]
    assert list(brief["views"]) == ["V1", "V2", "V3", "V4", "V5"]
    assert len(json.dumps(brief, separators=(",", ":")).encode()) <= 2048
    assert "private-diagnosis" not in json.dumps(brief)
    table = report["views"]["V1"]["rows"]
    np.testing.assert_allclose([r[4] for r in table], 3.)
    np.testing.assert_allclose([r[5] for r in table], 2 * source["X"][:, 0])
    ranks = [0, 24, 48, 71, 95]
    expected = sorted(table, key=lambda r: (r[5], r[0]))
    assert report["views"]["V1"]["signed_residual_order_quantiles"] == [expected[i] for i in ranks]
    assert brief["views"]["V1"]["in_sample_fit_x_y_location_residual"] == [
        [[81., -32.], 17., 16., 1.], [[83., -34.], 19., 18., 1.], [[85., -36.], 21., 20., 1.]]
    assert report["views"]["V2"]["all_evaluated_records"] == source["diagnostic"]["evaluated_probe_evidence"]
    # The leading score is copied even though this fixture's raw residual is linear in x0 only.
    assert brief["views"]["V2"]["probe_fold_gains"][0] == ["x0*x1", [.2, .3]]
    assert brief["views"]["V2"]["unseparated"] == ["x1"]
    assert report["views"]["V2"]["not_in_brief"] == 1
    np.testing.assert_allclose(report["views"]["V5"]["between_location_sd"], np.abs(source["X"][:, 0]))
    assert brief["views"]["V5"]["fold_corr_sd_abs_r"] == [1., 1.]
    quadrant_n = sum(r["n"] for r in report["views"]["V3"]["cells"])
    assert quadrant_n == 96
    assert all(sum(f["n"] for f in r["by_fold"]) == r["n"] for r in report["views"]["V3"]["cells"])
    source["fit_examples"][1]["y"] += 2.  # A fit row omitted from display still binds the report.
    assert build_evidence(**source)[0]["identity"] != report["identity"]
    source["fit_examples"][1]["y"] -= 2.
    source["fold_ids"] = 1 - source["fold_ids"]
    assert build_evidence(**source)[0]["input_hashes"]["folds"] != report["input_hashes"]["folds"]


def test_tied_support_shapes_constant_atom_and_large_scale():
    source = _snapshot(48)
    source["X"] = np.column_stack([np.repeat([2., 3., 7.], 16), np.ones(48)])
    source["y"] = np.repeat([8., 1., 5.], 16)
    source["component_locations"] = np.zeros((48, 1))
    source["weights"] = [1.]
    report, brief = build_evidence(**source)
    shape = report["views"]["V4"]["axes"]
    assert shape[0]["upper_cuts"] == [2., 3.]
    assert [b["mean"] for b in shape[0]["bins"]] == [8., 1., 5.]
    assert [b["n"] for b in shape[0]["bins"]] == [16] * 3
    assert shape[1]["upper_cuts"] == []
    assert brief["views"]["V4"]["eligible_axes"] == 1
    assert brief["views"]["V5"]["fold_corr_sd_abs_r"] == [None, None]
    source["component_locations"][:] = 1e300
    source["y"] = np.full(48, 1.5e300)
    report, brief = build_evidence(**source)
    assert np.isclose(report["views"]["V1"]["residual"]["rmse"], .5e300)
    json.dumps(brief, allow_nan=False)


def test_short_constant_data_support_and_empty_probe_records():
    source = _snapshot(1)
    source["X"] = np.ones((1, 2))
    source["weights"] = [1., 0.]
    source["component_locations"] = [[1., 1e300]]
    d = source["diagnostic"]
    for key in ("probe_competition", "probe_language"):
        d.pop(key)
    d.update(probe_evidence=[], evaluated_probe_evidence=[], unresolved_reason="insufficient_diagnostic_half_rows")
    _bind(d)
    source["fit_examples"] = source["fit_examples"][:1]
    report, brief = build_evidence(**source)
    assert report["views"]["V1"]["rows"][0][4] == 1.
    assert len(brief["views"]["V1"]["in_sample_fit_x_y_location_residual"]) == 1
    assert brief["views"]["V1"]["diagnosis_fold_n_mean_r_rms_r"] == [[1, None, None]]
    assert brief["views"]["V3"]["eligible_total"] == [0, 0]
    assert brief["views"]["V4"]["eligible_axes"] == 0
    assert brief["views"]["V5"]["fold_mean_between_location_sd"] == [None]
    assert brief["views"]["V2"]["unresolved"] == "insufficient_diagnostic_half_rows"


@pytest.mark.parametrize("field,value", [
    ("weights", [.9, .3]), ("weights", [-.1, 1.1]), ("fit_identity", "wrong"), ("diagnosis_identity", "wrong"),
    ("component_locations", [[0.]]), ("fold_ids", [False, True]), ("fit_examples", []),
    ("y", [np.nan]), ("row_ids", ["duplicated"] * 96)])
def test_invalid_inputs_fail(field, value):
    source = _snapshot()
    source[field] = value
    with pytest.raises(ValueError):
        build_evidence(**source)


def test_mismatched_row_order_stale_and_extended_diagnostics_fail():
    source = _snapshot()
    source["row_ids"].reverse()
    with pytest.raises(ValueError, match="identity mismatch"):
        build_evidence(**source)
    source["row_ids"].reverse()
    d = source["diagnostic"]
    d["probe_language"]["extended_positive_domain_only"] = True
    with pytest.raises(ValueError, match="identity mismatch"):
        build_evidence(**source)
    _bind(d)
    with pytest.raises(ValueError, match="original registered"):
        build_evidence(**source)
    del d["probe_language"]["extended_positive_domain_only"]
    d["evaluated_probe_evidence"][2]["probe"] = "sqrt(x0)"
    _bind(d)
    with pytest.raises(ValueError, match="original registered"):
        build_evidence(**source)
