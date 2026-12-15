"""No API, no LLM, no fitting or heldout data; strict synthetic regression tests."""
from __future__ import annotations

from copy import deepcopy
import json

import pytest

from scripts.s2_plan_batch_audit import (
    INPUT_SCHEMA, PlanContractError, audit_plan_batch, require_execution_ready,
)
from scripts.audit_s2_plan_contract import audit_file


def fixture():
    return {
        "schema": INPUT_SCHEMA,
        "catalog": {
            "materials": [
                {"id": "m0", "expression": "x0**2"},
                {"id": "m1", "expression": "x1**2"},
                {"id": "m2", "expression": "x0*x1"},
                {"id": "m3", "expression": "sqrt(x0)"},
            ],
            "parents": [{"id": "p0", "expression": "x0+x1"}],
        },
        "allowed_actions": ["correction_term", "new_skeleton"],
        "plans": [
            {"plan_id": "a", "action": "correction_term", "parent_id": "p0",
             "site_path": [0], "selected_material_ids": ["m1"],
             "claimed_material_ids": ["m1"], "rationale": "选择 x1² 作为修正素材"},
        ],
    }


def status(doc):
    return audit_plan_batch(doc)["plans"][0]


def test_valid_rationale_and_frozen_ids():
    d = fixture()
    assert status(d)["status"] == "pass"
    assert require_execution_ready(d)["counts"]["pass"] == 1


@pytest.mark.parametrize("rationale", [
    "选择 x0² 作为素材", "选择了 x0^2 作为素材", "选了 x0**2 作为修正项",
    "采用素材 x0²", "selected x0^2 as the material",
])
def test_five_synthetic_mismatch_variants(rationale):
    # These are synthetic fixtures resembling the disclosed x0^2/x1^2 failure,
    # NOT assertions about five unavailable historical plan records.
    d = fixture()
    d["plans"][0]["rationale"] = rationale
    row = status(d)
    assert row["status"] == "reject"
    assert "rationale_selection_disagrees_with_material" in row["issues"]
    with pytest.raises(PlanContractError):
        require_execution_ready(d)


def test_structured_claim_mismatch_even_without_rationale_reference():
    d = fixture()
    d["plans"][0]["claimed_material_ids"] = ["m0"]
    d["plans"][0]["rationale"] = "尝试新形式"  # no parseable claim
    assert "claimed_ids_disagree_with_selection" in status(d)["issues"]


def test_invalid_reference_does_not_silently_substitute_material():
    d = fixture()
    d["plans"][0]["selected_material_ids"] = ["MISSING"]
    assert status(d)["status"] == "reject"
    assert "selected_material_not_in_frozen_catalog" in status(d)["issues"]


def test_multiple_selection_claims_are_review_not_automatic_rejection():
    d = fixture()
    d["plans"][0]["rationale"] = "选择 x0² 或选择 x1² 需要比较"
    row = status(d)
    assert row["status"] == "review"
    assert "multiple_rationale_claims_manual_review" in row["notes"]


def test_unquoted_reference_is_not_unjustified_semantic_proof():
    d = fixture()
    d["plans"][0]["rationale"] = "考虑 x0² 的替代作用，并检查 x1²"
    assert status(d)["status"] == "pass"
    assert "no_explicit_rationale_selection_claim" in status(d)["notes"]
    assert audit_plan_batch(d, rationale_policy="require_explicit")["plans"][0]["status"] == "review"


def test_proposal_without_material_for_new_skeleton():
    d = fixture()
    p = d["plans"][0]
    p.update(action="new_skeleton", parent_id=None, site_path=None,
             selected_material_ids=[], claimed_material_ids=[], rationale="提出新的分数次幂关系")
    assert status(d)["status"] == "pass"


def test_unexpected_data_fields_rejected_without_reaching_execution():
    d = fixture()
    d["plans"][0]["reporting_y"] = 7.0
    assert "unexpected_plan_fields" in status(d)["issues"]


def test_unknown_historical_claim_is_review_not_false_error():
    d = fixture()
    d["plans"][0]["claimed_material_ids"] = None
    d["plans"][0]["rationale"] = "实验局部结构修补"
    row = status(d)
    assert row["status"] == "review"
    assert not row["issues"]
    assert "structured_claim_unavailable_manual_review" in row["notes"]


def test_unknown_structured_claim_can_still_detect_literal_mismatch():
    d = fixture()
    d["plans"][0]["claimed_material_ids"] = None
    d["plans"][0]["rationale"] = "选了 x0² 作为素材"
    assert status(d)["status"] == "reject"
    assert "rationale_selection_disagrees_with_material" in status(d)["issues"]


def test_negated_material_claim_is_not_a_false_rejection():
    d = fixture()
    d["plans"][0]["rationale"] = "不选择 x0²，改用另一个素材"
    row = status(d)
    assert row["status"] == "review"
    assert "rationale_selection_disagrees_with_material" not in row["issues"]


def test_duplicate_plan_rejected():
    d = fixture()
    p = deepcopy(d["plans"][0])
    d["plans"].append(p)
    rows = audit_plan_batch(d)["plans"]
    assert rows[0]["status"] == "pass"
    assert rows[1]["status"] == "reject"
    assert "duplicate_plan_id" in rows[1]["issues"]


def test_deterministic_and_does_not_mutate():
    d = fixture()
    original = deepcopy(d)
    assert audit_plan_batch(d) == audit_plan_batch(d)
    assert d == original


def test_invalid_catalog_or_action_fails_closed():
    d = fixture()
    d["allowed_actions"] = []
    with pytest.raises(ValueError):
        audit_plan_batch(d)
    d = fixture()
    d["catalog"]["materials"].append(deepcopy(d["catalog"]["materials"][0]))
    with pytest.raises(ValueError):
        audit_plan_batch(d)


def test_cli_audit_is_new_output_and_input_bytes_unchanged(tmp_path):
    d = fixture()
    src, out = tmp_path / "source.json", tmp_path / "result.json"
    original_bytes = json.dumps(d, ensure_ascii=False).encode("utf-8")
    src.write_bytes(original_bytes)
    audit = audit_file(src, out)
    assert src.read_bytes() == original_bytes
    assert audit["counts"] == {"pass": 1, "reject": 0, "review": 0, "total": 1}
    assert "source_file_sha256" in json.loads(out.read_text(encoding="utf8"))
    with pytest.raises(FileExistsError):
        audit_file(src, out)
    with pytest.raises(FileExistsError):
        audit_file(src, src)


def test_invalid_site_rejected():
    d = fixture()
    d["plans"][0]["site_path"] = [-1]
    assert "invalid_site_path" in status(d)["issues"]
