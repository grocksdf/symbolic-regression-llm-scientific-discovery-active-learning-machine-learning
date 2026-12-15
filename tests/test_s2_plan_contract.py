"""Test independent material commitments without any provider or benchmark data."""
import ast
from copy import deepcopy

import pytest

from scripts import s2_plan_contract as contract
from scripts import structured_edit_protocol as edits
from scripts.structured_prompt_codec import compact_catalog, decode_plan


def make_plan(parent, expressions, rationale="Test the local relationship.", operation="replace"):
    catalog = edits.build_catalog([{"expression": parent}], 6, "fixture-bank", 0)
    _, aliases = compact_catalog(catalog)
    by_expression = {row["expression"]: row["material_id"] for row in catalog["materials"]}
    by_id = {material_id: alias for alias, material_id in aliases.items()}
    wire = [by_id[by_expression[ast.unparse(ast.parse(expr, mode="eval").body)]]
            for expr in expressions]
    row = {"parent_index": 0, "site_path": [], "materials": wire, "operation": operation,
           "rationale": rationale}
    plan = edits.parse_plan(decode_plan(row, aliases), catalog, {})
    return plan, catalog, wire, aliases


def audit(fixture, claims):
    plan, catalog, wire, aliases = fixture
    return contract.audit_material_claims(plan, catalog, wire, claims, aliases)


# Verbatim rationale excerpts and resolved expressions from the five historical
# records. Build a minimal standalone catalog, so its wire aliases are renumbered.
# Legacy proposals did not contain an expression commitment.
@pytest.mark.parametrize("operation,excerpt,actual,wrong_echo", [
    pytest.param("add", "the existing x0**2 subtree (n26)", "x1 ** 2", "x0**2",
                 id="BPG10-4401-plan0"),
    pytest.param("multiply", "Multiplying it by the x0**2 subtree (n26)", "x1 ** 2", "x0**2",
                 id="BPG10-4401-plan1"),
    pytest.param("replace", "the raw x0^4 subtree (n42)", "x1 ** 4", "x0**4",
                 id="BPG18-4401-plan1"),
    pytest.param("add", "augmented with n96 = x1^2", "x5 ** 2", "x1**2",
                 id="II.36.38_4_0-4401-plan1"),
    # This original only named the wrong variable. Its precise intended coefficient
    # is unknown. The hypothetical echo below changes just x2 to x0.
    pytest.param("multiply", "multiplying the x0-scaled leaf n3", "x2 * -0.45230108",
                 "x0 * -0.45230108", id="PO6-4402-plan0"),
])
def test_frozen_mismatch_examples(operation, excerpt, actual, wrong_echo):
    fixture = make_plan(actual, [actual], excerpt, operation)
    legacy = audit(fixture, None)
    assert legacy["status"] == "missing"
    assert legacy["rationale_status"] == "manual_review"
    assert legacy["resolved_expressions"] == [actual]
    assert audit(fixture, [wrong_echo])["status"] == "mismatch"
    consistent = audit(fixture, [actual])
    assert consistent["status"] == "verified"
    assert consistent["rationale_status"] == "manual_review"


def test_verified_record_is_bound_and_does_not_mutate_inputs():
    fixture = make_plan("x0*x1+x1", ["x1", "x0*x1"], rationale="Perhaps x0 or x1.")
    claims = [" (  x1 ) ", "x0 * (x1)"]
    before = deepcopy((fixture, claims))
    result = audit(fixture, claims)
    assert result["status"] == "verified"
    assert result["rationale_status"] == "manual_review"
    assert audit(fixture, claims) == result and (fixture, claims) == before
    plan, catalog, _, _ = fixture
    contract.verify_record(result, plan, catalog)
    for field, replacement in (("status", "missing"), ("resolved_expressions", ["x0", "x0*x1"])):
        with pytest.raises(ValueError):
            contract.verify_record({**result, field: replacement}, plan, catalog)


@pytest.mark.parametrize("raw_materials", [None, "n0", [], ["n0", "n0"], ["n999", "n0"]])
def test_raw_aliases_must_bind_ordered_materials(raw_materials):
    plan, catalog, _, aliases = make_plan("x0+x1", ["x0", "x1"])
    row = contract.audit_material_claims(plan, catalog, raw_materials, ["x0", "x1"], aliases)
    assert row["status"] == "invalid"


def test_crossed_order_and_corrupt_map():
    plan, catalog, wire, aliases = make_plan("x0+x1", ["x0", "x1"])
    assert contract.audit_material_claims(plan, catalog, wire, ["x1", "x0"], aliases)["status"] == "mismatch"
    assert contract.audit_material_claims(plan, catalog, wire[::-1], ["x0", "x1"], aliases)["status"] == "invalid"
    crossed = dict(aliases)
    crossed[wire[0]], crossed[wire[1]] = aliases[wire[1]], aliases[wire[0]]
    with pytest.raises(ValueError):
        contract.audit_material_claims(plan, catalog, wire, ["x0", "x1"], crossed)


def test_no_algebraic_rewrite_receives_syntactic_credit():
    assert audit(make_plan("x0*x1", ["x0*x1"]), ["x1*x0"])["status"] == "mismatch"


@pytest.mark.parametrize("claims", [[], {}, "x0", [1], ["x0", "x0"], [""], ["x0**"],
                                     ["x0" * 2090], ["+".join(["x0"] * 200)],
                                     ["(" * 450 + "x0" + ")" * 450], ["-" * 3400 + "x0"]])
def test_bad_or_oversize_echo_fails_closed_without_execution(claims):
    assert audit(make_plan("x0", ["x0"]), claims)["status"] == "invalid"


@pytest.mark.parametrize("claims,status", [([], "verified"), (None, "missing"), (["x0"], "invalid")])
def test_empty_selection_requires_explicit_empty_commitment(claims, status):
    assert audit(make_plan("x0", [], operation="new_skeleton"), claims)["status"] == status


@pytest.mark.parametrize("field,value", [("parent_index", 1), ("site_path", [0, 0]),
                                        ("materials", None)])
def test_existing_typed_parser_enforces_parent_site_and_material_list(field, value):
    catalog = edits.build_catalog([{"expression": "x0+x1"}], 2, "fixture-bank", 0)
    row = {"parent_index": 0, "site_path": [], "materials": [], "operation": "add",
           "rationale": "exploratory", field: value}
    with pytest.raises(ValueError):
        edits.parse_plan(row, catalog, {})
