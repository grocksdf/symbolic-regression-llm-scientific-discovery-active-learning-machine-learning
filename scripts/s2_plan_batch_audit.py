"""S2 plan/material consistency contract (v1, opt-in, no provider calls).

The plan, frozen catalogs and (optional) execution slot are *structured input*.
The rationale checker is deliberately conservative: it recognizes a narrow
set of explicit material-selection claims and never claims general NLP proof.
No scores, reporting labels, fitting responses or Bank decisions are read.

This module does not mutate an existing plan or historical experiment artifact.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import json
import re
from typing import Any, Mapping

SCHEMA = "s2-plan-consistency-v1"
INPUT_SCHEMA = "s2-plan-contract-input-v1"

# Supported literal assertions, e.g. "选择了 x0² 作为素材" or "selected x1^2".
# We do NOT interpret mere mentions ("different from x0²") as selections.
_POWER_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_TERM = r"x\d+(?:(?:\s*(?:\*\*|\^)\s*\d+)|[⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
_CLAIM_PATTERN = re.compile(
    r"(?:选择了?|选了|选定|选中|选用|采用|使用|选取|所选(?:的)?(?:素材|项)?(?:是|为)?|"
    r"(?:selected|picked|chose|used)\b)"
    r"\s*(?:的)?\s*(?:素材|子树|项|term|material)?\s*(?:是|为|:|：)?\s*"
    r"[`'\"(（]?\s*(?P<term>" + _TERM + r")",
    re.IGNORECASE,
)


class PlanContractError(ValueError):
    """A plan has not satisfied the S2 execution gate."""


def stable_digest(payload: Any) -> str:
    return sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False, allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _canonical_term(expr: str) -> str:
    """Syntactic normalization only; never evaluate or prove equivalence."""
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 4096:
        raise ValueError("invalid symbolic expression")
    source = expr.strip().replace("＾", "^").replace("−", "-")
    # Convert x0² / x0³ to standard Python power syntax.
    source = re.sub(
        r"(x\d+)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: m.group(1) + "**" + m.group(2).translate(_POWER_MAP),
        source,
    )
    source = re.sub(r"(?<=\w)\s*\^\s*(?=\d)", "**", source)
    parsed = ast.parse(source, mode="eval")
    if len(list(ast.walk(parsed))) > 256:
        raise ValueError("symbolic expression exceeds audit limit")
    # AST normalization does not assert mathematical or predictive equivalence.
    return ast.dump(parsed.body, annotate_fields=True, include_attributes=False)


def _catalog(value: Any, *, field: str) -> dict[str, str]:
    if not isinstance(value, list) or len(value) > 4096:
        raise ValueError(f"{field} must be a bounded array")
    result: dict[str, str] = {}
    for item in value:
        if (not isinstance(item, dict) or set(item) != {"id", "expression"}
                or not isinstance(item["id"], str) or not item["id"].strip()
                or len(item["id"]) > 128 or item["id"] in result):
            raise ValueError(f"{field} has duplicate or invalid identifiers")
        _canonical_term(item["expression"])
        result[item["id"]] = item["expression"]
    return result


def _ids(value: Any, name: str) -> tuple[str, ...]:
    if (not isinstance(value, list) or len(value) > 64
            or any(not isinstance(v, str) or not v.strip() or len(v) > 128
                   for v in value)):
        raise ValueError(f"{name} must be a bounded list of IDs")
    if len(value) != len(set(value)):
        raise ValueError(f"{name} contains duplicate IDs")
    return tuple(value)


def _one_plan(plan: Any, materials: Mapping[str, str],
              parents: Mapping[str, str], allowed_actions: set[str] | None,
              *, rationale_policy: str) -> dict[str, Any]:
    """Report a plan verdict without editing, sampling or executing anything.

    Plans MUST contain explicit, frozen selections.  For legacy logs, an adapter
    must map old fields to this schema rather than silently guessing them.
    """
    plan_id = plan.get("plan_id") if isinstance(plan, dict) else None
    issues: list[str] = []
    notes: list[str] = []
    if not isinstance(plan, dict):
        return {"plan_id": None, "status": "reject", "issues": ["plan_not_object"],
                "notes": []}
    expected = {"plan_id", "action", "parent_id", "site_path",
                "selected_material_ids", "claimed_material_ids", "rationale"}
    if not expected.issubset(plan):
        issues.append("missing_required_fields")
    if set(plan) - expected:
        issues.append("unexpected_plan_fields")
    if (not isinstance(plan_id, str) or not plan_id.strip()
            or len(plan_id) > 128):
        issues.append("invalid_plan_id")
    action = plan.get("action")
    if (not isinstance(action, str) or not action.strip()
            or (allowed_actions is not None and action not in allowed_actions)):
        issues.append("invalid_action")
    parent_id = plan.get("parent_id")
    if parent_id is not None and (not isinstance(parent_id, str) or parent_id not in parents):
        issues.append("parent_not_in_frozen_catalog")
    site = plan.get("site_path")
    if (site is not None and (not isinstance(site, list) or len(site) > 64
             or any(type(index) is not int or index < 0 for index in site))):
        issues.append("invalid_site_path")
    selected: tuple[str, ...] = ()
    claimed: tuple[str, ...] | None = None
    try:
        selected = _ids(plan.get("selected_material_ids"), "selected_material_ids")
        if plan.get("claimed_material_ids") is not None:
            claimed = _ids(plan["claimed_material_ids"], "claimed_material_ids")
        else:
            notes.append("structured_claim_unavailable_manual_review")
    except ValueError as error:
        issues.append(str(error))
    if any(v not in materials for v in selected):
        issues.append("selected_material_not_in_frozen_catalog")
    if claimed is not None and any(v not in materials for v in claimed):
        issues.append("claimed_material_not_in_frozen_catalog")
    if claimed is not None and set(claimed) != set(selected):
        issues.append("claimed_ids_disagree_with_selection")
    rationale = plan.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 2400:
        issues.append("invalid_rationale")
    else:
        matches = list(_CLAIM_PATTERN.finditer(rationale))
        negated = any(re.search(
            r"(?:不|未|勿|别|避免|而非|不是|not\s+)$",
            rationale[max(0, m.start() - 8):m.start()], re.IGNORECASE,
        ) for m in matches)
        quoted = [m.group("term") for m in matches]
        if negated:
            # "不选择 x0²" is NOT a positive choice. Do not guess.
            notes.append("negated_rationale_selection_manual_review")
        elif len(quoted) > 1:
            # Multiple assertions may be alternatives or comparisons. Do not guess.
            notes.append("multiple_rationale_claims_manual_review")
        elif len(quoted) == 1:
            try:
                claim = _canonical_term(quoted[0])
                choices = {_canonical_term(materials[v]) for v in selected if v in materials}
                if claim not in choices:
                    issues.append("rationale_selection_disagrees_with_material")
            except (ValueError, SyntaxError):
                notes.append("rationale_claim_unparseable_manual_review")
        else:
            notes.append("no_explicit_rationale_selection_claim")
            if rationale_policy == "require_explicit":
                notes.append("explicit_claim_required_manual_review")
    status = "reject" if issues else (
        "review" if any(note.endswith("manual_review") for note in notes) else "pass")
    return {"plan_id": plan_id if isinstance(plan_id, str) else None,
            "status": status, "issues": sorted(set(issues)), "notes": sorted(set(notes)),
            "plan_sha256": stable_digest(plan)}


def audit_plan_batch(document: Mapping[str, Any],
                     *, rationale_policy: str = "warn") -> dict[str, Any]:
    """Immutable audit. Plan IDs and inputs are never rewritten."""
    if rationale_policy not in {"warn", "require_explicit"}:
        raise ValueError("invalid rationale_policy")
    if (not isinstance(document, dict) or document.get("schema") != INPUT_SCHEMA
            or set(document) != {"schema", "catalog", "plans", "allowed_actions"}):
        raise ValueError("invalid or incomplete S2 batch input schema")
    catalogs = document["catalog"]
    if not isinstance(catalogs, dict) or set(catalogs) != {"materials", "parents"}:
        raise ValueError("frozen parent and material catalogs required")
    materials = _catalog(catalogs["materials"], field="materials")
    parents = _catalog(catalogs["parents"], field="parents")
    actions = _ids(document["allowed_actions"], "allowed_actions")
    if not actions:
        raise ValueError("at least one registered action required")
    plans = document["plans"]
    if not isinstance(plans, list) or len(plans) > 10000:
        raise ValueError("plans must be a bounded array")
    rows = [_one_plan(p, materials, parents, set(actions),
                      rationale_policy=rationale_policy) for p in plans]
    seen = set()
    for row in rows:
        plan_id = row["plan_id"]
        if plan_id in seen:
            row["status"] = "reject"
            row["issues"] = sorted(set([*row["issues"], "duplicate_plan_id"]))
        seen.add(plan_id)
    counts = {key: sum(row["status"] == key for row in rows)
              for key in ("pass", "reject", "review")}
    return {
        "schema": SCHEMA, "input_sha256": stable_digest(document),
        "catalog_sha256": stable_digest(catalogs),
        "rationale_policy": rationale_policy,
        "counts": {**counts, "total": len(rows)}, "plans": rows,
        "limits": {
            "rationale": "narrow, explicit material-selection claims only; not semantic proof",
            "structure": "syntax-only; not math equivalence, benefit or correctness",
            "stage": "S2 only; independent scoring and reporting untouched",
        },
    }


def require_execution_ready(document: Mapping[str, Any],
                            *, rationale_policy: str = "warn") -> dict[str, Any]:
    """Opt-in execution guard; never silently repair or resample plans."""
    audit = audit_plan_batch(document, rationale_policy=rationale_policy)
    if audit["counts"]["reject"] or audit["counts"]["review"]:
        raise PlanContractError(
            "S2 execution blocked: "
            f"{audit['counts']['reject']} rejected, {audit['counts']['review']} need review")
    return audit


__all__ = [
    "SCHEMA", "INPUT_SCHEMA", "PlanContractError", "stable_digest",
    "audit_plan_batch", "require_execution_ready",
]
