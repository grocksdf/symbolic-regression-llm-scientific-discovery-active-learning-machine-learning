"""S2 explicit target-subtree contract, opt-in and provider-free (v2).

Preflight: freeze parent/material selections + an exact intended target subtree.
Handoff: deliver those structured fields to the executor, not only the rationale.
Postflight: inspect the ACTUAL executed expression at a declared result AST path.

This is deliberately syntactic AST auditing, NOT a symbolic-equivalence proof.
Unknown/open-ended targets remain UNVERIFIED rather than being falsely rejected.
No eval(), imports, provider calls, truth labels, Bank changes, or reporting data.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from typing import Any, Mapping

SCHEMA = "s2-explicit-target-contract-v2"
_ALLOWED_FUNCS = frozenset({"sqrt", "cbrt", "log", "exp", "sin", "cos", "tan", "tanh", "abs", "sign", "sinh", "cosh"})
_BINARY = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_UNARY = (ast.UAdd, ast.USub)
_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_]*\Z")


class TargetContractError(ValueError):
    pass


def _digest(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _parse(expression: str) -> ast.expr:
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 4096:
        raise TargetContractError("invalid symbolic expression")
    expr = expression.strip().replace("^", "**")
    try:
        parsed = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise TargetContractError("symbolic expression syntax invalid") from exc
    nodes = list(ast.walk(parsed))
    if len(nodes) > 512:
        raise TargetContractError("symbolic AST too large")

    def check(node: ast.AST) -> None:
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float) or not math.isfinite(node.value):
                raise TargetContractError("non-numeric/nonfinite literal")
        elif isinstance(node, ast.Name):
            if not _NAME.fullmatch(node.id) or "__" in node.id:
                raise TargetContractError("unsafe variable name")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, _BINARY):
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, _UNARY):
            check(node.operand)
        elif isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS
                    or node.keywords or len(node.args) != 1):
                raise TargetContractError("unregistered symbolic function")
            check(node.args[0])
        else:
            raise TargetContractError(f"unsupported symbolic AST node: {type(node).__name__}")

    check(parsed.body)
    return parsed.body


def _ast_id(node: ast.AST) -> str:
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def expression_hash(expression: str) -> str:
    """Stable syntactic parent identity; not mathematical equivalence."""
    return hashlib.sha256(_ast_id(_parse(expression)).encode("utf-8")).hexdigest()


def _path(path: Any, *, label: str, allow_none: bool) -> tuple[int, ...] | None:
    if path is None and allow_none:
        return None
    if (not isinstance(path, (list, tuple)) or len(path) > 64 or
            any(type(i) is not int or i < 0 for i in path)):
        raise TargetContractError(f"{label} must be a bounded list of nonnegative indices")
    return tuple(path)


def _children(node: ast.expr) -> tuple[ast.expr, ...]:
    """Path contract: operands only; operators and function names are NOT counted."""
    if isinstance(node, ast.BinOp):
        return node.left, node.right
    if isinstance(node, ast.UnaryOp):
        return (node.operand,)
    if isinstance(node, ast.Call):
        return tuple(node.args)
    return ()


def _at(node: ast.expr, path: tuple[int, ...]) -> ast.expr:
    for i in path:
        children = _children(node)
        if i >= len(children):
            raise TargetContractError("declared subtree path is absent from actual expression")
        node = children[i]
    return node


def _catalog(catalog: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(catalog, Mapping) or len(catalog) > 4096:
        raise TargetContractError("material catalog must be a bounded mapping")
    normalized = {}
    for key, value in catalog.items():
        if not isinstance(key, str) or not key.strip() or len(key) > 128:
            raise TargetContractError("invalid material ID")
        _parse(value)
        normalized[key] = value
    return normalized


def preflight(plan: Mapping[str, Any], *, parent_expression: str,
              material_catalog: Mapping[str, str],
              allowed_actions: tuple[str, ...]) -> dict[str, Any]:
    """Reject inaccurate contracts BEFORE dispatch, without editing the plan.

    `site_path` is in the PARENT AST. `result_path` is in the FINAL AST;
    they are not interchangeable. For an explicit target, `result_path`
    identifies exactly the occurrence the executor promises to realize.
    """
    if not isinstance(plan, Mapping):
        raise TargetContractError("plan must be a mapping")
    expected_fields = {"plan_id", "parent_hash", "action", "site_path",
                       "material_id", "target_status", "target_subtree", "result_path"}
    if set(plan) != expected_fields:
        raise TargetContractError(f"plan fields differ from required v2 contract: {sorted(expected_fields - set(plan))}")
    parent = _parse(parent_expression)
    materials = _catalog(material_catalog)
    if not isinstance(allowed_actions, (tuple, list)) or not allowed_actions:
        raise TargetContractError("frozen allowed action list required")
    if not isinstance(plan["plan_id"], str) or not plan["plan_id"].strip():
        raise TargetContractError("plan_id required")
    if not isinstance(plan["parent_hash"], str) or plan["parent_hash"] != expression_hash(parent_expression):
        raise TargetContractError("parent_hash does not match frozen parent")
    if plan["action"] not in allowed_actions:
        raise TargetContractError("action not in frozen registry")
    site = _path(plan["site_path"], label="site_path", allow_none=True)
    if site is not None:
        _at(parent, site)
    if plan["action"] != "new_skeleton" and site is None:
        raise TargetContractError("existing-parent edit requires a parent site_path")
    material_id = plan["material_id"]
    if material_id is not None and material_id not in materials:
        raise TargetContractError("unknown or non-frozen material ID")
    status = plan["target_status"]
    if status not in ("explicit", "unspecified"):
        raise TargetContractError("target_status must be explicit or unspecified")
    result_path = _path(plan["result_path"], label="result_path", allow_none=True)
    if status == "explicit":
        if result_path is None:
            raise TargetContractError("explicit target requires result_path")
        _parse(plan["target_subtree"])
    elif plan["target_subtree"] is not None or result_path is not None:
        raise TargetContractError("unspecified target cannot claim a subtree or result path")
    payload = {
        "schema": SCHEMA,
        "plan_id": plan["plan_id"],
        "parent_expression": parent_expression,
        "parent_hash": plan["parent_hash"],
        "action": plan["action"],
        "site_path": None if site is None else list(site),
        "material_id": material_id,
        "material_expression": None if material_id is None else materials[material_id],
        "target_status": status,
        "target_subtree": plan["target_subtree"],
        "result_path": None if result_path is None else list(result_path),
        "path_semantics": "indices among expression operands; BinaryOp left=0, right=1; Call argument=0",
        "instruction": ("Execute the specified edit, preserve target_subtree and result_path. "
                        "Do not infer a different material from rationale. "
                        "If target unspecified, preserve open-ended generation."),
    }
    payload["request_identity"] = _digest(payload)
    return payload


def verify_execution(request: Mapping[str, Any], executed_expression: str, *,
                     observed_material_id: str | None = None) -> dict[str, Any]:
    """Deterministic postflight verification of ACTUAL final formula AST.

    A mismatch is an execution CONTRACT mismatch, not a proof that the
    model's scientific hypothesis was wrong. Semantically equivalent rewrites
    may fail exact matching and require separate human/equivalence review.
    """
    if not isinstance(request, Mapping) or request.get("schema") != SCHEMA:
        raise TargetContractError("invalid execution request schema")
    identity = request.get("request_identity")
    if identity != _digest({k: v for k, v in request.items() if k != "request_identity"}):
        raise TargetContractError("execution request was modified")
    actual = _parse(executed_expression)
    material_check = ("unverified" if observed_material_id is None else
                      "matched" if observed_material_id == request.get("material_id") else
                      "mismatch")
    result = {"schema": "s2-target-execution-verdict-v2", "plan_id": request["plan_id"],
              "material_id_check": material_check,
              "request_identity": identity, "executed_expression_hash": expression_hash(executed_expression),
              "target_status": request["target_status"], "math_equivalence_proven": False}
    if material_check == "mismatch":
        return {**result, "status": "mismatch", "target_matched": False,
                "reason": "observed material ID differs from frozen selected material ID"}
    if request["target_status"] == "unspecified":
        return {**result, "status": "unverified_open_target", "target_matched": None,
                "reason": "the plan did not specify an exact target subtree"}
    try:
        observed = _at(actual, _path(request["result_path"], label="result_path", allow_none=False))
    except TargetContractError as exc:
        return {**result, "status": "mismatch", "target_matched": False,
                "reason": str(exc)}
    expected = _parse(request["target_subtree"])
    exact = _ast_id(observed) == _ast_id(expected)
    return {**result, "status": "matched_exact_syntax" if exact else "mismatch",
            "target_matched": exact,
            "observed_subtree_ast": _ast_id(observed),
            "expected_subtree_ast": _ast_id(expected),
            "reason": ("exact AST at declared final result_path" if exact else
                       "actual subtree differs at declared result_path; review possible equivalent rewrites")}


def enforce_postflight(verdict: Mapping[str, Any]) -> None:
    """Opt-in strict gate; callers decide whether to block on an unknown target."""
    if verdict.get("status") == "mismatch":
        raise TargetContractError("S2 executed formula mismatches explicit target subtree")


__all__ = ["SCHEMA", "TargetContractError", "expression_hash", "preflight",
           "verify_execution", "enforce_postflight"]
