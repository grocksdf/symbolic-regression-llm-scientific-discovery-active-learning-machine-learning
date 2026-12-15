"""Advisory defect-to-edit interface over the existing bounded edit protocol.

This adapter has no response readers or admission authority. It preserves the
old parser, compiler, fitting semantics, input limits and provider accounting.
New experts and complete repaired children both enter as *candidate* densities;
a proposed edit never mutates a deployed parent or mixture in place.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict
from pathlib import Path

from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import structured_edit_protocol as edits
from scripts.run_regional_structural_matrix import write

CONTRACT = "deficit-conditioned-structural-repair-context-v1"
ACTION_BY_OPERATION = {
    "new_skeleton": "full_new_expert",
    "replace": "parent_structural_repair",
    "add": "parent_structural_repair",
    "multiply": "parent_structural_repair",
}
_FITTING_FIELDS = {"schema", "bank_identity", "fit_identity", "fit_row_ids",
                   "regions", "training_examples", "signal_interpretation", "identity"}
_HISTORY_FIELDS = {"cycle", "bank_identity", "plan_id", "expression", "status", "fold_gains"}
_HISTORY_STATUSES = {"scored", "invalid", "duplicate", "undefined", "reference_unsupported",
                     "materialization_rejected"}
_DIAGNOSTIC_FIELDS = {"schema", "identity", "bank_identity", "diagnostic_data_identity",
    "diagnostic_row_ids", "fit_identity", "fit_row_identity", "config", "config_identity",
    "diagnostic_count", "global_evidence", "classification", "probe_evidence", "regions",
    "structural_deficiency_proven", "hard_generation_gate", "claim_boundary", "limitations",
    "unresolved_reason", "probe_language", "nuisance_projection"}
_FORBIDDEN_KEYS = {"reporting", "reporting_scores", "admission", "admission_outcome", "admitted",
                   "heldout", "confirmation", "test", "ood", "target", "ground_truth",
                   "responses", "response", "y", "raw_rows", "raw_responses", "array"}


def repair_contract():
    return {
        "schema": CONTRACT,
        "instructions": (
            "Use diagnostic_targets as advisory descriptions of observable predictive defects. "
            "Choose a parent, site, material and operation that could address a stable input-dependent "
            "location pattern. A scale signal alone is not evidence of missing mathematical structure. "
            "When fitting or calibration could explain the signal, acknowledge uncertainty in the rationale. "
            "Never treat a diagnostic classification, score gradient or structural novelty as admission evidence."
        ),
        "search_actions": {
            "full_new_expert": "new_skeleton creates a complete standalone formula at the root; it is a new candidate density, not an additive residual correction to the Bank mean.",
            "parent_structural_repair": "replace/add/multiply edits the selected parent subtree, producing a complete child formula. The deployed parent remains protected and unchanged.",
        },
        "operation_to_action": dict(ACTION_BY_OPERATION),
        "scoring": "Every complete candidate is actually fitted and evaluated against the current Bank on search folds. Search gains are conditional on that Bank and are not additive across candidates.",
        "feedback": "Previous outcomes are search-only evidence tied to their own Bank identities. They are not independent admission or reporting scores and cannot certify a next-cycle gain.",
        "authority": "The LLM proposes structure only. Independent calibration and admission decide deployment; no repair action directly modifies coefficients, predictive scales or weights.",
        "fitting": "Outer additive amplitudes are refitted; nonlinear inner constants remain fixed under the existing fitting contract. Coefficient-only edits do not create structural novelty.",
        "diagnostic_gate": False,
    }


def _identified(value, label):
    if (not isinstance(value, dict) or not isinstance(value.get("identity"), str)
            or value["identity"] != digest({k: v for k, v in value.items() if k != "identity"})):
        raise ValueError(f"{label} identity mismatch")


def _no_response_payload(value):
    """Reject accidental raw/outcome payloads before any provider invocation."""
    if isinstance(value, dict):
        if any(k.lower() in _FORBIDDEN_KEYS for k in value):
            raise ValueError("independent outcome or raw response in diagnostic payload")
        for child in value.values():
            _no_response_payload(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _no_response_payload(child)


def _history(events, allowed_banks, max_history):
    if type(max_history) is not int or max_history < 0:
        raise ValueError("nonnegative frozen history limit required")
    cleaned = []
    for event in events:
        if (not isinstance(event, dict) or set(event) != _HISTORY_FIELDS
                or type(event["cycle"]) is not int or event["cycle"] < 0
                or event["bank_identity"] not in allowed_banks
                or not isinstance(event["plan_id"], str) or not event["plan_id"]
                or event["status"] not in _HISTORY_STATUSES
                or (event["expression"] is not None and
                    (not isinstance(event["expression"], str) or len(event["expression"]) > 4096))):
            raise ValueError("identified search-only feedback required")
        gains = event["fold_gains"]
        if (not isinstance(gains, (tuple, list)) or len(gains) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in gains)):
            raise ValueError("two finite search-fold gains required")
        cleaned.append(copy.deepcopy(event))
    kept = cleaned[-max_history:] if max_history else []
    return kept, {"total_count": len(cleaned), "shown_count": len(kept),
                  "maximum_shown": max_history, "all_search_events_identity": digest(cleaned),
                  "truncation_rule": "most_recent_events_no_outcome_selection"}


def build_repair_context(fitting_context, diagnostic, *, history=(), max_history=8,
                         authorized_history_bank_ids=()):
    """Bind compact diagnostics to a current Bank and a bounded search history.

    ``authorized_history_bank_ids`` must come from the caller's frozen Bank
    chain. An event about a stale Bank remains labelled with that Bank; its
    score is never reinterpreted as the current conditional marginal value.
    The full diagnostic stays in the caller's local audit; only named summary
    fields are presented to the provider, without diagnostic response arrays.
    """
    _identified(fitting_context, "fitting context")
    _identified(diagnostic, "diagnostic")
    if set(fitting_context) != _FITTING_FIELDS or set(diagnostic) - _DIAGNOSTIC_FIELDS:
        raise ValueError("unexpected fitting context fields")
    if (fitting_context["schema"] != "structured-loop-fitting-context-v1"
            or diagnostic.get("schema") != "advisory-mixture-score-deficit-diagnosis-v1"
            or fitting_context["bank_identity"] != diagnostic.get("bank_identity")
            or fitting_context["fit_identity"] != diagnostic.get("fit_identity")
            or diagnostic.get("structural_deficiency_proven") is not False
            or diagnostic.get("hard_generation_gate") is not False):
        raise ValueError("diagnostic/current Bank mismatch")
    fit_ids = tuple(fitting_context["fit_row_ids"])
    diagnostic_ids = tuple(diagnostic.get("diagnostic_row_ids", ()))
    if (not fit_ids or not diagnostic_ids or len(set(fit_ids)) != len(fit_ids)
            or len(set(diagnostic_ids)) != len(diagnostic_ids)
            or set(fit_ids) & set(diagnostic_ids)
            or any(not isinstance(i, str) or not i for i in (*fit_ids, *diagnostic_ids))):
        raise ValueError("disjoint identified fitting/diagnostic rows required")
    if diagnostic.get("fit_row_identity") != digest(fit_ids):
        raise ValueError("diagnostic fitting-row identity mismatch")
    # Never copy arbitrary diagnostic keys or response arrays into a prompt.
    summary_fields = ("classification", "global_evidence", "regions", "probe_evidence", "limitations")
    if any(k not in diagnostic for k in summary_fields):
        raise ValueError("complete diagnostic summaries required")
    summary = {k: copy.deepcopy(diagnostic[k]) for k in summary_fields}
    for key in ("nuisance_projection", "probe_language", "unresolved_reason"):
        if key in diagnostic:
            summary[key] = copy.deepcopy(diagnostic[key])
    _no_response_payload(summary)
    summary.update({"diagnostic_identity": diagnostic["identity"],
                    "diagnostic_config_identity": diagnostic["config_identity"],
                    "structural_deficiency_proven": False, "hard_generation_gate": False,
                    "diagnostic_rows_commitment": {"count": len(diagnostic_ids), "sha256": digest(diagnostic_ids)},
                    "evidence_role": "adaptive_generation_diagnostic_not_independent_validation"})
    banks = tuple(authorized_history_bank_ids) + (fitting_context["bank_identity"],)
    if any(not isinstance(b, str) or not b for b in banks):
        raise ValueError("identified authorized Bank history required")
    previous, history_audit = _history(history, set(banks), max_history)
    result = {k: copy.deepcopy(v) for k, v in fitting_context.items() if k != "identity"}
    result.update(repair_contract=repair_contract(), diagnostic_targets=summary,
                  previous_search_outcomes=previous, search_history_commitment=history_audit,
                  fitting_context_identity=fitting_context["identity"])
    return {**result, "identity": digest(result)}


def _validate(catalog, context):
    edits._check_catalog(catalog)
    _identified(context, "repair context")
    expected = (_FITTING_FIELDS | {"repair_contract", "diagnostic_targets", "previous_search_outcomes",
                                    "search_history_commitment", "fitting_context_identity"})
    if (set(context) != expected or context["repair_contract"] != repair_contract()
            or context["bank_identity"] != catalog["bank_identity"]):
        raise ValueError("bound repair context/catalog required")
    _no_response_payload(context["diagnostic_targets"])
    fitting = {k: context[k] for k in _FITTING_FIELDS if k != "identity"}
    fitting["identity"] = context["fitting_context_identity"]
    _identified(fitting, "source fitting context")
    events = context["previous_search_outcomes"]
    _history(events, {e.get("bank_identity") for e in events}, len(events))


def propose_repairs(runtime, catalog, context, output, count=4, *, diagnostic=None, evidence_tracking=False,
                    bind_targets=True, plan_contract=None, require_site_expression=False):
    _validate(catalog, context)
    kwargs={}
    if plan_contract is not None:
        kwargs['plan_contract'] = plan_contract
    if require_site_expression:
        kwargs['require_site_expression'] = True
    if type(bind_targets) is not bool or type(evidence_tracking) is not bool or (evidence_tracking and diagnostic is None):
        raise ValueError('evidence tracking requires original diagnostic')
    if evidence_tracking:
        from scripts.diagnostic_evidence import evidence_catalog
        kwargs['evidence_catalog']=evidence_catalog(diagnostic)
    if diagnostic is not None:
        _identified(diagnostic,'diagnostic')
        if diagnostic['identity']!=context['diagnostic_targets']['diagnostic_identity']:
            raise ValueError('target diagnostic/context mismatch')
        if bind_targets:
            kwargs['target_probes']=tuple(p['probe'] for p in diagnostic['probe_evidence'] if p['advisory_location_signal'])
    plans, audit = edits.propose(runtime, catalog, context, output, count=count,**kwargs)
    if diagnostic is not None and bind_targets:
        from scripts.diagnostic_edit_alignment import bind_target
        bindings={p.identity:asdict(bind_target(p,diagnostic,audit['plan_targets'][p.identity]))
            if audit['plan_targets'][p.identity] is not None else None for p in plans}
        audit['target_bindings']=bindings
        write(Path(output)/'TARGET_BINDINGS_FROZEN.json',{'bindings':bindings,
            'diagnostic_identity':diagnostic['identity'],'identity':digest(bindings)})
    audit = {**audit, "repair_contract": CONTRACT,
             "diagnostic_identity": context["diagnostic_targets"]["diagnostic_identity"],
             "plan_search_actions": {p.identity: ACTION_BY_OPERATION[p.operation] for p in plans}}
    write(Path(output) / "REPAIR_PROPOSALS.json", audit)
    return plans, audit


def execute_repair(runtime, plan, catalog, context, output, selected_plan_ids,
                   *, target_binding=None, diagnostic=None, material_policy='required', material_contract=None):
    edits._check_material_policy(material_policy)
    _validate(catalog, context)
    if (target_binding is None) != (diagnostic is None):
        raise ValueError('target binding and original diagnostic must be supplied together')
    if target_binding is not None:
        from scripts.diagnostic_edit_alignment import audit_alignment
        if diagnostic['identity']!=context['diagnostic_targets']['diagnostic_identity']:
            raise ValueError('target diagnostic differs from frozen generation context')
        audit_alignment(target_binding,plan,diagnostic,None)
        write(Path(output).parent/(Path(output).name+'_TARGET_BINDING_FROZEN.json'),
              {'binding':asdict(target_binding),'identity':target_binding.identity})
    options = {'execution_target':asdict(target_binding)} if target_binding is not None else {}
    if material_contract is not None:
        options['material_contract'] = material_contract
    if material_policy != 'required': options['material_policy'] = material_policy
    candidate, audit = edits.execute(runtime, plan, catalog, context, output, selected_plan_ids, **options)
    action = ACTION_BY_OPERATION[plan.operation]
    annotation = {"repair_contract": CONTRACT, "search_action": action,
                  "diagnostic_identity": context["diagnostic_targets"]["diagnostic_identity"],
                  "deployed_parent_mutated": False,
                  "candidate_semantics": "complete_fitted_candidate_density"}
    original_identity = audit.get("candidate_identity")
    if candidate is not None:
        candidate = {**candidate, **annotation}
    audit = {**audit, **annotation, "materialized_edit_identity": original_identity,
             "candidate_identity": digest(candidate) if candidate is not None else None}
    if target_binding is not None:
        alignment=audit_alignment(target_binding,plan,diagnostic,candidate)
        write(Path(output)/'TARGET_ALIGNMENT.json',alignment)
        audit['target_alignment']=alignment
    write(Path(output) / "REPAIR_EXECUTION.json", {"candidate": candidate, "audit": audit})
    return candidate, audit
