"""Synthetic protocol checks; no scientific data or external provider calls."""
import copy
import json

import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support
from scripts import deficit_repair_protocol as repair
from scripts import structured_edit_protocol as edits
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND, local_context
from scripts.predictive_deficit_diagnostics import build_deficit_context
from scripts.s2_diagnostic_context_pair import build_context_pair


def test_diagnostic_pair_changes_only_diagnostic_payload():
    x = np.linspace(-2., 2., 40)[:, None]
    fit = RoleDataset(DataRole.DEVELOPMENT, x, x[:, 0]**2)
    diagnosis = RoleDataset(DataRole.VALIDATION, x+.01, (x[:, 0]+.01)**2)
    fit_ids = tuple(f'fit:{i}' for i in range(len(x)))
    diagnosis_ids = tuple(f'diag:{i}' for i in range(len(x)))
    bank = Law([{'expression':'x0'}], fit, fit_ids, backend=REFERENCE_BACKEND)
    pair = build_context_pair(bank, fit, fit_ids, diagnosis, diagnosis_ids)
    local, current = pair['local'], pair['bank']
    common = lambda ctx: {k:v for k,v in ctx.items() if k not in ('diagnostic_targets','identity')}
    assert common(local) == common(current)
    assert local['diagnostic_targets'] == {'regions':local_context(bank, diagnosis, diagnosis_ids)['regions']}
    assert local['training_examples'] == local_context(bank, fit, fit_ids)['training_examples']
    assert current['diagnostic_targets']['structural_deficiency_proven'] is False
    assert current['diagnostic_targets']['hard_generation_gate'] is False


def identified(value):
    value = {k: v for k, v in value.items() if k != "identity"}
    return {**value, "identity": digest(value)}


def fixture():
    x = np.linspace(-2, 2, 40)[:, None]
    fit = RoleDataset(DataRole.DEVELOPMENT, x, x[:, 0] ** 2 + .1 * np.sin(7 * x[:, 0]))
    dx = x + .003
    diagnosis = RoleDataset(DataRole.VALIDATION, dx, dx[:, 0] ** 2 + .1 * np.sin(7 * dx[:, 0]))
    ids = tuple(f"f:{i}" for i in range(len(x)))
    dids = tuple(f"d:{i}" for i in range(len(dx)))
    law = Law([{"expression": "x0"}], fit, ids, backend=REFERENCE_BACKEND)
    fitting = local_context(law, fit, ids)
    diagnostic = build_deficit_context(law, diagnosis, dids, fit=fit, fit_ids=ids)
    catalog = edits.build_catalog(law.rows, 1, law.identity, 0)
    return catalog, fitting, diagnostic


class Provider:
    def __init__(self, replacement="x0**2", operations=("replace", "new_skeleton")):
        self.calls = []
        self.replacement = replacement
        self.operations = operations

    def complete_json(self, *, system_message, payload):
        self.calls.append(copy.deepcopy(payload))
        if payload["stage"] == "propose":
            result = {"plans": [{"parent_index": 0, "site_path": [], "materials": [],
                                  "operation": op, "rationale": "synthetic repair plan"}
                                 for op in self.operations]}
        else:
            result = {"plan_id": payload["plan_id"], "replacement": self.replacement}
        return result, {"provider_outcomes": [{"provider_http_status": 200,
                                              "provider_prompt_tokens": 10,
                                              "provider_completion_tokens": 8}]}


def test_provider_receives_defect_summaries_and_action_contract_without_raw_diagnostic_rows(tmp_path):
    catalog, fitting, diagnostic = fixture()
    context = repair.build_repair_context(fitting, diagnostic)
    provider = Provider()
    plans, audit = repair.propose_repairs(provider, catalog, context, tmp_path / "p", 2)
    candidates = []
    for i, plan in enumerate(plans):
        candidate, execution = repair.execute_repair(provider, plan, catalog, context,
            tmp_path / f"e{i}", [p.identity for p in plans])
        assert execution["candidate_identity"] == digest(candidate)
        assert execution["materialized_edit_identity"] != execution["candidate_identity"]
        assert execution["independent_admission_performed"] is False
        assert candidate["plan_id"] == plan.identity
        candidates.append(candidate)
    assert len(provider.calls) == 3
    assert [c["search_action"] for c in candidates] == ["parent_structural_repair", "full_new_expert"]
    assert catalog["parents"][0]["expression"] == "x0"
    for request in provider.calls:
        targets = request["context"]["diagnostic_targets"]
        assert targets["diagnostic_identity"] == diagnostic["identity"]
        assert targets["classification"] == diagnostic["classification"]
        assert targets["structural_deficiency_proven"] is False
        assert targets["hard_generation_gate"] is False
        assert targets["diagnostic_rows_commitment"]["count"] == 40
        assert "diagnostic_row_ids" not in targets
        assert "fit_row_ids" not in request["context"]
        assert request["context"]["repair_contract"] == repair.repair_contract()
        assert "inner_constants" in request["fitting_contract"]
    assert set(audit["plan_search_actions"]) == {p.identity for p in plans}
    assert json.loads((tmp_path / "e0" / "REPAIR_EXECUTION.json").read_bytes())["candidate"] == candidates[0]


@pytest.mark.parametrize("extra", ["reporting_scores", "admission", "unrelated"])
def test_unexpected_diagnostic_or_independent_fields_are_rejected(extra):
    _, fitting, diagnostic = fixture()
    diagnostic = identified({**diagnostic, extra: [1, 2]})
    with pytest.raises(ValueError, match="unexpected"):
        repair.build_repair_context(fitting, diagnostic)


def test_nested_independent_results_rejected_even_with_recomputed_identity():
    _, fitting, diagnostic = fixture()
    diagnostic["global_evidence"]["reporting_scores"] = [100]
    with pytest.raises(ValueError, match="independent outcome"):
        repair.build_repair_context(fitting, identified(diagnostic))


def test_crossed_bank_and_overlapping_diagnostic_roles_rejected():
    _, fitting, diagnostic = fixture()
    with pytest.raises(ValueError, match="identity mismatch"):
        repair.build_repair_context(fitting, {**diagnostic, "classification": "other"})
    with pytest.raises(ValueError, match="Bank mismatch"):
        repair.build_repair_context(fitting, identified({**diagnostic, "bank_identity": "other"}))
    with pytest.raises(ValueError, match="disjoint"):
        repair.build_repair_context(fitting, identified({**diagnostic, "diagnostic_row_ids": fitting["fit_row_ids"]}))


def test_history_is_bounded_by_recency_not_gain_and_keeps_old_bank_identity():
    _, fitting, diagnostic = fixture()
    events = [{"cycle": i, "bank_identity": "prior", "plan_id": f"p{i}", "expression": "x0**2",
               "status": "scored", "fold_gains": [1 - i, 1 - i]} for i in range(3)]
    with pytest.raises(ValueError, match="search-only"):
        repair.build_repair_context(fitting, diagnostic, history=events)
    context = repair.build_repair_context(fitting, diagnostic, history=events, max_history=2,
                                         authorized_history_bank_ids=("prior",))
    assert [e["plan_id"] for e in context["previous_search_outcomes"]] == ["p1", "p2"]
    assert context["previous_search_outcomes"][1]["fold_gains"] == [-1, -1]
    assert context["search_history_commitment"]["total_count"] == 3
    bad = [{**events[0], "admitted": True}]
    with pytest.raises(ValueError, match="search-only"):
        repair.build_repair_context(fitting, diagnostic, history=bad, authorized_history_bank_ids=("prior",))


def test_candidate_outer_amplitude_is_still_refitted_and_duplicate_addition_is_rejected(tmp_path):
    catalog, fitting, diagnostic = fixture()
    context = repair.build_repair_context(fitting, diagnostic)
    provider = Provider("2*x0", operations=("replace",))
    plans, _ = repair.propose_repairs(provider, catalog, context, tmp_path / "p1", 1)
    candidate, _ = repair.execute_repair(provider, plans[0], catalog, context, tmp_path / "e1", [plans[0].identity])
    assert compile_fixed_formula_support(candidate["expression"], 1) == compile_fixed_formula_support("x0", 1)
    provider = Provider("x0", operations=("add",))
    plans, _ = repair.propose_repairs(provider, catalog, context, tmp_path / "p2", 1)
    candidate, audit = repair.execute_repair(provider, plans[0], catalog, context, tmp_path / "e2", [plans[0].identity])
    assert candidate is None and "duplicate or cancelling" in audit["reason"]
    assert len(provider.calls) == 2


def test_stale_selection_and_dangerous_formula_cannot_edit_parent_or_retry(tmp_path):
    catalog, fitting, diagnostic = fixture()
    context = repair.build_repair_context(fitting, diagnostic)
    provider = Provider("__import__('os').system('echo unsafe')", operations=("replace",))
    plans, _ = repair.propose_repairs(provider, catalog, context, tmp_path / "p", 1)
    with pytest.raises(ValueError, match="frozen selected"):
        repair.execute_repair(provider, plans[0], catalog, context, tmp_path / "bad", ["wrong"])
    assert len(provider.calls) == 1
    candidate, audit = repair.execute_repair(provider, plans[0], catalog, context, tmp_path / "e", [plans[0].identity])
    assert candidate is None and audit["deployed_parent_mutated"] is False
    assert len(provider.calls) == 2
    assert catalog["parents"][0]["expression"] == "x0"


def test_recomputed_context_with_independent_outcome_is_rejected_before_provider(tmp_path):
    catalog, fitting, diagnostic = fixture()
    context = repair.build_repair_context(fitting, diagnostic)
    context = identified({**context, "reporting_scores": [1]})
    provider = Provider()
    with pytest.raises(ValueError, match="bound repair"):
        repair.propose_repairs(provider, catalog, context, tmp_path / "p", 2)
    assert not provider.calls


def test_target_binding_is_frozen_before_execution_and_alignment_is_audit_only(tmp_path):
    from scripts.diagnostic_edit_alignment import bind_target
    catalog,fitting,diagnostic=fixture()
    diagnostic['probe_evidence']=[{'probe':'x0^2','advisory_location_signal':True}]
    diagnostic=identified(diagnostic)
    context=repair.build_repair_context(fitting,diagnostic)
    provider=Provider('sin(x0)',operations=('replace',))
    plans,_=repair.propose_repairs(provider,catalog,context,tmp_path/'p',1)
    binding=bind_target(plans[0],diagnostic,'x0^2')
    candidate,audit=repair.execute_repair(provider,plans[0],catalog,context,tmp_path/'e',
        [plans[0].identity],target_binding=binding,diagnostic=diagnostic)
    assert candidate is not None
    assert audit['target_alignment']['status']=='no_exact_witness_unresolved'
    assert (tmp_path/'e_TARGET_BINDING_FROZEN.json').exists()
    assert len(provider.calls)==2


def test_model_selects_target_and_binding_is_forwarded_without_extra_call(tmp_path):
    catalog,fitting,diagnostic=fixture()
    diagnostic['probe_evidence']=[{'probe':'x0^2','advisory_location_signal':True}]
    diagnostic=identified(diagnostic);context=repair.build_repair_context(fitting,diagnostic)
    class TargetProvider(Provider):
        def complete_json(self,**kwargs):
            raw,cost=super().complete_json(**kwargs)
            if kwargs['payload']['stage']=='propose':
                assert kwargs['payload']['target_probe_choices']==['x0^2']
                for row in raw['plans']:row['target_probe']='x0^2'
            return raw,cost
    provider=TargetProvider(operations=('replace',))
    plans,audit=repair.propose_repairs(provider,catalog,context,tmp_path/'p',1,diagnostic=diagnostic)
    from scripts.diagnostic_edit_alignment import TargetBinding
    binding=TargetBinding(**audit['target_bindings'][plans[0].identity])
    candidate,execution=repair.execute_repair(provider,plans[0],catalog,context,tmp_path/'e',
        [plans[0].identity],target_binding=binding,diagnostic=diagnostic)
    assert execution['target_alignment']['status']=='introduced_exact_monomial_witness'
    assert provider.calls[-1]['frozen_diagnostic_target']['probe']=='x0^2'
    assert (tmp_path/'p'/'TARGET_BINDINGS_FROZEN.json').exists()
    assert len(provider.calls)==2


def test_evidence_only_tracking_preserves_unverified_exploration(tmp_path):
    catalog,fitting,diagnostic=fixture();context=repair.build_repair_context(fitting,diagnostic)
    class EvidenceProvider(Provider):
        def complete_json(self,**kwargs):
            raw,cost=super().complete_json(**kwargs)
            if kwargs['payload']['stage']=='propose':
                assert 'diagnostic_evidence_catalog' in kwargs['payload']
                assert 'target_probe_choices' not in kwargs['payload']
                for r in raw['plans']:
                    r.update(diagnostic_claim='interaction_pattern',evidence_ids=['region:0'])
            return raw,cost
    provider=EvidenceProvider(operations=('replace',))
    plans,audit=repair.propose_repairs(provider,catalog,context,tmp_path/'p',1,
        diagnostic=diagnostic,evidence_tracking=True,bind_targets=False)
    assert len(plans)==1
    assert audit['plan_evidence'][plans[0].identity]['status']=='evidence_type_mismatch'
    assert 'target_bindings' not in audit and len(provider.calls)==1
