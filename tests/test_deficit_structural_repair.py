"""Real local chain, fake provider, synthetic data: correctness only."""
from dataclasses import replace
import json
import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from scripts.deficit_structural_repair import run_repair_loop, RepairLoopConfig, ROLES


class Provider:
    def __init__(self, *, empty=False, broken=False):
        self.requests = []
        self.empty, self.broken = empty, broken

    def complete_json(self, *, system_message, payload):
        self.requests.append(payload)
        if self.broken:
            raise ConnectionError("synthetic provider failure")
        if payload["stage"] == "propose":
            raw = {"plans": [] if self.empty else [
                {"parent_index": 0, "site_path": [], "materials": [], "operation": op,
                 "rationale": "synthetic correctness repair"} for op in ("replace", "new_skeleton")]}
        else:
            raw = {"plan_id": payload["plan_id"], "replacement": "x0**2"}
        return raw, {"provider_outcomes": [{"provider_http_status": 200,
                        "provider_prompt_tokens": 10, "provider_completion_tokens": 5}]}


def fixture(cycles=2):
    def data(offset, role=DataRole.VALIDATION, shift=0):
        x = np.linspace(.1, 2, 40)[:, None]+offset
        return RoleDataset(role, x, 3*x[:, 0]**2+.1*np.sin(15*x[:, 0])+shift)
    fit = data(0, DataRole.DEVELOPMENT)
    ids = {"fit": tuple(f"fit:{i}" for i in range(40)),
           "reporting": tuple(f"report:{i}" for i in range(40))}
    shards = {}
    for r, role in enumerate(ROLES):
        ids[role] = [tuple(f"{role}:{c}:{i}" for i in range(40)) for c in range(cycles)]
        for c in range(cycles):
            shards[c, role] = data(.001*(1+r*cycles+c))
    return fit, ids, shards, data


def run(path, *, config=RepairLoopConfig(plans_per_cycle=2), provider=None, report_shift=0):
    fit, ids, shards, data = fixture(config.cycles)
    runtime = provider or Provider()
    opened = []
    def read(cycle, role):
        if role in ("calibration", "admission"):
            assert (path/f"cycle_{cycle:02d}"/"GENERATION_FROZEN.json").exists()
        if role == "admission":
            assert (path/f"cycle_{cycle:02d}"/"CALIBRATION_FROZEN.json").exists()
        opened.append((cycle, role))
        return ids[role][cycle], shards[cycle, role]
    def reporting():
        assert (path/"FINAL_BANK_FROZEN.json").exists()
        opened.append("reporting")
        return ids["reporting"], data(.1, shift=report_shift)
    result = run_repair_loop(E0=[{"expression": "x0"}], fit=fit, fit_ids=ids["fit"], row_ids=ids,
        read_cycle=read, read_reporting=reporting, runtime=runtime, output_root=path, config=config)
    return result, runtime, opened


def test_production_chain_reaches_updated_bank_and_next_diagnostic(tmp_path):
    path = tmp_path/"chain"
    result, runtime, opened = run(path)
    assert result["protocol_complete"] and result["compute"]["logical_calls"] == 6
    assert result["compute"]["admitted_cycles"] >= 1
    deployed = json.loads((path/"cycle_00"/"DEPLOYED_BANK.json").read_bytes())
    context = json.loads((path/"cycle_01"/"CONTEXT_FROZEN.json").read_bytes())
    assert context["context_bank_identity"] == deployed["law"]["identity"]
    assert context["context"]["previous_search_outcomes"]
    assert opened[-1] == "reporting"
    assert not result["efficacy_demonstrated"]
    for p in runtime.requests:
        assert p["context"]["diagnostic_targets"]["structural_deficiency_proven"] is False
        assert "admission" not in p["context"] and "reporting" not in p["context"]
        assert "diagnostic_row_ids" not in p["context"]["diagnostic_targets"]


def test_reporting_does_not_affect_any_generation_selection_or_bank(tmp_path):
    run(tmp_path/"one")
    run(tmp_path/"two", report_shift=10)
    for name in ("FINAL_BANK_FROZEN.json", "cycle_01/CONTEXT_FROZEN.json", "cycle_00/GENERATION_FROZEN.json"):
        assert (tmp_path/"one"/name).read_bytes() == (tmp_path/"two"/name).read_bytes()


@pytest.mark.parametrize("mode", ["blind", "local"])
def test_context_comparators_do_not_receive_deficit_fields(tmp_path, mode):
    _, runtime, _ = run(tmp_path/mode, config=RepairLoopConfig(plans_per_cycle=2, context_mode=mode))
    for p in runtime.requests:
        assert "diagnostic_targets" not in p["context"]
        assert bool(p["context"]["regions"]) == (mode == "local")


def test_feedback_off_has_fixed_generation_bank_and_no_search_history(tmp_path):
    result, runtime, _ = run(tmp_path/"static", config=RepairLoopConfig(plans_per_cycle=2, feedback=False))
    for p in runtime.requests:
        assert p["context"]["bank_identity"] == result["initial_bank_identity"]
        assert not p["context"]["previous_search_outcomes"]


def test_empty_proposals_are_retained_without_refill_or_extra_provider_calls(tmp_path):
    result, runtime, _ = run(tmp_path/"empty", provider=Provider(empty=True))
    assert len(runtime.requests) == 2 and result["compute"]["materialized"] == 0
    assert result["initial_bank_identity"] == result["final_bank_identity"]
    assert result["reporting_log_score_gain"] == 0


def test_provider_failure_stops_before_independent_reads(tmp_path):
    with pytest.raises(ConnectionError):
        run(tmp_path/"failed", provider=Provider(broken=True))
    assert (tmp_path/"failed"/"FAILURE.json").exists()
    assert not (tmp_path/"failed"/"cycle_00"/"GENERATION_FROZEN.json").exists()
    assert not (tmp_path/"failed"/"FINAL_BANK_FROZEN.json").exists()


def test_cross_cycle_role_overlap_rejected_before_provider(tmp_path):
    fit, ids, _, _ = fixture()
    ids["admission"][1] = ids["diagnosis"][0]
    provider = Provider()
    with pytest.raises(ValueError, match="overlap"):
        run_repair_loop(E0=[{"expression": "x0"}], fit=fit, fit_ids=ids["fit"], row_ids=ids,
            read_cycle=lambda *a: pytest.fail("read"), read_reporting=lambda: pytest.fail("read"),
            runtime=provider, output_root=tmp_path/"bad")
    assert not provider.requests


def test_actual_deferred_chain_never_opens_reporting_until_finalize(tmp_path):
    fit, ids, shards, data = fixture()
    reads=[]
    def reporting():
        reads.append('report')
        return ids['reporting'],data(.1)
    pending=run_repair_loop(E0=[{'expression':'x0'}],fit=fit,fit_ids=ids['fit'],row_ids=ids,
        read_cycle=lambda c,r:(ids[r][c],shards[c,r]),read_reporting=reporting,
        runtime=Provider(),output_root=tmp_path/'deferred',
        config=RepairLoopConfig(plans_per_cycle=2),defer_reporting=True)
    assert not reads and (tmp_path/'deferred'/'FINAL_BANK_FROZEN.json').exists()
    assert not (tmp_path/'deferred'/'RESULT.json').exists()
    result=pending.finalize()
    assert reads==['report'] and result['protocol_complete']
    with pytest.raises(ValueError,match='consumed'):pending.finalize()


def test_optin_target_selection_flows_through_full_loop_without_budget_expansion(tmp_path):
    class TargetProvider(Provider):
        def complete_json(self,**kwargs):
            raw,cost=super().complete_json(**kwargs)
            if kwargs['payload']['stage']=='propose':
                choices=kwargs['payload']['target_probe_choices']
                for p in raw['plans']:p['target_probe']=choices[0] if choices else None
            return raw,cost
    result,runtime,_=run(tmp_path/'target',provider=TargetProvider(),
        config=RepairLoopConfig(plans_per_cycle=2,bind_diagnostic_targets=True))
    assert result['protocol_complete'] and result['compute']['logical_calls']==6
    assert all('target_binding' in e and 'target_alignment' in e for e in result['events'])
    assert all(not e['target_alignment']['admission_authority'] for e in result['events'])


def test_evidence_tracking_records_full_loop_without_rejecting_exploration(tmp_path):
    class EvidenceProvider(Provider):
        def complete_json(self,**kwargs):
            raw,cost=super().complete_json(**kwargs)
            if kwargs['payload']['stage']=='propose':
                assert 'target_probe_choices' not in kwargs['payload']
                for row in raw['plans']:
                    row.update(diagnostic_claim='exploratory',evidence_ids=[])
            return raw,cost
    result,_,_=run(tmp_path/'evidence',provider=EvidenceProvider(),
        config=RepairLoopConfig(plans_per_cycle=2,track_diagnostic_evidence=True))
    assert result['protocol_complete'] and result['compute']['logical_calls']==6
    assert all(e['diagnostic_evidence']['status']=='declared_exploration' for e in result['events'])
