"""The proposal and execution boundary with a synthetic in-process provider."""
import json

import pytest

from scripts import deficit_repair_protocol as repair
from scripts import s2_plan_contract as contract
from scripts import structured_edit_protocol as edits
from test_deficit_repair_protocol import fixture, Provider


class EchoProvider(Provider):
    def complete_json(self, *, system_message, payload):
        result, telemetry = super().complete_json(system_message=system_message, payload=payload)
        if payload['stage'] == 'propose':
            alias = next(key for key, node in payload['catalog']['nodes'].items() if node == ['var', 'x0'])
            for row, expr in zip(result['plans'], ('x1', 'x0')):
                row.update(materials=[alias], material_expressions=[expr],
                           rationale='Privately claimed y-coordinate rationale.')
        return result, telemetry


@pytest.mark.parametrize('target,replacement,status', [
    ('sin(x0)', 'sin(x0)', 'matched_exact_syntax'),
    ('sin(x0)', 'cos(x0)', 'mismatch'),
    (None, 'cos(x0)', 'unverified_open_target'),
])
def test_target_subtree_reaches_execution_and_checks_materialized_formula(tmp_path, target, replacement, status):
    class TargetProvider(Provider):
        def complete_json(self, *, system_message, payload):
            result, telemetry = super().complete_json(system_message=system_message, payload=payload)
            if payload['stage'] == 'propose':
                assert payload['require_target_subtree']
                for row in result['plans']:
                    row['target_subtree'] = target
            return result, telemetry

    catalog, fit, diagnostic = fixture()
    context = repair.build_repair_context(fit, diagnostic)
    provider = TargetProvider(replacement=replacement)
    plans, proposal = edits.propose(provider, catalog, context, tmp_path/'propose', 2,
                                  require_target_subtree=True)
    plan = plans[1]
    commitment = proposal['subtree_contracts'][plan.identity]
    candidate, audit = edits.execute(provider, plan, catalog, context, tmp_path/'execute',
                                     [plan.identity], subtree_contract=commitment)
    assert provider.calls[-1]['target_subtree_contract'] == commitment
    assert audit['subtree_verdict']['status'] == status
    assert (candidate is None) == (status == 'mismatch')


def test_decline_before_api_and_sanitize_verified_execution(tmp_path):
    catalog, fit, diagnostic = fixture()
    context = repair.build_repair_context(fit, diagnostic)
    provider = EchoProvider(replacement='sin(m0)')
    plans, audit = repair.propose_repairs(provider, catalog, context, tmp_path/'plans', 2,
                                          plan_contract=contract.SCHEMA)
    records = audit['material_contracts']
    selected = [p.identity for p in plans]
    assert len(selected) == 2
    assert [records[k]['status'] for k in selected] == ['mismatch', 'verified']
    assert provider.calls[0]['plan_contract'] == contract.SCHEMA
    raw = json.loads((tmp_path/'plans'/'RESPONSE.json').read_bytes())
    assert raw['raw']['plans'][0]['material_expressions'] == ['x1']
    assert 'Privately claimed' in raw['raw']['plans'][1]['rationale']
    assert json.loads((tmp_path/'plans'/'PLANS_FROZEN.json').read_bytes())['audit']['material_contracts'] == records

    candidate, rejected = repair.execute_repair(provider, plans[0], catalog, context,
        tmp_path/'rejected', selected, material_contract=records[selected[0]])
    assert candidate is None and rejected['status'] == 'material_contract_rejected'
    assert rejected['provider_attempts'] == 0 and len(provider.calls) == 1
    assert not (tmp_path/'rejected'/'PROVIDER_REQUEST.json').exists()
    with pytest.raises(ValueError):
        edits.execute(provider, plans[1], catalog, context, tmp_path/'crossed', selected,
                      material_contract=records[selected[0]])
    assert len(provider.calls) == 1
    candidate, audit = repair.execute_repair(provider, plans[1], catalog, context,
        tmp_path/'verified', selected, material_contract=records[selected[1]])
    assert len(provider.calls) == 2 and candidate['expression'] == 'sin(x0)'
    request = provider.calls[-1]
    assert request['materials'] == {'m0':'x0'} and 'rationale' not in request['plan']
    assert 'Privately claimed' not in json.dumps(request)
    assert audit['material_contract_identity'] == records[selected[1]]['identity']


def test_missing_field_and_legacy_are_distinct_modes(tmp_path):
    catalog, fit, diagnostic = fixture()
    context = repair.build_repair_context(fit, diagnostic)
    provider = Provider()
    plans, audit = repair.propose_repairs(provider, catalog, context, tmp_path/'contract', 2,
                                          plan_contract=contract.SCHEMA)
    assert len(plans) == 2 and all(r['status'] == 'missing' for r in audit['material_contracts'].values())
    legacy, legacy_audit = repair.propose_repairs(provider, catalog, context, tmp_path/'legacy', 2)
    assert legacy == plans and 'material_contracts' not in legacy_audit
    assert 'plan_contract' not in provider.calls[-1]
    with pytest.raises(ValueError, match='unknown'):
        repair.propose_repairs(provider, catalog, context, tmp_path/'bad_version', 2,
                               plan_contract='typo')
    assert len(provider.calls) == 2
