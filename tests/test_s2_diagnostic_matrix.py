from copy import deepcopy
from collections import deque
import json

import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.discovery.proposal_runtime import (
    ProtocolError, ProviderInfrastructureError, ProviderRoute, ProviderSettings,
)
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts.s2_diagnostic_recovery import DiagnosticRuntime
from scripts.s2_diagnostic_matrix import (
    ARMS, INTERFACE_ARMS, MULTIVIEW_ARMS, R2_ARMS, FACTORIAL_ARMS, ROLES, check_execute_envelopes, interface_preflight,
    prepare_pair, prepare_r2_requests, prepare_factorial_requests, proposal_pair, run_matrix,
)
from scripts.run_s2_diagnostic_matrix import INTERFACE_ALGORITHM
from scripts.structured_edit_protocol import _request
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND


@pytest.mark.parametrize('comparison', ['diagnostic', 'interface', 'multiview', 'multiview_rejected', 'r2', 'factorial'])
def test_one_intervention_and_global_reporting_barrier(tmp_path, comparison, monkeypatch):
    compare_interfaces = comparison == 'interface'
    multiview = comparison.startswith('multiview')
    r2 = comparison == 'r2'
    factorial = comparison == 'factorial'
    reject_after_materialization = comparison == 'multiview_rejected'
    if reject_after_materialization:
        monkeypatch.setattr('scripts.s2_diagnostic_matrix.candidate_domain_status',
                            lambda *args, **kwargs: (False, 'synthetic domain failure'))
    datasets, calls = {}, []
    for j, role in enumerate(ROLES):
        x = (np.linspace(.2, 2, 36) + .003*j)[:, None]
        y = 3*x[:, 0]**2 + .0001*np.sin(17*x[:, 0])
        ids = tuple(f'{role}:{i}' for i in range(len(x)))
        scope = DataRole.DEVELOPMENT if role == 'fit' else DataRole.VALIDATION
        datasets[role] = (ids, RoleDataset(scope, x, y))
    fit_ids, fit = datasets['fit']
    diagnosis = datasets['diagnosis'][1]
    bank = Law([{'expression':'x0', 'source':'engine:test'}], fit, fit_ids, backend=REFERENCE_BACKEND)
    block = {'task':'fixture', 'seed':4401, 'parent':bank.rows[0],
             'data':{r:{'row_ids':list(datasets[r][0])} for r in ROLES}}
    report = {}
    catalog, contexts, requests, block['prompt_preflight'] = prepare_pair(
        block, bank, fit, diagnosis, multiview=multiview, evidence_sink=report)
    arms = MULTIVIEW_ARMS if multiview else INTERFACE_ARMS if compare_interfaces else ARMS
    if factorial:
        arms = FACTORIAL_ARMS
        block['r2_evidence'] = {'bank_id':bank.identity, 'hint':'x0**2'}
        _, proposals, block['factorial_preflight'], _ = prepare_factorial_requests(
            block, bank, fit, diagnosis, catalog, contexts['local'])
    if r2:
        arms = R2_ARMS
        block['r2_evidence'] = {'bank_id':bank.identity, 'hint':'x0**2'}
        _, proposed, block['r2_preflight'] = prepare_r2_requests(
            catalog, contexts['local'], block['r2_evidence'])
        assert proposed['local'] == requests['local']
    if multiview:
        block['all_material_execute_preview_bytes'] = check_execute_envelopes(catalog, contexts, multiview=True)
        historical_requests = prepare_pair(block, bank, fit, diagnosis)[2]
        assert requests['bank'] == historical_requests['bank']
        assert block['prompt_preflight']['r1_evidence_identity'] == report['identity']
        tampered_targets = deepcopy(contexts)
        tampered_targets['r1']['diagnostic_targets']['classification'] = 'swapped'
        with pytest.raises(ValueError, match='outside the diagnostic intervention'):
            proposal_pair(catalog, tampered_targets, multiview=True)
        with pytest.raises(ValueError, match='outside the diagnostic intervention'):
            check_execute_envelopes(catalog, tampered_targets, multiview=True)
    if compare_interfaces:
        block['interface_preflight'] = interface_preflight(catalog, contexts['local'], requests['local'])
        policy = INTERFACE_ALGORITHM
        assert {policy['call_slots_per_arm'][arm]*policy['completion_per_call'][arm] for arm in arms} == {6144}
        mismatched = deepcopy(requests['local'])
        mismatched['payload']['context']['training_examples'][0]['y'] += 1
        with pytest.raises(ValueError, match='paired interface evidence differs'):
            interface_preflight(catalog, contexts['local'], mismatched)
    tampered = deepcopy(contexts)
    tampered['bank']['training_examples'][0]['y'] += 1
    with pytest.raises(ValueError, match='outside the diagnostic intervention'):
        proposal_pair(catalog, tampered, multiview=multiview)

    class Provider:
        def __init__(self, arm):
            self.arm = arm

        def complete_json(self, *, system_message, payload):
            calls.append((self.arm, payload['stage']))
            if factorial:
                proposing = payload['stage'] == 'propose'
                assert ('r1_multiview' in payload['context']) == (proposing and 'r1' in self.arm)
                assert ('r2_evidence' in payload['context']) == (proposing and 'r2' in self.arm)
                if proposing:
                    assert payload['require_target_subtree'] is True
                else:
                    assert payload['plan']['context_identity'] == proposals[self.arm]['payload']['context_identity']
                    assert payload['target_subtree_contract']['target_status'] == 'explicit'
            if r2:
                expected = self.arm == 'local_r2' and payload['stage'] == 'propose'
                assert ('r2_evidence' in payload['context']) == expected
                if payload['stage'] == 'execute':
                    assert payload['context']['identity'] == requests['local']['payload']['context']['identity']
                    if self.arm == 'local_r2':
                        assert payload['plan']['context_identity'] == proposed['local_r2']['payload']['context_identity']
            if multiview:
                assert ('r1_multiview' in payload['context']['diagnostic_targets']) == (self.arm == 'r1')
            if payload['stage'] == 'propose':
                raw = {'plans':[{'parent_index':0, 'site_path':[], 'site_expression':'x0',
                    'materials':[], 'material_expressions':[], 'operation':'replace', 'rationale':'fixture'}]}
                if factorial:
                    raw['plans'][0]['target_subtree'] = 'x0**2' if self.arm == arms[1] else 'x0'
                if compare_interfaces:
                    raw['plans'].append({**raw['plans'][0], 'operation':'new_skeleton'})
            elif payload['stage'] == 'direct_formula':
                raw = {'expression':'x0**2' if payload['slot']==0 else 'x0.invalid'}
            else:
                raw = {'plan_id':payload['plan_id'], 'replacement':'x0**2' if self.arm == arms[1] else 'x0'}
            return raw, {'provider_outcomes':[{'provider_http_status':200, 'provider_prompt_tokens':10,
                                             'provider_completion_tokens':10}]}

    output = tmp_path/'run'

    def assert_frozen():
        snapshot = json.loads((output/'ALL_POOLS_FROZEN.json').read_bytes())
        assert set(snapshot[0]['arms']) == set(arms)

    def read_role(index, role):
        if role == 'reporting':
            assert_frozen()
        return datasets[role]

    def truth(index):
        assert_frozen()
        return {'expression':'3*x0**2', 'input_symbols':['x0']}

    result = run_matrix(blocks=[block], load_bank=lambda _:bank, read_role=read_role, read_truth=truth,
                        runtime_factory=lambda _,arm:Provider(arm), output_root=output, registration={},
                        compare_interfaces=compare_interfaces, multiview=multiview, r2=r2, factorial=factorial)
    assert result['protocol_complete']
    if multiview:
        assert json.loads((output/'block_00/R1_EVIDENCE.json').read_bytes()) == report
        assert result['prefit_topology_only']['task_mean_contrast'] == 1
        assert [slot['prefit_topology_match'] for slot in result['rows'][1]['prefit_slots']] == [True, None]
        assert result['rows'][0]['prefit_topology_endpoint'] is False
    expected_calls = [('edit','propose'), ('edit','execute'), ('edit','execute'),
                      ('direct','direct_formula'), ('direct','direct_formula')] if compare_interfaces else [
                          (arm,stage) for arm in arms for stage in ('propose','execute')]
    assert calls == expected_calls
    if factorial:
        assert result['primary']['local_r1_minus_local']['task_mean_contrast'] == 1
        assert result['primary']['local_r2_minus_local']['task_mean_contrast'] == 0
        assert result['factorial_secondary']['local_r1_minus_local']['prefit']['task_mean_contrast'] == 1
        assert result['rows'][1]['bank_conditional_logscore_gain'] > 0
        assert result['rows'][0]['bank_conditional_logscore_gain'] == 0
        return
    assert result['primary']['task_mean_contrast'] == (0 if reject_after_materialization else 1)
    assert result['topology_only']['task_mean_contrast'] == (0 if reject_after_materialization else 1)
    assert result['rows'][1]['execution_statuses'] == ['undefined' if reject_after_materialization else 'fitted',
        'invalid_execution_contract' if compare_interfaces else 'no_valid_plan']
    assert result['provider_usage'][arms[1]]['known_prompt_tokens'] == 20


@pytest.mark.parametrize('status, finish, tokens, accepted', [
    (200, 'length', 2048, True), (200, 'length', 120, False),
    (200, 'stop', 2048, False), (429, 'length', 2048, False),
])
def test_empty_length_is_the_only_recoverable_missing_content(tmp_path, monkeypatch, status, finish, tokens, accepted):
    settings = ProviderSettings(routes=(ProviderRoute(base_url='https://example.invalid', model='fixture',
        api_key='fixture'),), attempts=1, retry_empty_content=False, max_tokens=2048)
    runtime = DiagnosticRuntime(EquationRuntime(1), 1, settings, 4)
    calls = []

    def post(route, messages):
        calls.append(messages)
        error = ProtocolError('provider_content_missing')
        error.provider_telemetry = {'provider_http_status':status, 'provider_content_chars':0,
            'provider_finish_reason':finish, 'provider_completion_tokens':tokens}
        raise error

    monkeypatch.setattr(runtime, '_post', post)
    if not accepted:
        with pytest.raises(ProviderInfrastructureError):
            _request(runtime, 'fixture', {'value':1}, tmp_path/'attempt')
        return
    raw, audit = _request(runtime, 'fixture', {'value':1}, tmp_path/'attempt')
    assert raw is None and audit['invalid_output']['reason'] == 'empty_output_at_length_limit'
    assert audit['provider_attempts'] == 1 and audit['completion_tokens'] == 2048
    assert audit['provider_outcomes'][0]['provider_error'] == "ProtocolError('provider_content_missing')"

    evidence = json.loads((tmp_path/'attempt/RESPONSE.json').read_bytes())
    entry = {'request_identity':digest({'system':'fixture','payload':{'value':1}}),
             'evidence':'attempt/FAILURE.json', 'empty_length_termination':True}
    runtime.replay = deque([(entry, evidence)])
    with pytest.raises(ValueError, match='frozen replay prefix'):
        _request(runtime, 'fixture', {'value':2}, tmp_path/'mismatch')
    _, replayed = _request(runtime, 'fixture', {'value':1}, tmp_path/'exact')
    assert replayed['replayed_request'] == 'attempt/FAILURE.json'
    assert not runtime.replay and len(calls) == 1
