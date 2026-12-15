"""Rebuild historical search-side evidence and intercept request bodies offline."""
import argparse
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery import proposal_runtime as transport
from hypothesis_mvp.discovery.equation_runtime import EquationRuntime
from hypothesis_mvp.discovery.multi_view_evidence import (
    MultiViewInput, build_llm_evidence_brief, build_multiview_evidence,
)
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import structured_prompt_codec as codec
from scripts.run_deficit_structural_repair import _load_role
from scripts.run_regional_structural_matrix import hash_file
from scripts.s2_frozen_recovery import restore_law
from scripts.s2_multiview_evidence import compact_contrast_brief, pair_contrasts


def read(path):
    return json.loads(path.read_bytes())


def registry(fit_x, x):
    midpoint = fit_x.mean(axis=0)
    scale = np.max(np.abs(fit_x - midpoint), axis=0)
    axes = np.flatnonzero(scale > 0)
    z = {i: (x[:, i] - midpoint[i]) / scale[i] for i in axes}
    return {**{f'x{i}': z[i] for i in axes},
            **{f'x{i}^2': z[i] ** 2 for i in axes},
            **{f'x{i}*x{j}': z[i] * z[j] for i, j in combinations(axes, 2)}}


def request_preview(runtime, route, template, brief, plans):
    request = deepcopy(template)
    context = request['payload']['context']
    context['diagnostic_targets']['r1_multiview'] = brief
    context.pop('identity', None)
    context['identity'] = digest(context)
    if 'context_identity' in request['payload']:
        request['payload']['context_identity'] = context['identity']
    if 'plan' in request['payload']:
        plan = request['payload']['plan']
        payload = request['payload']
        rebound = {}
        for plan_id in payload['selected_plan_ids']:
            rebound[plan_id] = digest({**plans[plan_id], 'context_identity': context['identity']})
        payload['plan_id'] = rebound[payload['plan_id']]
        payload['selected_plan_ids'] = list(rebound.values())
        plan['context_identity'] = context['identity']
    wire, _ = codec.encode(request['payload'])
    messages, _ = runtime._messages(wire, request['system'])
    budget = codec.budget(request['system'], wire)
    if not budget['within_limit']:
        return budget | {'complete_outbound_evidence': False, 'status': 'over_budget'}
    stopped = RuntimeError('offline body interception')
    with patch.object(transport.requests, 'post', side_effect=stopped) as post:
        try:
            runtime._post(route, messages)
        except RuntimeError as error:
            if error is not stopped:
                raise
        assert post.call_count == 1
    body = json.loads(json.dumps(post.call_args.kwargs['json'], allow_nan=False))
    user_message = next(m['content'] for m in body['messages'] if m['role'] == 'user')
    delivered = codec.unpack_row_tables(json.loads(user_message))['context']['diagnostic_targets']['r1_multiview']
    assert delivered == brief
    return budget | {'complete_outbound_evidence': True, 'payload_hash': digest(delivered), 'status': 'passed'}


def coordinate(root, index, block, runtime, route, output):
    folder = root / f'block_{index:02d}'
    archived = read(folder / 'R1_EVIDENCE.json')
    assert archived['identity'] == digest({k: v for k, v in archived.items() if k != 'identity'})
    assert archived['identity'] == block['prompt_preflight']['r1_evidence_identity']
    _, fit = _load_role(block['data']['fit'], DataRole.DEVELOPMENT)
    ids, diagnosis = _load_role(block['data']['diagnosis'], DataRole.VALIDATION)
    bank_path = Path(block['bank_path'])
    assert hash_file(bank_path) == block['bank_sha256']
    bank = restore_law(read(bank_path)['law'])
    assert bank.identity == archived['bank_identity'] and diagnosis.fingerprint == archived['diagnosis_identity']
    rows = archived['views']['V1']['rows']
    assert tuple(row[0] for row in rows) == ids
    assert np.array_equal([row[2] for row in rows], diagnosis.X)
    assert np.array_equal([row[3] for row in rows], diagnosis.y)
    atoms = bank.atoms(diagnosis.X)
    means = np.column_stack([atom[0] for atom in atoms])
    weights = np.exp([atom[3] for atom in atoms])
    weights /= weights.sum()
    predicted = means @ weights
    residual = diagnosis.y - predicted
    np.testing.assert_allclose(predicted, [row[4] for row in rows], rtol=1e-12, atol=1e-12)
    probes = registry(fit.X, diagnosis.X)
    records = archived['views']['V2']['all_evaluated_records']
    evaluated = tuple(probes)[:32]
    assert set(evaluated) == {r['probe'] for r in records}
    folds = np.array([row[1] for row in rows])
    report = build_multiview_evidence(MultiViewInput(
        X=diagnosis.X, y=diagnosis.y, bank_prediction=predicted, residual=residual,
        fold_ids=folds, sample_ids=ids, bank_identity=bank.identity,
        source_role='validation_search', component_predictions=means, stacking_weights=weights,
        probe_features={name: probes[name] for name in evaluated},
        strict_experiment=True, expected_probe_ids=evaluated,
    ))
    full = build_llm_evidence_brief(report)
    lookup = {key: i for i, key in enumerate(ids)}
    for point in full['views']['V1_pointwise']['point_input_residual_examples']:
        i = lookup[point['sample_id']]
        assert point['x'] == diagnosis.X[i].tolist() and point['fold_id'] == str(folds[i])
        assert (point['y'], point['bank_prediction'], point['residual']) == (diagnosis.y[i], predicted[i], residual[i])
    v5 = full['views']['V5_bank_uncertainty']
    assert v5['available'] and all(f['mean_weighted_disagreement'] > 0 for f in v5['fold_disagreement'])
    stages = [path for path in (folder / 'r1').iterdir() if (path / 'REQUEST.json').exists()]
    plans = {digest(plan): plan for plan in read(folder/'r1/propose/PLANS_FROZEN.json')['plans']}
    original = codec.unpack_row_tables(read(folder/'r1/propose/PROVIDER_REQUEST.json')['payload'])
    baseline = original['context']['diagnostic_targets']['r1_multiview']
    # Safe v2 preview uses the same already-visible fit tuples as the original.
    v2 = build_llm_evidence_brief(report, max_point_rows=0, max_probe_rows=2, max_region_rows=2)
    v2['views']['V1_pointwise']['in_sample_fit_x_y_location_residual'] = (
        baseline['views']['V1']['in_sample_fit_x_y_location_residual'])
    unassessed = [name for name in probes if name not in evaluated]
    v2['unassessed_original_probes'] = unassessed
    improved = compact_contrast_brief(baseline, archived, fit.X)
    contrasts = pair_contrasts(archived)
    previews = {}
    for name, brief in [('original', baseline), ('v2_safe', v2), ('contrast_compact', improved)]:
        previews[name] = {stage.name: request_preview(runtime, route, read(stage/'REQUEST.json'), brief, plans)
                          for stage in sorted(stages)}
    v2_fold = full['views']['V2_variable_interaction']
    with (output / f'block_{index:02d}_strict_report_local.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    orig_visible = set(r['probe'] for r in archived['views']['V2']['reported_records'])
    return {'task':block['task'], 'seed':block['seed'], 'strict':report['completeness_audit'],
            'v2_report_identity':report['report_identity'], 'v1_verified_local_rows':len(
                full['views']['V1_pointwise']['point_input_residual_examples']),
            'v5_fold_disagreement':v5['fold_disagreement'],
            'evaluated':list(evaluated), 'unassessed':unassessed,
            'original_omitted_conditional_details':sorted(set(evaluated) - orig_visible),
            'v2_omitted_proxy_details':v2['views']['V2_variable_interaction']['omitted_competitor_ids'],
            'v2_probe_index':[p['probe_id'] for p in v2_fold['full_competitor_index']],
            'v2_registry_matches':set(evaluated) == {p['probe_id'] for p in v2_fold['full_competitor_index']},
            'original_unseparated_competitors_lacking_fold_details':sorted(
                set(archived['views']['V2']['competition']['unseparated_competitors']) - orig_visible),
            'descriptive_fold_consistent_pairs':len(contrasts), 'sent_pair_contrasts':contrasts[:2],
            'prepared_requests':previews}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    freeze = read(args.run/'FREEZE.json')
    result = read(args.run/'RESULT.json')
    assert freeze['schema'] == 's2-fixed-parent-bank-r1-multiview-freeze-v1'
    assert result['protocol_complete'] and len(freeze['blocks']) == 8
    assert freeze['test_ood_access_authorized'] is freeze['confirmation_access_authorized'] is False
    route = transport.ProviderRoute(base_url='https://example.invalid/v1', model='offline', api_key='offline')
    runtime = transport.ProposalRuntime(
        EquationRuntime(1), 1, transport.ProviderSettings(routes=(route,), min_request_interval_s=0), 1,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [coordinate(args.run, i, block, runtime, route, args.output) for i, block in enumerate(freeze['blocks'])]
    with (args.output/'RESULT.json').open('x', encoding='utf-8') as stream:
        json.dump({'schema':'r1-v2-offline-delivery-audit-v1', 'api_calls':0,
                   'budget_basis':'registered stage bytes; same estimated tokens at 3 bytes per token',
                   'source_freeze_identity':freeze['identity'], 'rows':rows}, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
