"""End-to-end historical adapter checks using only generated HDF5 and Bank fixtures."""
import json

import h5py
import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole
from hypothesis_mvp.discovery.region_site_attribution import digest
from scripts import bcsc_historical_inputs as historical
from scripts import run_bcsc_matrix as matrix
from scripts import run_formula_discovery_evaluation_matrix as evaluator
from scripts.run_deficit_structural_repair import _load_role
from scripts.structured_feedback_loop import Law, REFERENCE_BACKEND


PRIMARY = 'bcsc_minus_ordinary_completion/structural/scored_pool_topology_hit'


def _fixture_block(folder, name, truth_text):
    folder.mkdir()
    task = 'synthetic/' + name
    dataset = task + '/train'
    x = np.linspace(0.35, 3.85, 72)
    y = 0.5 + 1.25 * x**2 + 0.01 * np.sin(x)
    hdf5 = folder / 'data.h5'
    with h5py.File(hdf5, 'w') as store:
        store[dataset] = np.column_stack([y, x])
    data_hash = matrix.file_hash(hdf5)
    shuffled = np.random.default_rng(823).permutation(len(x)).tolist()
    roles = {}
    for role, indices in zip(('fit', 'left', 'right', 'diagnosis', 'reporting'),
                             np.split(shuffled, [32, 44, 56, 68]), strict=True):
        roles[role] = {'path':str(hdf5), 'dataset':dataset, 'sha256':data_hash,
                       'indices':indices.tolist(), 'row_ids':[f'{dataset}:{i}' for i in indices]}
    parent = {'expression':'x0'}
    ids, fit = _load_role(roles['fit'], DataRole.DEVELOPMENT)
    law = Law([parent], fit, ids, backend=REFERENCE_BACKEND)
    bank_path = folder / 'bank.json'
    matrix.write(bank_path, {'law': law.snapshot()})
    truth = folder / 'truth.json'
    matrix.write(truth, {'input_symbols':['u'], 'expression':truth_text})
    return {'task':task, 'seed':41, 'data':roles, 'parent':parent, 'input_symbols':['u'],
            'truth':{'task':name, 'input_symbols':['u'], 'path':str(truth), 'sha256':matrix.file_hash(truth)},
            'bank_path':str(bank_path), 'bank_sha256':matrix.file_hash(bank_path)}


@pytest.mark.parametrize('paired_grammar', [False, True])
def test_real_adapter_on_artificial_hdf5_and_frozen_reference_bank(tmp_path, monkeypatch, paired_grammar):
    blocks = [_fixture_block(tmp_path/'first', 'Known', '0.5 + 1.25*u**2'),
              _fixture_block(tmp_path/'second', 'Unparseable', 'u+(')]
    archive = {'blocks':blocks, 'confirmation_access_authorized':False,
               'retrospective_development':True, 'test_ood_access_authorized':False}
    archive['identity'] = digest(archive)
    archive_path = tmp_path/'allocation.json'
    matrix.write(archive_path, archive)
    coords = [{'id':f"{b['task']}@{b['seed']}", 'task':b['task'], 'seed':b['seed']} for b in blocks]
    spec = {**matrix.PERMISSIONS, 'schema':matrix.SCHEMA, 'data_provenance':'frozen_development_only',
            'bank_prediction_provenance':'reference-law fixture', 'coordinates':coords,
            'historical_source':{'path':str(archive_path), 'sha256':matrix.file_hash(archive_path)},
            'config':{'proposal_cap':6, 'grammar_attempt_cap':24, 'beam_width':3, 'max_input_points':24},
            'bcsc_settings':{'backend':'grammar', 'r2_arm':'grammar_parent', 'max_templates':2},
            'registered_primary_comparisons':[PRIMARY], 'llm_calls':0, 'structural_evaluation':'postfreeze_topology_v1'}
    key = PRIMARY
    arms = ('bcsc', 'ordinary_completion')
    if paired_grammar:
        spec['bcsc_settings']['paired_grammar_ablation'] = True
        spec['config']['grammar_depth'] = 3
        key = 'bcsc_recursive_minus_bcsc/structural/scored_pool_topology_hit'
        spec['registered_primary_comparisons'] = [key]
        arms = ('bcsc', 'bcsc_recursive')
    manifest = tmp_path/'manifest.json'
    out = tmp_path/'run'
    matrix.write(manifest, spec)
    expected_roles = {tuple(b['data'][key]['row_ids']): key for b in blocks
                      for key in ('fit', 'left', 'right', 'diagnosis')}
    reads = []
    def checked_role(entry, role):
        name = expected_roles[tuple(entry['row_ids'])]
        if name == 'diagnosis':
            assert json.loads((out/'ALL_SELECTIONS_FROZEN.json').read_bytes())['coordinate_ids'] == [c['id'] for c in coords]
        reads.append(name)
        return _load_role(entry, role)
    real_truth = evaluator.read_truth
    def checked_truth(entry):
        assert reads.count('diagnosis') == len(blocks)
        reads.append('truth')
        return real_truth(entry)
    monkeypatch.setattr(historical, '_load_role', checked_role)
    monkeypatch.setattr(evaluator, 'read_truth', checked_truth)
    result = matrix.execute(manifest, out)
    assert reads == ['fit','left','right'] * 2 + ['diagnosis','diagnosis','truth','truth']
    assert result['status'] == 'COMPLETED_DEVELOPMENT'
    assert result['provider_calls'] == 0
    primary = result['primary'][key]
    if paired_grammar:
        for folder in out.glob('coordinate_*'):
            frozen = json.loads((folder/'SELECTIONS_FROZEN.json').read_bytes())
            left, right = (frozen['arms'][arm] for arm in arms)
            assert left['search_objective'] == right['search_objective'] == 'bcsc'
            assert left['grammar_composition'] == 'legacy'
            assert right['grammar_composition'] == 'recursive'
            assert left['e2e_call_count'] == right['e2e_call_count'] == 0
            for before, after in zip(left['search_trace'], right['search_trace'], strict=True):
                assert before['template'] == after['template']
                for field in ('inner_train_ids', 'inner_validation_ids'):
                    assert before[field] == after[field]
            for arm in (left, right):
                assert arm['grammar_attempt_count'] <= spec['config']['grammar_attempt_cap']
                assert arm['final_candidate_attempts'] <= spec['config']['proposal_cap']
    for arm in arms:
        assert primary['counts'][arm]['registered_rows'] == 2
        assert primary['counts'][arm]['unresolved'] == 1
        known, unknown = (r['arms'][arm] for r in result['structural']['coordinates'])
        assert isinstance(known['scored_pool_topology_hit'],bool)
        assert unknown['scored_pool_counts']['unresolved'] > 0
        assert unknown['scored_pool_topology_hit'] is None
    assert primary['task_mean_contrast'] is None
    assert primary['task_bootstrap_ci95'] is None
    assert primary['task_mean_contrast_bounds'][0] < primary['task_mean_contrast_bounds'][1]
    assert not primary['unknown_rows_dropped']
    # Changing a later coordinate must fail before even the first reference is reopened.
    (out/'coordinate_0001'/'ATTEMPTED_CONSTRUCTIONS.json').write_text('{}')
    with pytest.raises(ValueError, match='committed structure artifact changed'):
        historical.assess_frozen_structure(spec, tmp_path, out, expected_commit_sha256=result['all_selections_sha256'])
    assert reads.count('truth') == 2


def test_historical_refuses_swapped_fit_row_order_and_wrong_reference(tmp_path):
    b = _fixture_block(tmp_path/'fixture', 'Linear', 'u')
    b['data']['fit']['row_ids'].reverse()
    b['data']['fit']['indices'].reverse()
    with pytest.raises(ValueError, match='fitting rows differ'):
        historical.HistoricalCoordinate(b).load('fit')
    b['truth']['task'] = 'Other'
    with pytest.raises(ValueError, match='reference identity'):
        historical.HistoricalCoordinate(b)
