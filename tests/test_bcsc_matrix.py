import json
import pytest
from scripts import run_bcsc_matrix as m
from scripts.make_bcsc_demo import make_demo


def test_matrix_persists_all_selections_before_diagnosis(tmp_path,monkeypatch):
    path=make_demo(tmp_path/'inputs');out=tmp_path/'run'
    old=m.load_block
    def read(spec,role,bank_id,root):
        if role=='diagnosis':
            freeze=json.loads((out/'ALL_SELECTIONS_FROZEN.json').read_text())
            assert len(freeze['freeze_hashes'])==6
            assert len(list(out.glob('coordinate_*/SELECTIONS_FROZEN.json')))==6
            assert len(list(out.glob('coordinate_*/CANDIDATE_POOL.json')))==6
        return old(spec,role,bank_id,root)
    monkeypatch.setattr(m,'load_block',read)
    result=m.execute(path,out);assert result['coordinate_count']==6 and result['provider_calls']==0
    assert len(result['comparisons'])==6
    with pytest.raises(FileExistsError):m.execute(path,out)


def test_paired_summary_preserves_incomplete_task():
    def row(id,task,seed,bad=False):
        a={'status':'evaluated','bank_gain':1.,'candidate_mse':2.};b={'status':'no_scored_candidate','bank_gain':None,'candidate_mse':None} if bad else a
        return {'id':id,'task':task,'seed':seed,'arms':{name:{'paths':{'predictive':value,'standalone':value}} for name,value in [('r2',a),('ordinary_completion',a),('bcsc',b)]}}
    results=m.paired_summary([row('a1','a',1),row('a2','a',2,True),row('b1','b',1),row('b2','b',2)])
    r=results['bcsc_minus_r2/predictive/bank_gain'];assert r['paired_coordinates']==3 and r['complete_tasks']==1
    assert r['full_matrix_task_equal_mean'] is None and r['complete_task_bootstrap_95ci'] is None


def _small_spec(tmp_path, count=1):
    path = make_demo(tmp_path / 'inputs')
    spec = json.loads(path.read_bytes())
    spec['coordinates'] = spec['coordinates'][:count]
    spec['config'].update(proposal_cap=4, grammar_attempt_cap=20, max_input_points=32)
    spec['bcsc_settings'].update(max_templates=1)
    return path, spec


@pytest.mark.parametrize(('backend', 'arm_status'), [
    ('e2e','backend_failed'), ('hybrid','partial_backend_failure')
])
def test_backend_failure_retains_available_scores_but_excludes_registered_pair(tmp_path, monkeypatch, backend, arm_status):
    path, spec = _small_spec(tmp_path)
    spec['bcsc_settings']['backend'] = backend
    path.write_text(json.dumps(spec))

    def timeout(*args):
        raise TimeoutError('test worker timeout')

    monkeypatch.setattr(m, 'make_e2e', lambda *_: timeout)
    result = m.execute(path, tmp_path / 'run')
    assert result['status'] == 'COMPLETED_WITH_BACKEND_FAILURES'
    assert result['backend_failure_counts'] == {arm_status: 2}
    arm = result['coordinates'][0]['arms']['bcsc']
    assert arm['search_status'] == arm_status
    assert arm['paths']['predictive']['status'] == ('evaluated' if backend == 'hybrid' else 'backend_failed')
    cost = result['costs'][0]['arms']['bcsc']
    assert cost['e2e_call_count'] == cost['e2e_failure_count'] == 1
    contrast = result['comparisons']['bcsc_minus_ordinary_completion/predictive/bank_gain']
    assert contrast['paired_coordinates'] == 0 and contrast['registered_coordinates'] == 1
    assert contrast['full_matrix_task_equal_mean'] is None
    assert contrast['excluded_coordinates'][0]['high_search_status'] == arm_status


def test_tampered_later_pool_stops_before_any_diagnosis(tmp_path, monkeypatch):
    path, spec = _small_spec(tmp_path, count=2)
    path.write_text(json.dumps(spec))
    original_write = m.write
    original_load = m.load_block
    accessed = []

    def tamper(p, data):
        original_write(p, data)
        if p.name == 'ALL_SELECTIONS_FROZEN.json':
            (p.parent/'coordinate_0001'/'CANDIDATE_POOL.json').write_text('{}')

    def log_access(ref, role, *args):
        accessed.append(role)
        return original_load(ref, role, *args)

    monkeypatch.setattr(m, 'write', tamper)
    monkeypatch.setattr(m, 'load_block', log_access)
    with pytest.raises(ValueError, match='global commitment'):
        m.execute(path, tmp_path/'run')
    assert 'diagnosis' not in accessed


def test_formal_roles_primary_and_external_identity(tmp_path):
    path, spec = _small_spec(tmp_path)
    numeric = 'bcsc_minus_ordinary_completion/predictive/bank_gain'
    spec.update(m.PERMISSIONS, schema=m.SCHEMA, llm_calls=0, registered_primary_comparisons=[numeric])
    assert m.validate_manifest(spec, path.parent) == [numeric]
    for overrides in ({'reference_access': True}, {'llm_calls': 1},
                      {'registered_primary_comparisons': ['unknown']},
                      {'registered_primary_comparisons': [numeric, numeric]},
                      {'registered_primary_comparisons': sorted(m.STRUCTURAL_KEYS)},
                      {'e2e': {'trusted_checkpoint': True}}):
        with pytest.raises(ValueError):
            m.validate_manifest({**spec, **overrides}, path.parent)
    spec['coordinates'][0]['fit'] = spec['coordinates'][0]['diagnosis']
    with pytest.raises(ValueError, match='different roles'):
        m.validate_manifest(spec, path.parent)


def test_changed_external_backend_refused_before_any_role_read(tmp_path, monkeypatch):
    from scripts import run_r2_run0007_matrix
    path, spec = _small_spec(tmp_path)
    numeric = 'bcsc_minus_ordinary_completion/predictive/bank_gain'
    e2e = {'trusted_checkpoint': True, 'sha256': 'a'*64,
           **{k: k for k in ('python','weights','upstream_root','sympytorch_root')}}
    spec.update(m.PERMISSIONS, schema=m.SCHEMA, llm_calls=0, registered_primary_comparisons=[numeric],
                e2e=e2e, external_e2e_identity={'frozen': 'a'*64})
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(run_r2_run0007_matrix, 'external_identity', lambda *_: {'changed': 'b'*64})
    monkeypatch.setattr(m, 'load_block', lambda *_: pytest.fail('data read for unverified backend'))
    with pytest.raises(ValueError, match='E2E runtime'):
        m.execute(path, tmp_path/'run')
    assert not (tmp_path/'run').exists()


def test_structural_primary_dispatched_only_after_global_freeze(tmp_path, monkeypatch):
    from scripts import bcsc_historical_inputs as historical
    path, spec = _small_spec(tmp_path)
    entry = spec['coordinates'][0]
    spec['coordinates'] = [{k: entry[k] for k in ('id','task','seed')}]
    key = 'bcsc_minus_ordinary_completion/structural/scored_pool_topology_hit'
    spec.update(m.PERMISSIONS, schema=m.SCHEMA, llm_calls=0, registered_primary_comparisons=[key],
                historical_source={'path':'artificial','sha256':'1'*64}, structural_evaluation='postfreeze_topology_v1')
    out = tmp_path/'run'
    class Fixture:
        parent_expression = entry['parent_expression']

        def load(self, role):
            if role == 'diagnosis':
                assert (out/'ALL_SELECTIONS_FROZEN.json').is_file()
            return m.load_block(entry[role], role, entry['bank_id'], path.parent)

    expected = {'registered_coordinates': 1, 'paired_coordinates': 1, 'task_mean_contrast': 0.0}
    def structural(spec,root,out,*,expected_commit_sha256):
        assert (out/'coordinate_0000'/'DIAGNOSIS.json').is_file()
        assert expected_commit_sha256 == m.file_hash(out/'ALL_SELECTIONS_FROZEN.json')
        return {'comparisons': {key: expected}}

    monkeypatch.setattr(historical, 'historical_coordinates', lambda *_: {entry['id']: Fixture()})
    monkeypatch.setattr(historical, 'assess_frozen_structure', structural)
    path.write_text(json.dumps(spec))
    result = m.execute(path, out)
    assert result['primary'] == {key: expected} and result['comparisons'][key] == expected
