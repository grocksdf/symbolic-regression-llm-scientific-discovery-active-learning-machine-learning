"""Synthetic historical reconstruction only: no provider or benchmark arrays."""
import copy
import json

import numpy as np
import pytest

from hypothesis_mvp.data.roles import DataRole, RoleDataset
from scripts import diagnose_structured_calibration as diagnostic
from scripts import structured_feedback_loop as loop
from scripts import structured_edit_protocol as protocol


class Provider:
    def complete_json(self, *, system_message, payload):
        if payload['stage'] == 'propose':
            raw = {'plans':[{'parent_index':0,'site_path':[],'materials':[],
                'operation':op,'rationale':'synthetic correctness edit'} for op in protocol.OPERATIONS]}
        else:
            raw = {'plan_id':payload['plan_id'],'replacement':'x0**2'}
        return raw, {'provider_outcomes':[{'provider_http_status':200,
            'provider_prompt_tokens':10,'provider_completion_tokens':5}]}


@pytest.fixture
def history(tmp_path):
    def data(offset,role=DataRole.VALIDATION):
        x = np.linspace(.1,2,24)[:,None]+offset
        return RoleDataset(role,x,3*x[:,0]**2+.1*np.sin(15*x[:,0]))
    roles = {'fit':data(0,DataRole.DEVELOPMENT),'left':data(.001),'right':data(.002)}
    shards = {('calibration',0):data(.003),('calibration',1):data(.004),
        ('admission',0):data(.005),('admission',1):data(.006)}
    ids = {r:tuple(f'{r}:{i}' for i in range(24)) for r in roles}
    ids.update({r:[tuple(f'{r}:{c}:{i}' for i in range(24)) for c in range(2)]
        for r in ('calibration','admission')})
    ids['reporting'] = tuple(f'report:{i}' for i in range(24))
    source = tmp_path/'history'/'coordinate_000'
    loop.run_loop_matrix(E0=[{'expression':'x0','source':'engine'}],**roles,row_ids=ids,
        read_cycle=lambda c,r:(ids[r][c],shards[r,c]),
        read_reporting=lambda:(ids['reporting'],data(.007)),
        runtimes={a:Provider() for a in loop.ARMS},output_root=source,seed=9)
    freeze = source.parent/'FREEZE.json'
    freeze.write_text(json.dumps({'coordinates':[{'family':'synthetic','task':'fixture','seed':9}],
        'hdf5':'this-file-must-never-be-opened.h5','hdf5_sha256':'0'*64}),encoding='utf-8')
    manifest_path = tmp_path/'MANIFEST.json'
    diagnostic.prepare_manifest(source,manifest_path,source_freeze=freeze,coordinate_index=0,cycles=(0,1))
    reads = []
    def reader(role,row_ids):
        reads.append((role,tuple(row_ids)))
        if role == 'fit':
            assert tuple(row_ids) == ids['fit']
            return roles['fit']
        assert role == 'calibration'
        c = next(c for c in range(2) if tuple(row_ids) == ids['calibration'][c])
        return shards[role,c]
    return source,manifest_path,reader,reads,roles,ids


def test_end_to_end_checks_exact_law_and_density_using_only_fit_calibration(history,tmp_path):
    source,manifest,reader,reads,_,_ = history
    result = diagnostic.run_diagnostic(manifest,tmp_path/'diagnostic',read_rows=reader)
    assert result['count'] == result['verified'] == 4
    assert result['provider_calls'] == 0
    assert not result['admission_opened'] and not result['reporting_opened'] and not result['test_ood_opened']
    assert {role for role,_ in reads} == {'fit','calibration'}
    assert any(row['candidate_present'] for row in result['rows'])
    assert (tmp_path/'diagnostic'/'DIAGNOSTIC.json').exists()
    # The synthetic first cycle really deploys a mixture, exercising restoration
    # of nested children and fitted identities rather than only the initial leaf.
    deployed = diagnostic.read_json(source/diagnostic.FEEDBACK_ARMS[0]/'cycle_00'/'DEPLOYED_BANK.json')
    assert deployed['admitted'] and 'children' in deployed['law']


@pytest.mark.parametrize('filename',['CONTEXT_FROZEN','EXECUTION_FROZEN','CALIBRATION_FROZEN'])
def test_source_tamper_rejected_before_reader(history,tmp_path,filename):
    source,manifest,_,_,_,_ = history
    path = source/diagnostic.FEEDBACK_ARMS[0]/'cycle_01'/f'{filename}.json'
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='source hash mismatch'):
        diagnostic.run_diagnostic(manifest,tmp_path/'bad',
            read_rows=lambda *a:pytest.fail('arrays opened before source verification'))


def test_metadata_role_overlap_rejected_before_reader_even_if_new_copy_hashes_match(history,tmp_path):
    source,manifest,_,_,_,_ = history
    plan_path = source/'PLAN.json'
    plan = diagnostic.read_json(plan_path)
    plan['row_ids']['calibration'][1] = plan['row_ids']['reporting']
    plan_path.write_text(json.dumps(plan),encoding='utf-8')
    updated = tmp_path/'UPDATED.json'
    diagnostic.prepare_manifest(source,updated,source_freeze=source.parent/'FREEZE.json',coordinate_index=0)
    with pytest.raises(ValueError,match='roles overlap'):
        diagnostic.run_diagnostic(updated,tmp_path/'bad',
            read_rows=lambda *a:pytest.fail('arrays opened before role verification'))


@pytest.mark.parametrize('field',['fit_identity','model_identity','posterior'])
def test_full_snapshot_metadata_tamper_is_not_ignored(history,field):
    source,_,_,_,roles,ids = history
    snapshot = copy.deepcopy(diagnostic.read_json(source/'PLAN.json')['initial_bank'])
    snapshot[field] = 'tampered'
    with pytest.raises(ValueError,match='snapshot mismatch'):
        diagnostic.restore_law(snapshot,roles['fit'],ids['fit'])


def test_reordered_calibration_rows_fail_density_hash_and_preserve_failure(history,tmp_path):
    _,manifest,reader,_,_,_ = history
    def reordered(role,ids):
        data = reader(role,ids)
        return data if role == 'fit' else RoleDataset(data.role,data.X[::-1],data.y[::-1])
    result = diagnostic.run_diagnostic(manifest,tmp_path/'failed',read_rows=reordered)
    assert result['verified'] == 0
    assert all('density hash mismatch' in row['error'] for row in result['rows'])
    assert (tmp_path/'failed'/'DIAGNOSTIC.json').exists()


def test_static_arm_is_rejected_before_preparation(history,tmp_path):
    source,_,_,_,_,_ = history
    with pytest.raises(ValueError,match='feedback arms'):
        diagnostic.prepare_manifest(source,tmp_path/'bad.json',source_freeze=source.parent/'FREEZE.json',
            coordinate_index=0,arms=('local_static_random',))


def test_coordinate_cannot_be_attached_to_another_freeze(history,tmp_path):
    source,_,_,_,_,_ = history
    other = tmp_path/'FREEZE.json'
    other.write_bytes((source.parent/'FREEZE.json').read_bytes())
    with pytest.raises(ValueError,match='coordinate/index mismatch'):
        diagnostic.prepare_manifest(source,tmp_path/'bad.json',source_freeze=other,coordinate_index=0)


def test_fitting_read_failure_is_preserved_for_all_targets(history,tmp_path):
    _,manifest,_,_,_,_=history
    def failed(role,ids):raise OSError('synthetic read failure')
    result=diagnostic.run_diagnostic(manifest,tmp_path/'read_failure',read_rows=failed)
    assert result['verified']==0 and len(result['rows'])==result['count']==4
    assert (tmp_path/'read_failure'/'FAILURE.json').exists()
    assert (tmp_path/'read_failure'/'MANIFEST.json').exists()
