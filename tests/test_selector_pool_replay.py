"""Synthetic role/isolation fixtures only; no provider or real efficacy data."""
from dataclasses import asdict
from copy import deepcopy
import json

import h5py
import numpy as np
import pytest

from hypothesis_mvp.discovery.region_site_attribution import digest
from hypothesis_mvp.discovery.structural_plan_pool import StructuralPlan
from scripts import run_selector_pool_replay as replay
from scripts import run_predictive_plan_matrix as matrix
from scripts import selector_llm_proposals as proposals
from scripts.predictive_plan_search import CONTRACT,PRIMARY_ONLY_CONTRACT


def fixture(tmp_path):
    rng=np.random.default_rng(83)
    x=rng.uniform(.2,1.5,(240,2));y=x[:,0]**2+.3*x[:,1]+rng.normal(0,.1,240)
    data=tmp_path/'fixture.hdf5'
    with h5py.File(data,'w') as h:
        h.create_dataset('lsr_synth/matsci/SYN/train',data=np.column_stack([y,x]))
    bank=tmp_path/'bank.json'
    bank.write_text(json.dumps({'shared':{'family':'matsci','task':'SYN','seed':31,
        'E0_rows':[{'expression':'x0','source':'engine','lineage_id':'base'}]}}))
    plans=tuple(StructuralPlan(e,'x0','axis0-upper','complete_edit','program',f'p{i}')
                for i,e in enumerate(('x0','x1','x0**2','sin(x0)','exp(x0)','x0*x1')))
    return {'hdf5':str(data)}, {'family':'matsci','task':'SYN','seed':31,'bank':str(bank)}, (plans,[])


def test_saved_pool_replay_never_generates_or_reads_credentials(monkeypatch,tmp_path):
    freeze,row,pool=fixture(tmp_path)
    monkeypatch.setattr(proposals,'generate',lambda *a,**kw:pool)
    matrix.coordinate(freeze,row,tmp_path/'source')
    original=json.loads((tmp_path/'source'/'PROPOSAL_POOL_FROZEN.json').read_bytes())
    def closed(*a,**kw): pytest.fail('provider/generation must stay closed')
    monkeypatch.setattr(proposals,'generate',closed)
    monkeypatch.setattr(proposals,'_key',closed)
    result=matrix.coordinate({**freeze,'selection_contract':PRIMARY_ONLY_CONTRACT},row,tmp_path/'replay',
        frozen_proposals=pool,expected_pool_identity=original['identity'])
    assert result['pool_identity']==original['identity']
    assert result['protocol_complete'] and result['provider_calls_in_selector']==0
    for arm in ('random','thompson'):
        generated=json.loads((tmp_path/'replay'/f'{arm}_GENERATION.json').read_bytes())
        assert all(not slot['entered_candidate_bank']
                   for r in generated['records'] for slot in r['slots'] if slot['slot_role']=='control')


def test_replay_pool_mismatch_stops_before_independent_response_reads(monkeypatch,tmp_path):
    freeze,row,pool=fixture(tmp_path)
    from scripts import run_gap_candidate_marginal_value as roles
    idx=roles.three_arm_role_indices(240,task_name='SYN',seed=31)
    forbidden=set(idx['gap_audit'])|set(idx['gap_admission'])|set(idx['reporting'])
    opened=roles._opened
    def guarded(dataset,indices,*,response):
        assert not response or not forbidden.intersection(indices)
        return opened(dataset,indices,response=response)
    monkeypatch.setattr(roles,'_opened',guarded)
    with pytest.raises(ValueError,match='pool identity'):
        matrix.coordinate(freeze,row,tmp_path/'bad',frozen_proposals=pool,expected_pool_identity='wrong')
    assert not (tmp_path/'bad'/'GENERATION_FROZEN.json').exists()


def test_collection_binds_exact_original_plan_ids_and_hashes(tmp_path):
    _,_,(plans,audits)=fixture(tmp_path)
    collection=tmp_path/'collection.json';pool=tmp_path/'pool.json'
    collection.write_text(json.dumps({'plans':[asdict(p) for p in plans],'audits':audits}))
    value={'source_plan_ids':sorted(p.identity for p in plans)}
    pool.write_text(json.dumps({**value,'identity':digest(value)}))
    loaded,_=replay.load_collection(collection,replay.hash_file(collection),pool,replay.hash_file(pool))
    assert loaded[0]==plans
    original_hash=replay.hash_file(collection)
    collection.write_text(json.dumps({'plans':[asdict(p) for p in plans[:-1]],'audits':audits}))
    with pytest.raises(ValueError,match='changed'):
        replay.load_collection(collection,original_hash,pool,replay.hash_file(pool))
    with pytest.raises(ValueError,match='original source'):
        replay.load_collection(collection,replay.hash_file(collection),pool,replay.hash_file(pool))


def test_incomplete_replay_cannot_report_success_subset():
    freeze={'coordinates':[{},{}],'claim_boundary':'diagnostic'}
    result=replay.summarize(freeze,[{'coordinate':{},'failure':'RuntimeError'}])
    assert not result['complete'] and result['task_mean_effect'] is None and result['ci95'] is None


def saved_source(tmp_path):
    """Completed synthetic artifact layout; preparing a replay needs no arrays."""
    freeze,row,(plans,audits)=fixture(tmp_path)
    source=tmp_path/'historic';source.mkdir()
    # Real adapter lifecycle over synthetic observations, not a forged success
    # summary. The subsequent prepare/verify phase must only read artifacts.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(proposals,'generate',lambda *a,**kw:(plans,audits))
        matrix.coordinate(freeze,row,source/'coordinate_000')
    old={**freeze,'schema':'predictive-plan-retrospective-matrix-v2',
         'retrospective_development':True,'coordinates':[row],
         'hdf5_sha256':replay.hash_file(freeze['hdf5']),
         'files':{row['bank']:replay.hash_file(row['bank'])}}
    (source/'FREEZE.json').write_text(json.dumps(old))
    (source/'SUMMARY.json').write_text(json.dumps({'complete':True,'failure_count':0}))
    collection=source/'coordinate_000_proposals';collection.mkdir()
    (collection/'COLLECTION_FROZEN.json').write_text(json.dumps(
        {'plans':[asdict(p) for p in plans],'audits':audits}))
    return source


def test_prepare_and_verify_read_only_artifacts_without_provider_or_arrays(tmp_path,monkeypatch):
    source=saved_source(tmp_path)
    def closed(*a,**kw): pytest.fail('prepare must not read responses or call a provider')
    monkeypatch.setattr(h5py,'File',closed)
    monkeypatch.setattr(proposals,'generate',closed)
    monkeypatch.setattr(proposals,'_key',closed)
    frozen=replay.prepare(source,tmp_path/'replay_freeze.json')
    replay.verify(frozen)
    assert frozen['new_provider_calls']==0
    assert frozen['coordinates'][0]['registered_blocks']==1
    with pytest.raises(FileExistsError):
        replay.prepare(source,tmp_path/'replay_freeze.json')
    # No observation, seed or scoring opportunity may be silently replaced.
    for kind in ('seed','coordinate_count','blocks','confirmation','new_calls'):
        changed=deepcopy(frozen)
        if kind=='seed': changed['coordinates'][0]['seed']=999
        elif kind=='coordinate_count': changed['coordinates']=[]
        elif kind=='blocks': changed['coordinates'][0]['registered_blocks']=8
        elif kind=='confirmation': changed['confirmation_access_authorized']=True
        elif kind=='new_calls': changed['new_provider_calls']=1
        with pytest.raises(ValueError,match='allocation|permissions|budget'):
            replay.verify(changed)
    bank=frozen['coordinates'][0]['bank']
    from pathlib import Path
    Path(bank).write_text('{}')
    with pytest.raises(ValueError,match='input changed'):
        replay.verify(frozen)


def test_incomplete_source_cannot_be_filtered_to_success_subset(tmp_path):
    source=saved_source(tmp_path)
    (source/'SUMMARY.json').write_text(json.dumps({'complete':False,'failure_count':1}))
    with pytest.raises(ValueError,match='incomplete'):
        replay.prepare(source,tmp_path/'never_created.json')
    assert not (tmp_path/'never_created.json').exists()


@pytest.mark.parametrize('damage',['missing_result','bad_generation','bad_admission','bad_calibration','bad_reporting'])
def test_complete_summary_cannot_override_broken_coordinate_chain(tmp_path,damage):
    source=saved_source(tmp_path)
    coordinate=source/'coordinate_000'
    if damage=='missing_result':
        (coordinate/'RESULT.json').unlink()
    else:
        name={'bad_generation':'random_GENERATION.json','bad_admission':'random_ADMISSION_FROZEN.json',
              'bad_calibration':'random_CALIBRATION_FROZEN.json','bad_reporting':'RESULT.json'}[damage]
        path=coordinate/name;value=json.loads(path.read_text())
        if damage=='bad_generation':value['executed_slots']+=1
        elif damage=='bad_admission':value['mixture_identity']='wrong'
        elif damage=='bad_calibration':value['mixture_identity']='wrong'
        else:value['reports']['random']['decision_identity']='wrong'
        path.write_text(json.dumps(value))
    with pytest.raises((ValueError,FileNotFoundError)):
        replay.prepare(source,tmp_path/'never_created.json')
    assert not (tmp_path/'never_created.json').exists()


def test_completion_chain_is_hash_bound_after_prepare(tmp_path):
    source=saved_source(tmp_path)
    frozen=replay.prepare(source,tmp_path/'freeze.json')
    path=source/'coordinate_000'/'RESULT.json'
    result=json.loads(path.read_text())
    result['wall_seconds']+=1.  # Does not change the estimand but does change evidence identity.
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError,match='artifact identity changed'):
        replay.verify(frozen)
