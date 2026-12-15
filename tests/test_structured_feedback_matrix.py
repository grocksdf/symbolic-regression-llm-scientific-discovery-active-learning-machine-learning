"""Metadata-only historical mapping fixtures; no benchmark arrays or provider."""
import json
from pathlib import Path
import pytest
from scripts import run_structured_feedback_matrix as runner


def saved_history(tmp_path):
    source=tmp_path/'historic';source.mkdir();data=tmp_path/'data.h5';data.write_bytes(b'not HDF5: no arrays can be opened')
    coords=[{'family':'lsr_transform','task':f'synthetic{i}','seed':seed} for i in range(53) for seed in (2201,2202)]
    (source/'RUN_FREEZE.json').write_text(json.dumps({'coordinates':coords,'hdf5':str(data),'confirmation_execution':False}))
    for r in coords:
        path=source/'generation'/r['family']/r['task']/f"seed{r['seed']}"/'SHARED_BLOCK.json'
        path.parent.mkdir(parents=True);path.write_text(json.dumps({'shared':{**r,'E0_rows':[{'expression':'x0','source':'engine'}]}}))
    audit=tmp_path/'scores.jsonl'
    audit.write_text('\n'.join(json.dumps({**r,'arm':arm,'hdf5_sha256':runner.hash_file(data),'log_score':123})
        for r in coords for arm in ('E','L_no_feedback','L_full')))
    env=tmp_path/'provider.env';env.write_text('OPENAI_API_KEY=synthetic-not-used')
    gate=tmp_path/'gate.json';gate.write_text(json.dumps({'schema':'response-free-provider-transport-preflight-v2',
        'http_status':200,'classification':'transport_2xx','openai_completion_contract_valid':True,
        'scientific_data_accessed':False,'provider_env_path':str(env),'base_url':'https://example.invalid',
        'model':'fixture','thinking_type':'','reasoning_effort':''}))
    return source,audit,gate


def test_metadata_freeze_binds_all_53_tasks_without_reading_arrays(tmp_path,monkeypatch):
    source,audit,gate=saved_history(tmp_path)
    monkeypatch.setattr(runner,'source_identity',lambda p:{'path':str(p),'hash':'synthetic'})
    monkeypatch.setattr(runner,'runtime_identity',lambda:{'runtime':'synthetic'})
    f=runner.prepare(source,audit,gate,tmp_path/'freeze.json');runner.verify(f)
    changed={**f,'plan_budget_policy':'accept-extra-plans'}
    with pytest.raises(ValueError,match='registration'):runner.verify(changed)
    with pytest.raises(ValueError,match='registration'):runner.verify({**f,'fitting_interface':'unknown'})
    with pytest.raises(ValueError,match='registration'):runner.verify({**f,'predictive_backend':'unknown'})
    assert len(f['coordinates'])==106 and f['maximum_logical_calls']==2544
    assert not f['historical_E0_reused'] and not f['historical_scores_used_for_selection']
    assert all('log_score' not in r for r in f['coordinates'])
    with pytest.raises(FileExistsError):runner.prepare(source,audit,gate,tmp_path/'freeze.json')
    f['coordinates']=f['coordinates'][:-1]
    with pytest.raises(ValueError,match='allocation'):runner.verify(f)


def test_reference_backend_registration_binds_weight_and_failure_policy(tmp_path,monkeypatch):
    source,audit,gate=saved_history(tmp_path)
    monkeypatch.setattr(runner,'source_identity',lambda p:{'path':str(p),'hash':'synthetic'})
    monkeypatch.setattr(runner,'runtime_identity',lambda:{'runtime':'synthetic'})
    f=runner.prepare(source,audit,gate,tmp_path/'reference.json',predictive_backend=runner.REFERENCE_BACKEND)
    runner.verify(f)
    assert f['reference_core_weight_rule']=='equal_unique_fixed_supports_no_structure_evidence'
    assert f['reference_unsupported_candidate_policy']=='KEEP_BANK_no_retry'
    with pytest.raises(ValueError,match='registration'):
        runner.verify({**f,'reference_unsupported_candidate_policy':'retry-with-noise-jitter'})
    with pytest.raises(ValueError,match='registration'):
        runner.verify({**f,'reference_core_weight_rule':'bayesian-marginal-likelihood'})


def test_history_cannot_drop_bad_task_or_change_seed(tmp_path):
    source,audit,_=saved_history(tmp_path)
    rows=[json.loads(v) for v in audit.read_text().splitlines()]
    rows[0]['seed']=999
    audit.write_text('\n'.join(json.dumps(v) for v in rows))
    with pytest.raises(ValueError,match='allocation'):runner.allocation(source,audit)


def test_any_failure_blocks_success_subset_primary():
    f={'coordinates':[{},{}],'claim_boundary':'synthetic'}
    summary=runner.summarize(f,[{'coordinate':{},'failure':'invalid'},{'coordinate':{},'failure':'not run'}])
    assert not summary['protocol_complete'] and summary['primary'] is None


def test_seed_then_task_weighting():
    records=[]
    for task,value in [('one',1.),('one',3.),('two',6.)]:
        records.append({'coordinate':{'family':'synthetic','task':task},'result':{
            'scores_relative_to_E0':dict(zip(runner.ARMS,(0.,0.,0.,value))),
            'contrasts':{'selector':value}}})
    f={'coordinates':[{}, {}, {}],'claim_boundary':'synthetic','bootstrap_seed':1,
       'bootstrap_resamples':100,'primary':'full_loop_minus_local_static'}
    assert runner.summarize(f,records)['primary']['task_mean']==4.
