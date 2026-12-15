"""Synthetic mechanism checks; no benchmark or provider."""
import json
from dataclasses import asdict
import numpy as np
import h5py
import pytest
from scripts import run_bank_component_ablation as module
from scripts import run_bank_calibration_factorial as parent
from scripts.predictive_scale_calibration import ScaleCalibrationSpec
from scripts.run_gap_candidate_marginal_value import DATASET_GROUPS


@pytest.fixture
def case(tmp_path,monkeypatch):
    x=np.linspace(.1,2.,200)[:,None];y=2*x[:,0]+.05*np.sin(13*x[:,0])
    data=tmp_path/'fixture.h5'
    with h5py.File(data,'w') as h:h.create_dataset(f"{DATASET_GROUPS['lsr_transform']}/fixture/train",data=np.column_stack((y,x)))
    bank=tmp_path/'bank.json';bank.write_text(json.dumps({'shared':{'task':'fixture','seed':1,'E0_rows':[{'expression':'x0','source':'synthetic'}]}}))
    c={'family':'lsr_transform','task':'fixture','seed':1,'bank':str(bank),'bank_sha256':parent.hash_file(bank)}
    f={'coordinates':[c],'hdf5':str(data),'scale_spec':asdict(ScaleCalibrationSpec()),'split_namespace':'fixture','stacking_random_starts':4}
    root=tmp_path/'previous';root.mkdir()
    parent.prepare_coordinate(f,c,root/'coordinate_000')
    f.update(schema='bank-calibration-factorial-freeze-v1',hdf5_sha256=parent.hash_file(data),retrospective_development=True,
             confirmation_access_authorized=False,test_ood_access_authorized=False)
    parent.write(root/'FREEZE.json',f)
    parent.write(root/'SUMMARY.json',{'complete':True,'failure_count':0,'registered_coordinate_identity_match':True})
    name='coordinate_000/PREDICTORS_FROZEN.json'
    parent.write(root/'ALL_PREDICTORS_FROZEN.json',{'predictors':{name.replace('/','\\'):parent.hash_file(root/name)}})
    monkeypatch.setattr(parent,'source_identity',lambda root:{'source':'synthetic'})
    monkeypatch.setattr(parent,'runtime_identity',lambda:{'runtime':'synthetic'})
    freeze=module.prepare(root,tmp_path/'FREEZE.json')
    return freeze,tmp_path


def test_prepare_does_not_open_arrays_and_verify_rejects_changed_contract(case,monkeypatch):
    f,tmp=case
    monkeypatch.setattr(h5py,'File',lambda *a,**k:pytest.fail('arrays opened during preparation'))
    second=module.prepare(f['source_output'],tmp/'SECOND.json')
    module.verify(second)
    changed=json.loads(json.dumps(second));changed['contract']['scale_multiplier']=.5
    with pytest.raises(ValueError,match='contract'):module.verify(changed)


def test_all_factor_combinations_change_only_declared_parameters(case):
    f,tmp=case;state=module.prepare_coordinate(f,0,tmp/'prepared')
    x=np.array([[.4],[1.2],[1.8]])
    forecasts=module.component_forecasts(state['models'][0],x)
    assert len(forecasts)==8
    for arm,(loc,scale,df) in forecasts.items():
        assert np.all(scale>0) and df>0
        if arm.startswith('plugin'):
            np.testing.assert_array_equal(loc,forecasts['plugin_residual_u0'][0])
        else:np.testing.assert_array_equal(loc,forecasts['bayes_residual_u0'][0])
    np.testing.assert_array_equal(forecasts['plugin_residual_u0'][1],forecasts['bayes_residual_u0'][1])
    np.testing.assert_array_equal(forecasts['plugin_posterior_u1'][1],forecasts['bayes_posterior_u1'][1])
    assert len({v[2] for v in forecasts.values()})==1


def test_reporting_barrier_and_fixed_weights(case,monkeypatch):
    f,tmp=case;output=tmp/'run';original=module.report_coordinate
    def checked(freeze,i,state):
        assert (output/'ALL_PREDICTORS_FROZEN.json').exists()
        assert len(state['weights'])==1 and state['weights'][0]==pytest.approx(1)
        return original(freeze,i,state)
    monkeypatch.setattr(module,'report_coordinate',checked)
    assert module.execute(f,output)==0
    result=module.read(output/'coordinate_000'/'RESULT.json')['result']
    assert len(result['arms'])==8 and len(result['contrasts'])==12
    for loc in ('plugin','bayes'):
        rmses=[v['rmse'] for k,v in result['arms'].items() if k.startswith(loc)]
        assert max(rmses)==min(rmses)  # fixed mixture weights preserve locations


def test_reporting_response_changes_cannot_change_frozen_predictor(case):
    f,tmp=case;one=module.prepare_coordinate(f,0,tmp/'one')
    with h5py.File(f['hdf5'],'r+') as h:
        ds=h[f"{DATASET_GROUPS['lsr_transform']}/fixture/train"]
        for i in one['report_ids']:ds[i,0]+=100
    two=module.prepare_coordinate(f,0,tmp/'two')
    assert one['identity']==two['identity']


def test_mutated_state_is_rejected_before_report_read(case,monkeypatch):
    f,tmp=case;state=module.prepare_coordinate(f,0,tmp/'prepared');state['weights'][0]=.5
    monkeypatch.setattr(h5py,'File',lambda *a,**k:pytest.fail('report opened'))
    with pytest.raises(ValueError,match='state changed'):module.report_coordinate(f,0,state)


def test_prior_posterior_snapshot_change_is_not_silently_accepted(case):
    f,tmp=case;path=__import__('pathlib').Path(f['source_output'])/'coordinate_000'/'PREDICTORS_FROZEN.json'
    record=module.read(path);record['components'][0]['bayes_conditional']['noise_scale']+=1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='source changed'):module.verify(f)
    with pytest.raises(ValueError,match='posterior mismatch'):module.prepare_coordinate(f,0,tmp/'bad')


def test_fit_failure_blocks_all_reporting_and_aggregate(case,monkeypatch):
    f,tmp=case
    def error(*a):raise RuntimeError('synthetic fit error')
    monkeypatch.setattr(module,'prepare_coordinate',error)
    monkeypatch.setattr(module,'report_coordinate',lambda *a:pytest.fail('report must stay closed'))
    assert module.execute(f,tmp/'failed')==1
    result=module.read(tmp/'failed'/'SUMMARY.json')
    assert not result['complete'] and result['contrasts']=={} and result['failure_count']==1


def test_coordinate_substitution_blocks_aggregation():
    f={'coordinates':[{'family':'f','task':'t','seed':1}]}
    result=module.summarize(f,[{'coordinate':{'family':'f','task':'other','seed':1},'result':{}}])
    assert not result['complete'] and result['contrasts']=={}


def test_predictor_cannot_be_scored_as_another_seed(case,monkeypatch):
    f,tmp=case;state=module.prepare_coordinate(f,0,tmp/'prepared')
    changed=json.loads(json.dumps(f));changed['coordinates'][0]['seed']=99
    monkeypatch.setattr(h5py,'File',lambda *a,**k:pytest.fail('report opened'))
    with pytest.raises(ValueError,match='coordinate mismatch'):module.report_coordinate(changed,0,state)


def test_reference_comparison_is_explicit_and_keeps_original_contract(case,monkeypatch):
    f,tmp=case
    reference=module.prepare(f['source_output'],tmp/'REFERENCE_FREEZE.json',method='reference')
    assert f['contract']==module.CONTRACT and reference['contract']==module.REFERENCE_CONTRACT
    output=tmp/'reference_run';original=module.report_coordinate
    def checked(freeze,i,state):
        assert (output/'ALL_PREDICTORS_FROZEN.json').exists()
        assert len(state['references'])==len(state['models'])
        return original(freeze,i,state)
    monkeypatch.setattr(module,'report_coordinate',checked)
    assert module.execute(reference,output)==0
    result=module.read(output/'coordinate_000'/'RESULT.json')['result']
    assert set(result['arms'])=={'plugin_normal','conjugate_student','reference_student'}
    assert set(result['contrasts'])=={'reference_minus_conjugate','reference_minus_plugin'}
    assert result['arms']['reference_student']['rmse']==pytest.approx(result['arms']['plugin_normal']['rmse'],rel=1e-10)
    saved=module.read(output/'coordinate_000'/'PREDICTORS_FROZEN.json')
    assert saved['reference_models'][0]['posterior_proper']
    assert not saved['reference_models'][0]['structure_evidence_authorized']


def test_unsupported_reference_blocks_reporting_without_dropping_core(case,monkeypatch):
    f,tmp=case;reference=module.prepare(f['source_output'],tmp/'REFERENCE_FREEZE.json',method='reference')
    def unsupported(*a):raise ValueError('synthetic unidentifiable reference')
    monkeypatch.setattr(module,'fit_reference_regression',unsupported)
    monkeypatch.setattr(module,'report_coordinate',lambda *a:pytest.fail('must not report'))
    assert module.execute(reference,tmp/'unsupported')==1
    summary=module.read(tmp/'unsupported'/'SUMMARY.json')
    assert not summary['complete'] and summary['failure_count']==1 and summary['contrasts']=={}
