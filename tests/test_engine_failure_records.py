from hypothesis_mvp.symbolic.scheduler import EngineExecutionError,EngineRunRecord,_refuse_partial_engine_degradation
import pytest


def test_engine_error_retains_original_message_and_all_attempts(monkeypatch):
    monkeypatch.delenv('FORMULA_ENGINE_ALLOW_DEGRADED',raising=False)
    monkeypatch.delenv('FORMULA_ENGINE_ISOLATE_LASSO_TIMEOUT',raising=False)
    records=[EngineRunRecord('pysr',0,0,5,'succeeded',.1,'lineage','x0'),
             EngineRunRecord('polynomial_lasso',0,0,6,'failed',.2,'failure',error_type='ValueError',error_message='synthetic grammar failure detail')]
    with pytest.raises(EngineExecutionError) as captured:_refuse_partial_engine_degradation(records)
    saved=captured.value.run_records
    assert len(saved)==2 and saved[1]['error_message']=='synthetic grammar failure detail'
    assert saved[0]['expression']=='x0' and saved[1]['seed']==6
