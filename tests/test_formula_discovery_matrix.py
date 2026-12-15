"""Synthetic all-arms barrier and failure-accounting checks."""
import json
from pathlib import Path
import numpy as np
import pytest
from scripts import run_formula_discovery_evaluation_matrix as matrix
from scripts.reference_regression_predictive import fit_reference_regression
from hypothesis_mvp.pcpi.reference.basis import design_matrix
from hypothesis_mvp.pcpi.reference.expanded_formula_basis import compile_fixed_formula_support

@pytest.fixture
def manifest(tmp_path,monkeypatch):
    monkeypatch.setattr(matrix,'source_identity',lambda p:{'root':str(p)})
    monkeypatch.setattr(matrix,'runtime_identity',lambda:{'fixture':True})
    values={};roles={}
    for i,name in enumerate(('fit','selection','ID','OOD')):
        x=np.linspace(.2,2,80)[:,None]+.001*i;y=3*x[:,0]**2+.001*np.sin(13*x[:,0])
        path=tmp_path/f'{name}.npz';np.savez(path,X=x,y=y);values[name]=(x,y)
        roles[name]={'path':str(path),'row_ids':[f'{name}:{j}' for j in range(80)]}
    truth=tmp_path/'truth.json';truth.write_text(json.dumps({'expression':'3*t**2','input_symbols':['t']}))
    rows=[]
    for arm,expression in [('engine','x0'),('llm','99*x0**2')]:
        support=compile_fixed_formula_support(expression,1);x,y=values['fit']
        model=fit_reference_regression(design_matrix(x,support),y)
        pool=tmp_path/f'{arm}.json'
        pool.write_text(json.dumps({'components':{'candidate':{'support':support,'predictor':model.snapshot()}}}))
        rows.append({'task':'artificial','seed':1,'arm':arm,'pool':str(pool),'fit':roles['fit'],
            'selection':roles['selection'],'evaluation':{k:roles[k] for k in ('ID','OOD')},
            'generation_ids':roles['fit']['row_ids'],'truth_metadata':str(truth)})
    path=tmp_path/'manifest.json'
    m={'development_only':True,'arms':['engine','llm'],'primary_compare':['llm','engine'],
       'policy':{},'require_ood':True,'rows':rows}
    path.write_text(json.dumps(m));return path,m,truth

def test_prepare_never_loads_truth_or_response_arrays(manifest,tmp_path,monkeypatch):
    path,_,truth=manifest;original=matrix.io._read_json
    def safe_read(p):
        assert Path(p)!=truth
        return original(p)
    monkeypatch.setattr(matrix.io,'_read_json',safe_read)
    monkeypatch.setattr(np,'load',lambda *a,**k:pytest.fail('array read during preparation'))
    f=matrix.prepare(path,tmp_path/'freeze.json');matrix.verify(f)
    assert f['truth_before_all_top1_frozen'] is False

def test_execute_freezes_every_top1_before_truth_and_responses(manifest,tmp_path,monkeypatch):
    path,_,truth=manifest;freeze=tmp_path/'freeze.json';matrix.prepare(path,freeze)
    root=tmp_path/'run';original=matrix.io._read_json;reads=[]
    def guarded(p):
        if Path(p)==truth:
            assert (root/'ALL_TOP1_FROZEN.json').exists()
            assert len(list(root.glob('SELECTION_*.json')))==2
            reads.append('truth')
        return original(p)
    monkeypatch.setattr(matrix.io,'_read_json',guarded)
    r=matrix.execute(freeze,root)
    assert r['protocol_complete'] and len(reads)==2
    assert r['analysis']['task_mean_contrast']==1
    assert r['provider_calls']==r['predictive_refits']==0
    with pytest.raises(FileExistsError):matrix.execute(freeze,root)

def test_selection_failure_prevents_all_truth_reads(manifest,tmp_path,monkeypatch):
    path,_,truth=manifest;freeze=tmp_path/'freeze.json';matrix.prepare(path,freeze)
    original=matrix.select_top1;calls=[]
    def fail_second(**kwargs):
        calls.append(1)
        if len(calls)==2:raise FloatingPointError('fixture numerical failure')
        return original(**kwargs)
    read=matrix.io._read_json
    def guarded(p):
        assert Path(p)!=truth
        return read(p)
    monkeypatch.setattr(matrix.io,'_read_json',guarded);monkeypatch.setattr(matrix,'select_top1',fail_second)
    with pytest.raises(FloatingPointError):matrix.execute(freeze,tmp_path/'failed')
    assert not (tmp_path/'failed'/'ALL_TOP1_FROZEN.json').exists()
    assert json.loads((tmp_path/'failed'/'FAILURE.json').read_bytes())['aggregate_primary'] is None

def test_mismatched_arm_permissions_and_missing_arm_rejected(manifest,tmp_path):
    path,m,_=manifest;m=json.loads(json.dumps(m));m['rows'][1]['selection']['row_ids']=['other:'+str(i) for i in range(80)]
    path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='permissions'):matrix.prepare(path,tmp_path/'freeze.json')
    m['rows']=m['rows'][:1];path.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='missing'):matrix.prepare(path,tmp_path/'freeze.json')

def test_unknown_outcomes_form_bounds_not_deleted_rows():
    f={'arms':['E','L'],'primary_compare':['L','E'],'bootstrap_seed':1,'bootstrap_resamples':100}
    rows=[{'task':'t','seed':s,'arm':a,'result':{'primary_endpoint':value}}
        for s,a,value in [(1,'E',False),(1,'L',None),(2,'E',False),(2,'L',True)]]
    r=matrix.aggregate(f,rows)
    assert r['task_mean_contrast'] is None and r['task_mean_contrast_bounds']==[.5,1.]
    assert r['counts']['L']['unresolved']==1 and r['task_bootstrap_ci95'] is None

def test_parquet_truth_is_filtered_and_deferred_until_global_barrier(manifest,tmp_path,monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path,m,_=manifest
    source=tmp_path/'truth.parquet'
    pq.write_table(pa.table({'name':['artificial','other'],'expression':['3*t**2','unopened']}),source)
    for row in m['rows']:
        row['truth_metadata']={'path':str(source),'task':'artificial','input_symbols':['t']}
    path.write_text(json.dumps(m));original=pq.read_table;reads=[];root=tmp_path/'run'
    def guarded(*args,**kwargs):
        assert (root/'ALL_TOP1_FROZEN.json').exists()
        assert kwargs['columns']==['expression'] and kwargs['filters']==[('name','=','artificial')]
        reads.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(pq,'read_table',guarded)
    freeze=tmp_path/'freeze.json';matrix.prepare(path,freeze)
    assert not reads
    result=matrix.execute(freeze,root)
    assert result['protocol_complete'] and len(reads)==2
