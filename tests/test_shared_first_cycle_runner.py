"""Registration tests using artificial files and mocked source identities."""
import json
from pathlib import Path
import pytest
from test_deficit_repair_runner import manifest
from scripts import run_shared_first_cycle_matrix as runner

def setup_manifest(manifest,tmp_path,monkeypatch):
    path,b=manifest;b['config']={'seed':7,'tested_mixture_count':3}
    path.write_text(json.dumps(b))
    matrix=tmp_path/'matrix.json'
    matrix.write_text(json.dumps({'development_only':True,'blocks':[
        {'task':'synthetic','seed':7,'manifest':str(path)}],'shared_input_bytes':65536}))
    monkeypatch.setattr(runner,'source_identity',lambda p:{'root':str(p)})
    monkeypatch.setattr(runner,'runtime_identity',lambda:{'fixture':True})
    return matrix,path,b

def test_prepare_verify_never_opens_arrays_or_provider(manifest,tmp_path,monkeypatch):
    matrix,_,_=setup_manifest(manifest,tmp_path,monkeypatch)
    monkeypatch.setattr(runner.single.np,'load',lambda *a,**k:pytest.fail('response read'))
    f=runner.prepare(matrix,tmp_path/'freeze.json')
    runner.verify(json.loads((tmp_path/'freeze.json').read_bytes()))
    assert f['maximum_logical_calls']==9 and f['history_exposure']=='masked_in_both_branches'
    with pytest.raises(FileExistsError):runner.prepare(matrix,tmp_path/'freeze.json')

@pytest.mark.parametrize('bad', ['multiplicity','target_binding','feedback'])
def test_invalid_interventions_rejected(manifest,tmp_path,monkeypatch,bad):
    matrix,path,b=setup_manifest(manifest,tmp_path,monkeypatch)
    if bad=='multiplicity':b['config']['tested_mixture_count']=2
    elif bad=='target_binding':b['config']['bind_diagnostic_targets']=True
    else:b['config']['feedback']=False
    path.write_text(json.dumps(b))
    with pytest.raises(ValueError):runner.prepare(matrix,tmp_path/'freeze.json')

def test_changed_inputs_stop_before_loading_data(manifest,tmp_path,monkeypatch):
    matrix,_,b=setup_manifest(manifest,tmp_path,monkeypatch)
    freeze=tmp_path/'freeze.json';runner.prepare(matrix,freeze)
    Path(b['data']['reporting']['path']).write_bytes(b'changed')
    with pytest.raises(ValueError):runner.execute(freeze,tmp_path/'run')
    assert not (tmp_path/'run').exists()
