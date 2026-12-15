import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from r2_e2e_worker import export_tree,export_ranked
from run_r2_structural_analysis import execute,load_block

class Node:
    def __init__(self,value,*children):self.value=value;self.children=children;self.params=SimpleNamespace(use_abs=False)
    def infix(self):return self.value


def test_tree_feature_mapping_and_upstream_consistency():
    tree=Node('add',Node('x_0'),Node('pow3',Node('x_1')))
    wrap=SimpleNamespace(nodes=[tree],infix=lambda:'wrapped')
    class Regressor:
        top_k_features=[[2,0]]
        model=SimpleNamespace(env=SimpleNamespace(simplifier=SimpleNamespace(tree_to_numexpr_fn=lambda t:lambda X:(X[:,0]+X[:,1]**3)[:,None])))
        def retrieve_tree(self,**kwargs):return [{'predicted_tree':wrap,'relabed_predicted_tree':None}]
    X=np.arange(30,dtype=float).reshape(10,3)
    rows,n=export_ranked(Regressor(),X,10)
    assert n==1 and rows[0]['max_abs_export_difference']==0
    assert 'x2' in rows[0]['expression'] and 'x0' in rows[0]['expression']
    with pytest.raises(ValueError):export_tree(SimpleNamespace(nodes=[tree,tree]),3)
    with pytest.raises(ValueError):export_tree(Node('unsafe',Node('x_0')),3)


def test_runner_freezes_all_and_pairs(tmp_path,monkeypatch):
    import run_r2_structural_analysis as runner
    def file(p):return {'path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    coordinates=[]
    for k in range(2):
        x=np.linspace(.2,5,100)+k*.003;y=x+x**2
        f=tmp_path/f'f{k}.npz';d=tmp_path/f'd{k}.npz';mask=np.arange(len(x))%4!=0
        for p,m in [(f,mask),(d,~mask)]:np.savez(p,X=x[m,None],y=y[m],bank_prediction=x[m],sample_ids=np.array([f'{k}:{i}' for i in np.flatnonzero(m)]))
        coordinates.append({'id':str(k),'task':'square','seed':k,'bank_id':f'b{k}','fit':file(f),'diagnosis':file(d),'bank_expression':'x0'})
    m=tmp_path/'manifest.json';m.write_text(json.dumps({'data_provenance':'frozen_development_only','bank_prediction_provenance':'synthetic known function','arms':['grammar_integer','grammar_mixed'],'coordinates':coordinates}),encoding='utf8')
    original=runner.load_block
    def check(s,role,bank_id,root):
        if role=='diagnosis':assert (tmp_path/'out'/'ALL_SELECTIONS_FROZEN.json').exists()
        return original(s,role,bank_id,root)
    monkeypatch.setattr(runner,'load_block',check)
    r=execute(m,tmp_path/'out');assert r['coordinate_count']==2 and r['paired_comparisons']['grammar_mixed']['matched']==2
    with pytest.raises(FileExistsError):execute(m,tmp_path/'out')


def test_npz_forbidden_and_hash(tmp_path):
    p=tmp_path/'f.npz';x=np.arange(5.)
    np.savez(p,X=x[:,None],y=x,bank_prediction=x,sample_ids=np.array(list('abcde')),reference_formula='x0')
    spec={'path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    with pytest.raises(ValueError,match='NPZ fields'):load_block(spec,'fit','b',tmp_path)
    spec['sha256']='wrong'
    with pytest.raises(ValueError,match='hash'):load_block(spec,'fit','b',tmp_path)
