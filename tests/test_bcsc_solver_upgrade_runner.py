import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from hypothesis_mvp.discovery import bcsc_solver_upgrade as c,r2_structural_analysis as r
import bcsc_external_solver_worker as worker
import run_bcsc_solver_upgrade as runner
from run_r2_structural_analysis import file_hash,write


def req(mode='bank'):
    X=np.arange(1.,7.)[:,None]; y=X[:,0]+X[:,0]**(1/3)
    return {'backend':'pysr','objective':mode,'X':X.tolist(),'y':y.tolist(),'a':X[:,0].tolist(),'b':[1.]*len(y),
        'bank_logp':[-2.]*len(y),'sigma':1.,'alpha':.2,'seed':4,'limits':{'max_evals':400,'niterations':4,'populations':2,'population_size':10,'ncycles_per_iteration':10,'maxsize':15},
        'binary':['+','-','*','/'],'unary':['square','positive_cbrt'],'export_cap':5,'node_cap':40}


def fake_reply(q):
    X,y,a,b,lp=c.validate_request(q);expr='x0**(1/3)';z=r.evaluate(expr,X)
    return {'request_hash':r.digest(q),'metadata':{'test_double':True},'candidates':[{'expression':expr,'prediction':z.tolist(),'search_loss':c.objective(y,z,a,b,lp,q['sigma'],q['alpha'],q['objective'])}]}


@pytest.mark.parametrize('mode',['bank','ordinary'])
def test_pysr_worker_passes_exact_objective_and_no_extra_features(mode):
    q=req(mode);X,y,a,b,lp=c.validate_request(q)
    class Fake:
        def __init__(self,**opts):
            assert opts['loss_function']==c.julia_loss(q)
            assert opts['precision']==64 and opts['batching'] is False and opts['parallelism']=='serial'
            assert opts['max_evals']==400
            assert opts['tournament_selection_n']==9
        def fit(self,XX,yy,variable_names):
            np.testing.assert_array_equal(XX,X);np.testing.assert_array_equal(yy,y);assert variable_names==['x0']
            self.equations_=pd.DataFrame({'complexity':[4,1],'loss':[0.,1.]})
        def sympy(self,index):return 'x0**(1/3)' if index==0 else 'x0'
        def predict(self,XX,index):return r.evaluate(self.sympy(index),XX)
    reply=worker.solve_pysr(q,regressor_class=Fake)
    assert reply['request_hash']==r.digest(q) and len(reply['candidates'])==2
    assert reply['candidates'][0].get('error') # wrong loss, no silent admission
    assert not reply['candidates'][1].get('error')
    assert reply['metadata']['actual_expression_evaluations'] is None


def manifest(tmp,arms=('pysr_ordinary','pysr_bank')):
    rng=np.random.default_rng(3);coords=[]
    for seed in (1,2):
        v={'id':str(seed),'task':'synthetic','seed':seed,'bank_id':f'bank-{seed}','parent_expression':'x0','bank_expression':'x0',
           'templates_source_role':'fit_only','templates':[{'id':'t','expression':'x0+H0','variables':[0],'max_nodes':30}]}
        for role in ('fit','calibration','selection','diagnosis'):
            X=rng.uniform(.5,4,(24,1));x=X[:,0];y=x+x**(1/3);p=tmp/f'{seed}_{role}.npz'
            np.savez(p,X=X,y=y,bank_prediction=x,parent_prediction=x,bank_logpdf=r.logpdf(y,x,1.),sample_ids=np.array([f'{seed}:{role}:{i}' for i in range(len(y))]))
            v[role]={'path':p.name,'sha256':file_hash(p)}
        coords.append(v)
    spec={'data_provenance':'frozen_development_only','bank_prediction_provenance':'synthetic','coordinates':coords,'arms':list(arms),
          'comparisons':[[arms[-1],arms[0]]],'solver_settings':{'max_templates':1},'config':{'proposal_cap':4,'max_input_points':20,'grammar_attempt_cap':16}}
    mp=tmp/'MATRIX.json';write(mp,spec);return mp


def test_matrix_all_generation_freezes_before_diagnosis(tmp_path,monkeypatch):
    mp=manifest(tmp_path);out=tmp_path/'out';original=runner.load_block
    def load(spec,role,bank_id,root):
        if role=='diagnosis':
            assert (out/'ALL_SELECTIONS_FROZEN.json').is_file()
            assert len(list(out.glob('coordinate_*/SELECTIONS_FROZEN.json')))==2
        return original(spec,role,bank_id,root)
    monkeypatch.setattr(runner,'load_block',load)
    result=runner.execute(mp,out,external_override=fake_reply)
    assert result['test_backend_override'] is True and result['registered_coordinates']==2
    assert all(v['paired_coordinates']==2 for v in result['comparisons'].values())
    assert all(v['status']=='DEVELOPMENT_ONLY' for v in result['coordinates'])
    with pytest.raises(FileExistsError):runner.execute(mp,out,external_override=fake_reply)


def test_matrix_keeps_missing_coordinate_in_denominator(tmp_path):
    mp=manifest(tmp_path);spec=json.loads(mp.read_text());spec['coordinates'][0]['fit']['sha256']='wrong';mp.write_text(json.dumps(spec))
    result=runner.execute(mp,tmp_path/'out',external_override=fake_reply)
    assert result['coordinates'][0]['status']=='generation_failure'
    for v in result['comparisons'].values():
        assert v['registered_coordinates']==2 and v['paired_coordinates']==1 and not v['full_matrix_estimable'] and v['complete_tasks']==0


def test_checkpoint_must_be_explicitly_trusted(tmp_path):
    q={**req('ordinary'),'backend':'sr4mdl','limits':{'n_iter':2,'child_num':2,'n_playout':2,'d_playout':2,'max_len':10}}
    with pytest.raises(ValueError,match='trusted checkpoint'):worker.solve_sr4mdl(q,tmp_path,tmp_path/'weights','bad','bad','cpu')


def test_source_fingerprint_and_no_unregistered_backend(tmp_path):
    s=tmp_path/'sr4mdl'/'search';s.mkdir(parents=True);p=s/'mcts.py';p.write_text('x=1')
    a=worker.source_sha(tmp_path);p.write_text('x=2');assert worker.source_sha(tmp_path)!=a
    with pytest.raises(ValueError):runner.make_external({'mock':{}},tmp_path)


def test_manifest_conversion_does_not_load_data(tmp_path):
    import sys
    from prepare_bcsc_solver_manifest import prepare
    mp=manifest(tmp_path);s=json.loads(mp.read_text());s['bcsc_settings']={'backend':'grammar','r2_arm':'grammar_parent','max_templates':1};mp.write_text(json.dumps(s))
    (tmp_path/'1_diagnosis.npz').unlink()  # conversion must not read any NPZ
    out=prepare(mp,tmp_path/'new.json',pysr_python=sys.executable,include_grammar=True)
    assert out['solver_settings']['r2_arm']=='grammar_parent' and 'bcsc_grammar' in out['arms']
    assert Path(out['coordinates'][0]['diagnosis']['path']).is_absolute()


def test_post_freeze_topology_labels_keep_unknown(tmp_path):
    import score_bcsc_solver_topology as t
    mp=manifest(tmp_path);out=tmp_path/'out';runner.execute(mp,out,external_override=fake_reply)
    q=t.prepare(out,tmp_path/'request.json')
    assert q['items'] and len(q['coordinates'])==2
    labels={'request_hash':q['request_hash'],'evaluator_identity':'TEST_DOUBLE_NOT_TRUTH',
            'reference_applicability':{v['id']:True for v in q['coordinates']},
            'labels':[{'label_id':item['label_id'],'hit':None if item['arm']=='pysr_bank' else False} for item in q['items']]}
    write(tmp_path/'labels.json',labels)
    res=t.score(tmp_path/'request.json',tmp_path/'labels.json',tmp_path/'topology.json')
    primary=res['comparisons']['pysr_bank_minus_pysr_ordinary/fitted_pool'];assert primary['full_task_equal_effect'] is None and primary['identification_bounds']==[0.,1.]


def test_actual_worker_missing_dependency_records_failure(tmp_path):
    # A deliberately missing interpreter is rejected before any historical data opens.
    with pytest.raises(FileNotFoundError):runner.make_external({'pysr':{'python':str(tmp_path/'absent.exe')}},tmp_path)


@pytest.mark.parametrize('stderr', ['Julia startup failed', b'Julia startup failed'])
def test_worker_timeout_reports_first_diagnostic(tmp_path, monkeypatch, stderr):
    import sys

    def time_out(command, **kwargs):
        raise runner.subprocess.TimeoutExpired(command, kwargs['timeout'], stderr=stderr)

    monkeypatch.setattr(runner.subprocess, 'run', time_out)
    solve = runner.make_external({'pysr': {'python': sys.executable, 'timeout_seconds': 1}}, tmp_path)
    with pytest.raises(RuntimeError, match='timed out after 1.0 seconds: Julia startup failed'):
        solve(req())
