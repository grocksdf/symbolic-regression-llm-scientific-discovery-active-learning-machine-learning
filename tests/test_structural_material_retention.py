import numpy as np
import pytest

from scripts.structural_material_retention import (
    material_inventory,coverage,choose_mse,choose_random,choose_diverse,native_portfolio,
    DIVERSITY_CAPACITY_METHOD,
)
from hypothesis_mvp.data.roles import RoleDataset,DataRole


def c(identifier,expression,mse=0.):
    return {'id':identifier,'expression':expression,'selection_mse':mse,'source':'anchor:a',
            'source_group':'E0','materials':material_inventory(expression,('x0','x1'))}


def test_variables_constants_and_primitive_presence_do_not_cover_compound():
    reference=material_inventory('sin(x0*x1)+x0**2',('x0','x1'),truth=True)
    primitive=[c('a','sin(x0)'),c('b','x1')]
    assert not coverage(reference,primitive,['a','b'])['joint_key_materials']
    assert not material_inventory('x0',('x0','x1'))['required_keys']
    assert not material_inventory('1',('x0','x1'))['required_keys']


def test_joint_coverage_can_be_spread_over_multiple_incomplete_formulas():
    reference=material_inventory('sin(x0*x1)+x0**2',('x0','x1'),truth=True)
    rows=[c('a','sin(x0*x1)'),c('b','x0**2')]
    result=coverage(reference,rows,['a','b'])
    assert result['joint_key_materials'] and not result['full_topology_hit']
    assert coverage(reference,rows,['b'])['material_fraction'] < 1.


def test_variable_mapping_and_parameters_are_not_physical_equality():
    assert material_inventory('sin(2*x0+x1)',('x0','x1'))['full_topology']!=material_inventory(
        'sin(2*x1+x0)',('x0','x1'))['full_topology']
    first=material_inventory('sin(2*x0)',('x0','x1'))
    other=material_inventory('sin(3*x0)',('x0','x1'))
    assert first['materials'][0]['canonical']!=other['materials'][0]['canonical']


def test_capacity_and_random_replay_and_competition_missing():
    rows=[c(str(i),f'x0**{i+1}',float(i)) for i in range(5)]
    assert choose_mse(rows,4)==['0','1','2','3']
    assert choose_random(rows,4,42)==choose_random(list(reversed(rows)),4,42)
    with pytest.raises(ValueError,match='incomplete'):
        choose_diverse(rows,4,[],'refit_min_rms')


def test_native_portfolio_rejects_full_pool_without_silent_subset():
    x=np.linspace(.2,2.,20)[:,None]
    fit=RoleDataset(DataRole.DEVELOPMENT,x,np.sin(x[:,0]))
    rows=[{'id':str(i),'source':'engine:pysr','source_group':'E0','expression':e}
          for i,e in enumerate(['x0','x0**2','x0**3','sin(x0*x0)'])]
    with pytest.raises(ValueError):
        native_portfolio(rows,fit,x[:4],1,DIVERSITY_CAPACITY_METHOD,4)

def test_runner_retains_equal_capacity_without_reference_reader():
    from scripts.run_structural_material_audit import select
    x=np.column_stack((np.linspace(.3,2.,60),np.linspace(.2,1.,60)**2))
    y=x[:,0]+x[:,1]+.01*np.sin(x[:,0])
    fit=RoleDataset(DataRole.DEVELOPMENT,x,y)
    selection=RoleDataset(DataRole.VALIDATION,x+.01,y+.015)
    rows=[c(str(i),e,float(i)) for i,e in enumerate(
        ['x0','x1','x0**2','x1**2','sin(x0*x1)'])]
    result,cost=select(rows,fit,selection,20)
    for method in ('mse_top4','random4','prediction_diversity','h1_competition'):
        assert result[method]['status']=='retained'
        assert len(result[method]['ids'])==len(set(result[method]['ids']))==4
    assert result['native_portfolio']['status']=='unknown'
    assert cost['development_h1']['pair_count']==10

def test_full_runner_freezes_every_selection_before_reference(tmp_path,monkeypatch):
    import h5py
    import json
    from scripts import run_structural_material_audit as runner
    path=tmp_path/'data.h5'
    rng=np.random.default_rng(55)
    x=rng.uniform(.1,2,(40,2))
    with h5py.File(path,'w') as handle:
        handle['task/train']=np.column_stack([x[:,0]*x[:,1],x])
    blocks=[{'task':'lsr_transform/task','seed':seed,'dataset':'task/train',
             'indices':{'fit':list(range(20)),'selection':list(range(20,40))}}
            for seed in (1,2)]
    frozen={'blocks':blocks,'hdf5':str(path)}
    manifest=tmp_path/'freeze.json'
    manifest.write_text(json.dumps(frozen))
    out=tmp_path/'run'
    monkeypatch.setattr(runner,'prepare',lambda:frozen)
    def pool(i,fit,selection,width):
        rows=[c(str(j),e,float(j)) for j,e in enumerate(['x0','x1','x0*x1','sin(x0*x1)'])]
        for r in rows:r.update(state='eligible',retention_status='selectable')
        return rows,rows
    monkeypatch.setattr(runner,'build_pool',pool)
    monkeypatch.setattr(runner,'select',lambda *args:(
        {m:{'status':'retained','ids':['0','1','2','3']} for m in runner.METHODS},{}))
    monkeypatch.setattr(runner,'archived_bank_retention',lambda *args:{'status':'unknown','reason':'fixture'})
    original=runner.read
    def guarded(path):
        if path==runner.H1/'REFERENCE_COVERAGE.json':
            assert (out/'ALL_RETENTION_FROZEN.json').exists()
            assert len(list(out.glob('coordinate_*_FROZEN.json')))==2
            return [{'task':b['task'],'seed':b['seed'],'candidates':[{'assessment':{'topology_match':False}}]}
                    for b in blocks]
        return original(path)
    monkeypatch.setattr(runner,'read',guarded)
    class Table:
        def to_pylist(self):
            assert (out/'ALL_RETENTION_FROZEN.json').exists()
            return [{'symbols':['y','x0','x1'],'expression':'sin(x0*x1)'}]
    monkeypatch.setattr(runner.pq,'read_table',lambda *a,**k:Table())
    runner.execute(manifest,out)
    result=original(out/'RESULT.json')
    assert result['stratum_counts']=={'no_hit61':2}
    assert result['summary']['methods']['mse_top4']['known_coordinates']==2
    assert all(r['evaluations']['mse_top4']['full_topology_hit'] for r in result['rows'])

def test_native_enumeration_budget_checked_before_constructing_portfolios():
    x=np.linspace(.2,2.,20)[:,None]
    fit=RoleDataset(DataRole.DEVELOPMENT,x,x[:,0])
    rows=[{'id':str(i),'source':'engine:pysr','source_group':'E0','expression':'x0'}
          for i in range(22)]
    with pytest.raises(ValueError,match='enumeration upper bound'):
        native_portfolio(rows,fit,x[:4],1,DIVERSITY_CAPACITY_METHOD,4)
