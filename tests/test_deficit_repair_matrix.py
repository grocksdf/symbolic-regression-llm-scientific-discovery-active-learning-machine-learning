"""Synthetic global barrier, failure and paired aggregation checks."""
import json
from dataclasses import asdict
import numpy as np
import pytest
from scripts import run_deficit_repair_matrix as matrix
from scripts.deficit_structural_repair import RepairLoopConfig
from scripts.run_regional_structural_matrix import write
from scripts.run_deficit_structural_repair import _load_role
from hypothesis_mvp.data.roles import DataRole


@pytest.mark.parametrize('failure',[False,True])
def test_matrix_barrier_shared_budget_and_terminal_failure(tmp_path,monkeypatch,failure):
    blocks=[]
    for task in ('a','b','c','d'):
        for seed in (3301,3302):
            data={}
            for role in ('fit','reporting',*matrix.single.CYCLE_ROLES):
                entries=[]
                for cycle in range(1 if role in ('fit','reporting') else 2):
                    path=tmp_path/f'{task}_{seed}_{role}_{cycle}.npz'
                    np.savez(path,X=np.ones((2,1)),y=np.ones(2))
                    entries.append({'path':str(path),'sha256':matrix.hash_file(path),
                        'row_ids':[f'{role}:{cycle}:{i}' for i in range(2)]})
                data[role]=entries[0] if role in ('fit','reporting') else entries
            blocks.append({'task':task,'seed':seed,'E0':[{'expression':'x0'}],
                'config':asdict(RepairLoopConfig(seed=seed,tested_mixture_count=48)),
                'provider':{},'data':data})
    freeze=tmp_path/'freeze.json'
    write(freeze,{'blocks':blocks,'shared_input_bytes':8388608})
    monkeypatch.setattr(matrix,'verify',lambda f:None)
    budgets=[];generated=[];reported=[]
    monkeypatch.setattr(matrix.single,'_make_runtime',lambda p,n,c,b:budgets.append(b) or object())
    def fake_loop(**kw):
        index=len(generated);generated.append(index)
        if failure and index==4:raise FloatingPointError('fixture failure')
        kw['output_root'].mkdir(parents=True)
        write(kw['output_root']/'FINAL_BANK_FROZEN.json',{'fixture':index})
        for c in (0,1):
            for role in matrix.single.CYCLE_ROLES:kw['read_cycle'](c,role)
        with pytest.raises(ValueError,match='barrier'):kw['read_reporting']()
        class Capability:
            def finalize(self):
                assert len(generated)==24
                kw['read_reporting']();reported.append(index)
                return {'reporting_log_score_gain':float(index%3)}
        return Capability()
    monkeypatch.setattr(matrix,'run_repair_loop',fake_loop)
    root=tmp_path/'run'
    if failure:
        with pytest.raises(FloatingPointError):matrix.execute(freeze,root)
        assert not reported and not (root/'GENERATION_FROZEN.json').exists()
        assert json.loads((root/'MATRIX_FAILURE.json').read_bytes())['aggregate_primary'] is None
    else:
        result=matrix.execute(freeze,root)
        assert len(reported)==24 and result['protocol_complete']
        assert result['contrasts']['deficit_minus_local']['task_mean']==1
        assert result['contrasts']['deficit_minus_deficit_static']['task_mean']==-1
    assert len({id(b) for b in budgets})==1
