"""Lazy indexed train-only role access on artificial HDF5."""
import h5py
import numpy as np
import pytest
from scripts import run_deficit_structural_repair as runner
from hypothesis_mvp.data.roles import DataRole

def test_prepare_hashes_without_array_access_then_load_restores_order(tmp_path,monkeypatch):
    path=tmp_path/'data.hdf5'
    with h5py.File(path,'w') as h:h.create_dataset('family/task/train',data=np.arange(24.).reshape(8,3))
    raw={'path':str(path),'dataset':'family/task/train','indices':[5,1,3],'row_ids':['5','1','3']}
    original=h5py.Dataset.__getitem__
    with monkeypatch.context() as patch:
        patch.setattr(h5py.Dataset,'__getitem__',lambda *a:pytest.fail('arrays opened during prepare'))
        bound=runner._bound_role(raw)
    ids,data=runner._load_role(bound,DataRole.VALIDATION)
    assert ids==('5','1','3')
    np.testing.assert_array_equal(data.y,[15,3,9])
    np.testing.assert_array_equal(data.X,[[16,17],[4,5],[10,11]])

@pytest.mark.parametrize('dataset',['family/task/test','family/task/ood','../task/train'])
def test_non_development_path_rejected_before_access(tmp_path,dataset):
    with pytest.raises(ValueError):runner._bound_role({'path':str(tmp_path/'missing.hdf5'),
        'dataset':dataset,'indices':[0],'row_ids':['0']})
