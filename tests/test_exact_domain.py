import numpy as np
import pytest
from trajmiq.core.exact_bnb import PackedSTRTreeIndex


def test_all_external_rows_are_eligible():
    xy=np.array([[0.,0.],[1.,0.],[2.,0.],[3.,0.]])
    for n in (1,3):
        idx=PackedSTRTreeIndex(xy,np.arange(5),n,'hausdorff')
        answers,_,_=idx.query_batch_exact(np.array([3]),k_top=n,n_threads=1)
        assert answers.tolist()==[list(range(n-1,-1,-1))]
        with pytest.raises(ValueError):idx.query_batch_exact(np.array([-1]),k_top=1)
        with pytest.raises(ValueError):idx.query_batch_exact(np.array([4]),k_top=1)
        with pytest.raises(ValueError):idx.query_batch_exact(np.array([3]),init_cands_batch=np.zeros((2,4)))


def test_reject_unsupported_inputs():
    bank=np.zeros((3,2)); off=np.arange(4)
    idx=PackedSTRTreeIndex(bank,off,3,'erp',train_end=3)
    for x in [np.full((2,2),np.nan),np.full((1,2),1e7),np.ones((2001,2)),np.empty((0,2))]:
        with pytest.raises(ValueError):idx.query_single(x,k_top=1)
        with pytest.raises(ValueError):PackedSTRTreeIndex(x,np.array([0,len(x)]),1,'hausdorff')
    with pytest.raises(ValueError):PackedSTRTreeIndex(bank,off,3,'erp',gx=np.nan)
    with pytest.raises(ValueError):PackedSTRTreeIndex(bank,off,3,'erp',fanout=1)
    with pytest.raises(ValueError):idx.query_single(bank,k_top=3,exclude_id=0)
