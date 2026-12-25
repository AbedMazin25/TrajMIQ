"""Test the public API without private checkpoints or stored measurements."""
import json
import numpy as np
import pytest
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.index import SharedIndex
from trajmiq.pipeline import read_csv
from trajmiq import recipes


@pytest.mark.parametrize('layout', ['residual','uniform'])
def test_query_matches_explicit_reconstruction(tmp_path,layout):
    rng = np.random.default_rng(24)
    vectors = rng.standard_normal((540,128)).astype('f')
    vectors[:,24:48] *= .001
    gates = {m:rng.uniform(.3,1.4,128).astype('f') for m in METRIC_NAMES}
    gates['hausdorff'][72:80] = 0
    idx = SharedIndex.fit(vectors,gates,512,layout)
    assert idx.codes.nbytes==16*len(vectors) and sum(idx.allocation)==16
    if layout=='residual':
        assert max(idx.allocation)>1 and min(idx.allocation)==0
    f = tmp_path/'index.npz'
    idx.save(f)
    saved = SharedIndex.load(f)
    decoded = np.broadcast_to(saved.shift,(len(vectors),16,8)).astype('d').copy()
    for slot,block in enumerate(saved.blocks):
        decoded[:,block] += saved.centers[slot,saved.codes[:,slot]]
    q = 535
    for m in METRIC_NAMES:
        dist = (((decoded.reshape(len(vectors),128)-vectors[q])*gates[m])**2).sum(axis=1)
        np.testing.assert_allclose(saved.scores(vectors[q],m),dist,rtol=1e-10,atol=1e-9)
        dist[q] = np.inf
        top = saved.search(vectors[q],m,50,exclude=q)
        np.testing.assert_array_equal(top,np.argsort(dist,kind='stable')[:50])
        assert q not in top
    # Changes after the training boundary must not affect books, mean or allocation.
    vectors[512:] += 100
    other = SharedIndex.fit(vectors,gates,512,layout)
    for key in ('centers','blocks','shift'):
        np.testing.assert_array_equal(getattr(saved,key),getattr(other,key))
    np.testing.assert_array_equal(saved.codes[:512],other.codes[:512])


def test_stable_ties_and_exclusion():
    idx=SharedIndex(np.zeros((5,16),dtype='u1'),np.arange(16),np.zeros((16,256,8)),
                    np.zeros((16,8)),np.ones((4,16,8)))
    assert list(idx.search(np.zeros(128),'dtw',depth=3,exclude=1))==[0,2,3]
    with pytest.raises(ValueError):
        idx.search(np.zeros(128),'dtw',depth=5,exclude=1)


def test_csv_order_and_validation(tmp_path):
    path=tmp_path/'example.csv'
    path.write_text('trip_id,lon,lat\na,1,2\nb,3,4\na,5,6\nb,7,8\n')
    ids,trips=read_csv(path)
    assert ids==['a','b'] and trips[0].tolist()==[[1,2],[5,6]]
    path.write_text('trip_id,lon,lat\na,nan,2\na,5,6\n')
    with pytest.raises(ValueError):
        read_csv(path)


@pytest.mark.parametrize('ds',recipes.DATASETS)
def test_paper_plans(ds,tmp_path,capsys,monkeypatch):
    from argparse import Namespace
    monkeypatch.chdir(tmp_path)
    recipes.paper(Namespace(dataset=ds,seed=2021,workers=2,dry_run=True,source=tmp_path/'input'))
    cmd=capsys.readouterr().out
    assert cmd.index('trajmiq.check_data') < cmd.index('--mode stage1') < cmd.index('--mode stage2_shared')
    assert cmd.count('compute_distances') == (0 if ds=='porto_1m' else 4)
    assert '--n-layers 6' in cmd and '--s1-epochs 65' in cmd and '--s2-epochs 36' in cmd
    assert not list(tmp_path.iterdir())
