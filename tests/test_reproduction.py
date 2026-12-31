"""Run against an empty working directory, like a first-time reader."""
import json
from pathlib import Path
import subprocess
import sys
import pytest
from trajmiq.core.stage2 import _shared_gradient_cap


@pytest.mark.parametrize('ds',['geolife','tdrive'])
def test_prepare_creates_output_folder(tmp_path,ds):
    raw = tmp_path/'source'
    if ds=='geolife':
        file=raw/'010/Trajectory/sample.plt'
        content='header\n'*6+''.join(f'40.0,{116+i/1000},0,10,1,2008-02-02,10:{i:02d}:00\n' for i in range(24))
    else:
        file=raw/'1.txt'
        content=''.join(f'1,2008-02-02 10:{i:02d}:00,{116+i/1000},40.0\n' for i in range(24))
    file.parent.mkdir(parents=True)
    file.write_text(content)
    path=Path(__file__).resolve().parents[1]/'trajmiq'/'experiments'/f'prepare_{ds}.py'
    cmd=[sys.executable,'-I',str(path),'--root',str(raw),'--n_target','1']
    out=tmp_path/'data'/ds
    assert not out.exists()
    subprocess.run(cmd,cwd=tmp_path,check=True)
    assert (out/'trajs_10000.pkl').stat().st_size>0
    assert json.loads((out/'meta.json').read_text())['n_trajectories']==1


def test_control_budget_does_not_grow_with_device_memory():
    for gib in (11,14,24,48,96):
        assert _shared_gradient_cap(128,True,'cuda',gib*2**30)==128
        assert _shared_gradient_cap(192,True,'cuda',gib*2**30)==(144 if gib<14 else 192)
    assert _shared_gradient_cap(64,True,'cpu',0)==64
