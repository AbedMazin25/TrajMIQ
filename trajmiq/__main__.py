"""Command-line interface for training and querying TrajMIQ."""
import argparse
import os
from pathlib import Path
import sys
import sysconfig


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return n


def runtime():
    # Mac wheels of Faiss and PyTorch can bundle separate OpenMP runtimes.
    # Select a single runtime before importing either library. No shell setup is needed.
    if sys.platform == 'darwin':
        lib = Path(sysconfig.get_path('purelib'))/'torch/lib'
        if (lib/'libomp.dylib').is_file() and os.environ.get('TRAJMIQ_MAC_INIT') != '1':
            env = dict(os.environ,TRAJMIQ_MAC_INIT='1',DYLD_LIBRARY_PATH=str(lib))
            os.execve(sys.executable,[sys.executable,'-m','trajmiq',*sys.argv[1:]],env)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS'):
        os.environ.setdefault(key,'1')


def main():
    parser = argparse.ArgumentParser(prog='trajmiq', description='Train an encoder, build a shared index and search trajectories.')
    sub = parser.add_subparsers(dest='command',required=True)
    for cmd, help_text in [('demo','Train from scratch on 480 generated trips'),('fit','Train from scratch on your CSV')]:
        p = sub.add_parser(cmd,help=help_text)
        if cmd=='fit':
            p.add_argument('--csv',type=Path,required=True,help='CSV with trip_id,lon,lat in traversal order')
        else:
            p.set_defaults(csv=None)
        p.add_argument('--out',type=Path,default=Path('runs')/cmd,help='New output folder')
        p.add_argument('--layout',choices=['residual','uniform'],default='residual')
        p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
        p.add_argument('--pretrain-epochs',type=positive,default=1)
        p.add_argument('--rank-epochs',type=positive,default=1)
        p.add_argument('--seed',type=int,default=2021)
        p.add_argument('--queries',type=positive,default=8,help='How many held-out queries to evaluate exhaustively')
    p = sub.add_parser('query',help='Reload the trained encoder, search the codes and rerank candidates')
    p.add_argument('--run',type=Path,default=Path('runs/demo'))
    src = p.add_mutually_exclusive_group()
    src.add_argument('--id',help='Existing trip ID; defaults to first test trip, excludes self')
    src.add_argument('--csv',type=Path,help='One new trip, with header trip_id,lon,lat')
    p.add_argument('--k',type=positive,default=10)
    p.add_argument('--depth',type=positive,default=50)
    p.add_argument('--measure',choices=['all','hausdorff','dtw','frechet','erp'],default='all')
    p = sub.add_parser('paper',help='Build and train a full paper configuration from raw data')
    p.add_argument('dataset',choices=['geolife','tdrive','porto','porto_1m'])
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--workers',type=positive,default=4)
    p.add_argument('--seed',type=int,default=2021)
    p.add_argument('--dry-run',action='store_true',help='Print exact commands without running them')
    args = parser.parse_args()
    runtime()
    try:
        if args.command=='paper':
            from .recipes import paper
            paper(args)
        else:
            from .pipeline import query,train
            if args.command=='query':
                query(args)
            else:
                train(args)
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        parser.error(str(e))


if __name__=='__main__':
    main()
