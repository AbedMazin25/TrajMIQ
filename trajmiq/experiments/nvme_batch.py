#!/usr/bin/env python3
"""Paired refinement-only replay, using the existing validated Porto XY pack.

From the repository root: python3 -m trajmiq.experiments.nvme_batch --metric dtw \
    --pack results/trajmiq_ssd/porto.xy64 --out results/trajmiq_r4/nvme_dtw.json
Single live query; compare warm reference rows, synchronous direct reads, and
bounded concurrent direct reads from a persistent pool. No buffered fallback.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Barrier, get_ident
from time import perf_counter_ns
import argparse
import json
import mmap
import os
import random
import sys

from trajmiq.experiments import ssd_refine as base  # sets CPU-only / 1 compute thread
from trajmiq.experiments.ssd_refine import C, K, PAGE, POINT, ARMS, np

WORKERS = 8
SEED = 2021
MODES = ('ram', 'serial', 'pool')


def gather(reader, ids, starts, lengths, positions, dest, lo, hi):
    for i in range(lo, hi):
        nbytes = POINT * lengths[i]
        begin = POINT * positions[i]
        dest[begin:begin+nbytes] = reader(ids[i], POINT*starts[i], nbytes)
    return get_ident()


def concurrent(pool, readers, query, ids, offsets, params):
    t0 = perf_counter_ns()
    count = len(ids)
    starts = offsets[ids]
    lengths = offsets[ids+1] - starts
    cuts = np.empty(count+1, dtype=np.int64)
    cuts[0] = 0
    np.cumsum(lengths, out=cuts[1:])
    xy = np.empty((cuts[-1], 2), dtype=np.float64)
    args = (ids.tolist(), starts.tolist(), lengths.tolist(), cuts.tolist(), memoryview(xy).cast('B'))
    # Each task has its own aligned scratch space and writes to disjoint slots
    # in the original order. The caller does not touch xy until all tasks join.
    tasks = [pool.submit(gather, reader, *args, j*count//WORKERS, (j+1)*count//WORKERS)
             for j, reader in enumerate(readers)]
    threads = {t.result() for t in tasks}
    t1 = perf_counter_ns()
    distances = base.distances(query, xy, cuts, *params)
    top = ids[np.lexsort((ids, distances))[:K]]
    t2 = perf_counter_ns()
    return (dict(fetch=(t1-t0)/1e6, dp_top10=(t2-t1)/1e6, total_refine=(t2-t0)/1e6,
                 workers_used=len(threads)), xy, distances, top.tolist())


def replay(blocks, params, fd, offsets, queries, ram):
    rng = random.Random(SEED)
    rng.shuffle(blocks)
    extent = base.round_up(PAGE-1+max(int(offsets[i+1]-offsets[i]) for i in ram)*POINT)
    if extent*C*len(blocks)*len(ARMS) > 512 << 20:
        raise ValueError('Per-mode replay would exceed 512 MiB worst case')
    rows = []
    read_ram = lambda cid, start, length: ram[cid]
    with ExitStack() as stack:
        def new_reader():
            scratch = stack.enter_context(mmap.mmap(-1, extent))
            buf = stack.enter_context(memoryview(scratch))
            buf[:] = bytes(extent)
            return base.Direct(fd,buf)
        serial = new_reader()
        readers = [new_reader() for _ in range(WORKERS)]
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=WORKERS))
        barrier = Barrier(WORKERS, timeout=20)
        futures = [pool.submit(barrier.wait) for _ in readers]
        for task in futures:
            task.result()
        _, qid, _, req = blocks[0]
        base.timed(read_ram, queries[qid], req[ARMS[0]][0], offsets, params)
        before = base.read_bytes()
        for index,qid,truth,requests in blocks:
            arms = list(ARMS)
            rng.shuffle(arms)
            for arm in arms:
                ids, recorded = requests[arm]
                order = list(MODES)
                rng.shuffle(order)
                args = (queries[qid],ids,offsets,params)
                result = {}
                start_calls, start_bytes = serial.calls, serial.nbytes
                for mode in order:
                    if mode=='pool':
                        result[mode] = concurrent(pool, readers, *args)
                    else:
                        result[mode] = base.timed(serial if mode=='serial' else read_ram, *args)
                if serial.calls-start_calls!=C or any(r.calls!=(len(rows)+1)*((j+1)*C//WORKERS-j*C//WORKERS)
                                                    for j,r in enumerate(readers)):
                    raise ValueError('Wrong number of direct reads')
                if sum(r.nbytes for r in readers)!=serial.nbytes:
                    raise ValueError('Read traffic differs')
                ref = result['ram']
                for mode,(timing,x,d,top) in result.items():
                    if x.tobytes()!=ref[1].tobytes() or d.tobytes()!=ref[2].tobytes() or top!=recorded:
                        raise ValueError(f'Incorrect replay: {qid}, {arm}, {mode}')
                rows.append(dict(source_row=index, query_id=qid, arm=arm, order=order,
                                 ms={k:r[0] for k,r in result.items()}, top10_ids=ref[3],
                                 HR10=len(set(ref[3]).intersection(truth))/K, xy_bytes=ref[1].nbytes,
                                 direct_bytes_per_mode=serial.nbytes-start_bytes, calls_per_direct_mode=C))
        accounted = base.read_bytes()-before
        if accounted < 2*serial.nbytes:
            raise ValueError(f'Cannot substantiate direct traffic: {accounted} < {2*serial.nbytes}')
        io = dict(task_read_bytes=accounted, direct_bytes_per_mode=serial.nbytes,
                  calls_per_direct_mode=serial.calls, scratch_bytes_per_reader=extent)
    return rows,io


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metric',choices=base.METRIC_NAME_TO_ID,required=True)
    parser.add_argument('--pack',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not sys.platform.startswith('linux') or PAGE!=4096 or not hasattr(os,'O_DIRECT') or os.path.lexists(args.out):
        parser.error('Requires Linux with 4 KiB pages, O_DIRECT, and an unused output path')
    base.torch.set_num_threads(1)
    base.torch.set_num_interop_threads(1)
    base.nb.set_num_threads(1)
    if base.nb.config.DISABLE_JIT or base.nb.get_num_threads()!=1:
        raise RuntimeError('Expected single-threaded compiled distance kernel')
    blocks,needed,info = base.workload(None,args.metric,base.MAX_QUERIES)
    previous=json.loads((base.PROJECT/f'results/trajmiq_r3/ssd_{args.metric}.json').read_text())
    if previous['workload']['sha256']!=info['sha256'] or previous['queries']!=len(blocks):
        raise ValueError('Wrong source requests')
    with ExitStack() as stack:
        fd, offsets, queries, ram, storage = base.prepare(args.pack,False,stack,info,needed,[b[1] for b in blocks])
        for k in ('pack_bytes','raw_xy_bytes','offsets_sha256','page_bytes','transport','namespace'):
            if previous['storage'][k]!=storage[k]: raise ValueError('Unexpected storage: '+k)
        params = (base.METRIC_NAME_TO_ID[args.metric],*info['erp_gap'])
        rows,io = replay(blocks,params,fd,offsets,queries,ram)
    if len(rows)!=base.MAX_QUERIES*len(ARMS):raise ValueError('Incomplete replay')
    counts=[r['ms']['pool']['workers_used'] for r in rows]
    means={arm:{mode:float(np.mean([r['ms'][mode]['total_refine'] for r in rows if r['arm']==arm]))
                for mode in MODES} for arm in ARMS}
    report=dict(metric=args.metric, dataset='porto_1m', queries=len(blocks), C=C, k=K, seed=SEED,
                workload=info, storage=storage, io=io, io_workers=WORKERS, compute_threads=1,
                min_workers_used=min(counts), mean_refinement_ms=means, records=rows,
                protocol='One query at a time; same 250 ordered IDs in all modes; randomized mode and arm order. One aligned O_DIRECT preadv per candidate. Warm thread pool; dispatch, gather, join, exact FP64 scoring and top ten included; encoding/scanning excluded. No sorting or coalescing. Device caches and load uncontrolled.',
                verified='RAM, serial and concurrent XY bytes and binary64 distances identical. Every returned top ten equals recorded output.')
    args.out.parent.mkdir(exist_ok=True,parents=True)
    payload=json.dumps(report,allow_nan=False)
    with args.out.open('x') as f:f.write(payload)
    print('CONCURRENT REPLAY COMPLETE',args.metric,io,means,flush=True)


if __name__=='__main__':main()
