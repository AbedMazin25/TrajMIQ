#!/usr/bin/env python3
"""Replay only C250 fetch + exact refinement, serially, on Linux (from the repository root).

    python -m trajmiq.experiments.ssd_refine --metric dtw --queries 25 \
        --pack results/trajmiq_ssd/porto.xy64 --build-pack --out results/trajmiq_ssd/dtw.json

Omit --build-pack to reuse the file for another metric. --requests FILE overrides
unique discovery in results/trajmiq_phasea/. Build is a one-time sequential pass;
otherwise only the offsets, normalizer training prefix and selected original rows
are needed from the uncompressed Porto NPZ. No ANN/model, GT scan or cache flush.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import mmap
import os
from pathlib import Path
import random
import re
import shutil
import stat
import struct
import sys
from time import perf_counter_ns
import zipfile

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for var in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import numba as nb
import numpy as np
import torch

PROJECT = Path.cwd()
from trajmiq.core.constants import METRIC_NAME_TO_ID
from trajmiq.core.exact_bnb import metric2d_ieee
from trajmiq.core.preprocess import IsotropicNormalizer, RawTrajectoryCorpus

SOURCE = PROJECT / "data/porto_1m/packed_trajs.npz"
N, TRAIN, C, K = 1_000_000, 50_000, 250, 10
ARMS = tuple(name + "_refine_C250" for name in
             ("Shared", "PQ16", "OPQ16_PQ16", "IVFPQ16", "HNSW32_ef256"))
PAGE, POINT = mmap.PAGESIZE, 16  # two little-endian float64 coordinates
MAX_QUERIES = 25


def check_ids(ids, count, qid):
    if (not isinstance(ids, list) or len(ids) != count
            or any(type(i) is not int or not 0 <= i < N or i == qid for i in ids)
            or len(set(ids)) != count):
        raise ValueError(f"Expected {count} distinct non-self IDs for {qid}")


def workload(path, metric, count):
    if path is None:
        paths = sorted((PROJECT / "results/trajmiq_phasea").glob(f"requests*{metric}.json"))
        if len(paths) != 1:
            raise ValueError(f"Found {len(paths)} request files for {metric}; specify --requests FILE")
        path = paths[0]
    if not path.is_file() or path.stat().st_size > 64 << 20:
        raise ValueError(f"Missing or oversized matched request file: {path}")
    raw = path.read_bytes()
    doc = json.loads(raw)
    expected = dict(dataset="porto_1m", metric=metric, n_db=N, train_range_half_open=[0, TRAIN],
                    k=K, C=C, batch_size=1, device="cpu", seed=2021, pq_bytes=16)
    if (any(doc[key] != value for key, value in expected.items()) or doc["self_excluded"] is not True
            or not doc["preproc_hash"].startswith("e2175191")):
        raise ValueError(f"Not a matching Porto-1M C250 workload: {path}")
    qids, order, methods = doc["query_ids"], doc["paired_order"], doc["methods"]
    nq = len(qids)
    check_ids(qids, nq, None)
    if (not count <= nq <= 200 or nq != doc["queries"] or qids != list(range(N - nq, N))
            or len(doc["gt_top10_ids"]) != nq or len(order) != nq * doc["repeats"]):
        raise ValueError("Wrong query/GT universe or request count")
    truth = dict(zip(qids, doc["gt_top10_ids"]))  # GT follows query_ids, not execution order.
    first = [i for i, block in enumerate(order) if block["repeat"] == 1]
    if sorted(order[i]["query_id"] for i in first) != qids:
        raise ValueError("Repeat 1 must be a permutation of query_ids")
    for arm in ARMS:
        m = methods[arm]
        if not (m["requests"] == len(m["candidate_ids"]) == len(m["top10_ids"]) == len(order)):
            raise ValueError(f"Misaligned method arrays for {arm}")

    blocks, needed = [], set()
    for i in first[:count]:  # the producer already permuted the first repeat
        qid = order[i]["query_id"]
        check_ids(truth[qid], K, qid)
        requests = {}
        for arm in ARMS:
            if order[i]["arms"].count(arm) != 1:
                raise ValueError(f"Unpaired {arm} at source row {i}")
            m = methods[arm]
            ids, top = m["candidate_ids"][i], m["top10_ids"][i]
            check_ids(ids, C, qid)
            check_ids(top, K, qid)
            if (not set(top).issubset(ids)
                    or len(set(top).intersection(truth[qid])) / K != m["per_request_HR@10"][i]):
                raise ValueError(f"Recorded top-10, GT or shortlist misaligned for {arm} at row {i}")
            requests[arm] = (np.asarray(ids, dtype=np.int64), top)
            needed.update(ids)
        blocks.append((i, qid, truth[qid], requests))
    info = dict(path=str(path.resolve()), sha256=hashlib.sha256(raw).hexdigest(),
                preproc_hash=doc["preproc_hash"], erp_gap=doc["erp_gap"], repeat=1)
    return blocks, needed, info


def local_nvme(device):
    """Require ext4 on an identifiable local PCIe NVMe namespace, not a guessed path."""
    dev = f"{os.major(device)}:{os.minor(device)}"
    mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    if not any(line.split()[2] == dev and line.split(" - ")[1].startswith("ext4 ") for line in mounts):
        raise RuntimeError(f"Pack must be on local ext4 (device {dev})")
    node = Path(f"/sys/dev/block/{dev}").resolve(strict=True)
    logical = node.name
    # Permit a single NVMe-backed LVM volume, not arbitrary virtual devices.
    if node.name.startswith("dm-") and (node / "dm/uuid").read_text().startswith("LVM-"):
        backing = list((node / "slaves").iterdir())
        if len(backing) != 1:
            raise RuntimeError(f"Cannot isolate one NVMe backing device for {logical}")
        node = backing[0].resolve(strict=True)
    if (node / "partition").exists():
        node = node.parent
    match = re.fullmatch(r"(nvme\d+)n\d+", node.name)
    if (not match or (node / "queue/rotational").read_text().strip() != "0"
            or Path(f"/sys/class/nvme/{match[1]}/transport").read_text().strip() != "pcie"):
        raise RuntimeError(f"Cannot verify local PCIe NVMe backing for {dev} ({node.name})")
    return dict(filesystem="ext4", device=dev, logical=logical, namespace=node.name, transport="pcie")


def round_up(n):
    return (n + PAGE - 1) // PAGE * PAGE


def source_layout():
    # prepare_porto_1m.py uses np.savez (ZIP_STORED). np.load(..., mmap_mode=...)
    # would still unpack the entire member on every replay. Use the local ZIP
    # header lengths (including any ZIP64 extra) and NumPy's actual NPY header.
    with np.load(SOURCE, allow_pickle=False) as archive:
        offsets = archive["offsets"]
    if (offsets.shape != (N + 1,) or offsets.dtype != np.int64 or offsets[0] != 0
            or np.any(offsets[1:] <= offsets[:-1]) or np.max(np.diff(offsets)) > 4096):
        raise ValueError("Invalid Porto-1M offsets or unsupported raw lengths")
    with zipfile.ZipFile(SOURCE) as archive:
        info = archive.getinfo("flat_xyt.npy")
    if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 1:
        raise ValueError("Need the original uncompressed flat_xyt.npy in packed_trajs.npz")
    with SOURCE.open("rb") as f:
        f.seek(info.header_offset + 26)
        name_len, extra_len = struct.unpack("<HH", f.read(4))
        start = info.header_offset + 30 + name_len + extra_len
        f.seek(start)
        if np.lib.format.read_magic(f) != (1, 0):
            raise ValueError("Expected the original Porto NPY v1 member")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        base = f.tell()
    if (fortran or dtype != np.dtype("<f4") or shape != (int(offsets[-1]), 3)
            or base + 12 * shape[0] != start + info.file_size or start + info.file_size > SOURCE.stat().st_size):
        raise ValueError("Unexpected flat_xyt layout or size")
    return offsets, shape, base


def prepare(pack, build, stack, info, needed, qids):
    import fcntl

    if build:
        pack.parent.mkdir(parents=True, exist_ok=True)
        local_nvme(pack.parent.stat().st_dev)
        if os.path.lexists(pack):
            raise FileExistsError(f"Never overwriting {pack}; omit --build-pack for reuse")
    elif not stat.S_ISREG(pack.lstat().st_mode):
        raise ValueError("Expected an existing regular pack file")
    offsets, shape, base = source_layout()
    payload = int(offsets[-1]) * POINT
    size = round_up(payload)
    if build and shutil.disk_usage(pack.parent).free < size + (2 << 30):
        raise RuntimeError("Insufficient space for pack plus 2 GiB free reserve")
    writer = stack.enter_context(pack.open("xb")) if build else None
    # Check direct open and take a nonblocking lock before any sequential build.
    fd = os.open(pack, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW)
    stack.callback(os.close, fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device = local_nvme(os.fstat(fd).st_dev)
    if not fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT:
        raise RuntimeError("No O_DIRECT; refusing buffered fallback")
    with SOURCE.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
        xyt = np.ndarray(shape, dtype="<f4", buffer=mapping, offset=base)
        corpus = RawTrajectoryCorpus(xyt, offsets, "porto_1m", {}, {})
        norm = IsotropicNormalizer.fit_on_train(corpus, (0, TRAIN))
        if norm.preproc_hash != info["preproc_hash"] or list(norm.erp_gap) != info["erp_gap"]:
            raise ValueError("Corpus preprocessing hash or ERP gap differs from matched requests")
        if writer is not None:
            for lo in range(0, len(xyt), 262144):
                xy = np.ascontiguousarray(xyt[lo:lo + 262144, :2], dtype="<f8")
                if not np.isfinite(xy).all():
                    raise ValueError("Non-finite source coordinates")
                writer.write(xy)
            writer.write(bytes(size - payload))  # padding only at EOF
            writer.flush()
            os.fsync(writer.fileno())  # only our new file
            writer.close()
        st = os.fstat(fd)
        if st.st_size != size or st.st_blocks * 512 < size:
            raise ValueError(f"Wrong size or sparse pack: expected {size} allocated bytes")
        mapping.madvise(mmap.MADV_RANDOM)  # suppress readahead on this mapping only
        queries = {q: np.ascontiguousarray(corpus.get_traj(q)[:, :2], dtype="<f8") for q in qids}
        ram = {i: corpus.get_traj(i)[:, :2].astype("<f8").tobytes() for i in sorted(needed)}
        del corpus, xyt
    # The source mapping is closed. The direct reader has no access to ram.
    storage = dict(**device, pack=str(pack.resolve()), built=build, source=str(SOURCE.resolve()),
                   pack_bytes=size, raw_xy_bytes=payload, tail_padding_bytes=size - payload,
                   offsets_bytes=offsets.nbytes, offsets_sha256=hashlib.sha256(offsets).hexdigest(),
                   page_bytes=PAGE, ram_reference_bytes=sum(map(len, ram.values())),
                   ram_reference_ids=len(ram), query_bytes=sum(q.nbytes for q in queries.values()),
                   layout="Headerless little-endian FP64 XY, byte range [16*offsets[id],16*offsets[id+1]); "
                          "original resident int64 vertex offsets from NPZ, not included in pack_bytes.")
    return fd, offsets, queries, ram, storage


class Direct:
    """One synchronous enclosing extent per candidate; no sorting or coalescing."""
    def __init__(self, fd, buf):
        self.fd, self.buf = fd, buf
        self.calls = self.nbytes = 0

    def __call__(self, cid, start, length):
        skip = start % PAGE
        size = round_up(skip + length)
        n = os.preadv(self.fd, [self.buf[:size]], start - skip)
        if n != size:
            raise OSError(f"Short direct read at ID {cid}: got {n} of {size} bytes")
        self.calls += 1
        self.nbytes += n
        return self.buf[skip:skip + length]


@nb.njit(fastmath=False)
def distances(query, xy, cuts, metric_id, gx, gy):
    d = np.empty(len(cuts) - 1, dtype=np.float64)
    for i in range(len(d)):
        d[i] = metric2d_ieee(query, xy[cuts[i]:cuts[i + 1]], metric_id, gx, gy)
        if not np.isfinite(d[i]):
            raise ValueError("Non-finite exact distance")
    return d


def timed(reader, query, ids, offsets, params):
    t0 = perf_counter_ns()
    starts = offsets[ids]
    lengths = offsets[ids + 1] - starts
    cuts = np.empty(C + 1, dtype=np.int64)
    cuts[0] = 0
    np.cumsum(lengths, out=cuts[1:])
    xy = np.empty((cuts[-1], 2), dtype=np.float64)
    dst = memoryview(xy).cast("B")
    pos = 0
    for cid, start, length in zip(ids.tolist(), starts.tolist(), lengths.tolist()):
        n = POINT * length
        dst[pos:pos + n] = reader(cid, POINT * start, n)
        pos += n
    t1 = perf_counter_ns()
    d = distances(query, xy, cuts, *params)
    top = ids[np.lexsort((ids, d))[:K]]
    t2 = perf_counter_ns()
    times = dict(fetch=(t1 - t0) / 1e6, dp_top10=(t2 - t1) / 1e6, total_refine=(t2 - t0) / 1e6)
    return times, xy, d, top.tolist()


def read_bytes():
    # Linux task accounting is a cross-check for silent buffered/cache fallback,
    # not a measurement of physical media traffic.
    return int(dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())["read_bytes"])


def replay(blocks, params, seed, fd, offsets, queries, ram):
    rng = random.Random(seed)
    rng.shuffle(blocks)
    max_row = max(int(offsets[i + 1] - offsets[i]) for i in ram) * POINT
    extent = round_up(PAGE - 1 + max_row)
    if extent * C * len(blocks) * len(ARMS) > 512 << 20:
        raise ValueError("Worst-case direct reads exceed 512 MiB; reduce --queries")
    rows = []
    with mmap.mmap(-1, extent) as scratch, memoryview(scratch) as buf:
        direct = Direct(fd, buf)  # anonymous mmap is page-aligned, never maps the pack
        readers = {"ram": lambda cid, start, length: ram[cid], "ssd": direct}
        # Compile on real inputs; no untimed SSD prefetch of the shortlists.
        _, qid, _, req = blocks[0]
        timed(readers["ram"], queries[qid], req[ARMS[0]][0], offsets, params)
        before = read_bytes()
        for index, qid, gt, req in blocks:
            arms = list(ARMS)
            rng.shuffle(arms)
            for arm in arms:
                ids, recorded = req[arm]
                modes = list(readers)
                rng.shuffle(modes)
                calls, nbytes = direct.calls, direct.nbytes
                results = {m: timed(readers[m], queries[qid], ids, offsets, params) for m in modes}
                rt, rx, rd, rtop = results["ram"]
                st, sx, sd, stop = results["ssd"]
                if (direct.calls - calls != C or rx.tobytes() != sx.tobytes() or rd.tobytes() != sd.tobytes()
                        or rtop != stop or stop != recorded):
                    raise RuntimeError(f"Read/DP/top-10 mismatch: row {index}, query {qid}, {arm}")
                rows.append(dict(source_row=index, query_id=qid, arm=arm, order=modes, ram_ms=rt, ssd_ms=st,
                                 xy_bytes=rx.nbytes, direct_bytes=direct.nbytes - nbytes,
                                 preadv_calls=direct.calls - calls, top10_ids=stop, gt_top10_ids=gt,
                                 HR_at_10=len(set(stop).intersection(gt)) / K))
        accounted = read_bytes() - before
        if accounted < direct.nbytes:
            raise RuntimeError(f"Cannot substantiate direct reads: task read_bytes={accounted} < {direct.nbytes}")
    return rows, dict(preadv_calls=direct.calls, direct_bytes=direct.nbytes, task_read_bytes=accounted,
                      scratch_bytes=extent, xy_bytes=sum(r["xy_bytes"] for r in rows))


def summarize(rows):
    result = {}
    for arm in ARMS:
        samples = [r for r in rows if r["arm"] == arm]
        stats = {key: sum(r[key] for r in samples) for key in ("xy_bytes", "direct_bytes", "preadv_calls")}
        stats["HR@10"] = float(np.mean([r["HR_at_10"] for r in samples]))
        for mode in ("ram_ms", "ssd_ms", "paired_ssd_minus_ram_ms"):
            stats[mode] = {}
            for stage in samples[0]["ram_ms"]:
                if mode == "paired_ssd_minus_ram_ms":
                    values = [r["ssd_ms"][stage] - r["ram_ms"][stage] for r in samples]
                else:
                    values = [r[mode][stage] for r in samples]
                p50, p95 = np.percentile(values, [50, 95]).tolist()
                stats[mode][stage] = dict(mean=float(np.mean(values)), p50=p50, p95=p95)
        result[arm] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", required=True, choices=METRIC_NAME_TO_ID)
    parser.add_argument("--requests", type=Path, help="Exact matched_requests JSON for this metric")
    parser.add_argument("--queries", type=int, default=MAX_QUERIES, help="First 1–25 blocks of repeat 1")
    parser.add_argument("--seed", type=int, default=2021, help="Replay order only; never changes shortlists")
    parser.add_argument("--pack", required=True, type=Path, help="Dedicated local NVMe XY file; reused read-only")
    parser.add_argument("--build-pack", action="store_true", help="Create a NEW pack once before replay")
    parser.add_argument("--out", required=True, type=Path, help="New JSON file; never overwritten")
    args = parser.parse_args()
    if not (sys.platform == "linux" and sys.byteorder == "little" and hasattr(os, "O_DIRECT")
            and hasattr(os, "preadv") and hasattr(mmap.mmap, "madvise")):
        parser.error("Requires little-endian Linux, O_DIRECT, preadv and mmap.madvise; no fallback")
    if not 1 <= args.queries <= MAX_QUERIES:
        parser.error(f"Require 1..{MAX_QUERIES} queries per invocation")
    if os.path.lexists(args.out) or args.out.resolve() == args.pack.resolve():
        parser.error("--out must be new and distinct from --pack")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    nb.set_num_threads(1)
    if nb.config.DISABLE_JIT or (nb.get_num_threads(), torch.get_num_threads(), torch.get_num_interop_threads()) != (1, 1, 1):
        raise RuntimeError("One CPU thread and enabled Numba JIT required")
    blocks, needed, info = workload(args.requests, args.metric, args.queries)
    with ExitStack() as stack:
        fd, offsets, queries, ram, storage = prepare(args.pack, args.build_pack, stack, info, needed,
                                                     [block[1] for block in blocks])
        params = (METRIC_NAME_TO_ID[args.metric], *info["erp_gap"])
        rows, io = replay(blocks, params, args.seed, fd, offsets, queries, ram)
    report = dict(dataset="porto_1m", metric=args.metric, device="cpu", threads=1, batch_size=1, C=C, k=K,
                  self_excluded=True, queries=args.queries, replay_seed=args.seed, workload=info, storage=storage,
                  io=io, methods=summarize(rows), paired_order=rows,
                  verified="All fetched XY and FP64 distances bit-identical; both (distance, ID) top-10s "
                           "match the recorded output for every selected request.",
                  timing="Refinement only, NOT end-to-end. Resident original query, offsets and IDs. Fetch "
                         "includes allocation, offsets, gather/copy, and for SSD one synchronous aligned "
                         "O_DIRECT preadv per candidate in original order. DP + top-10 uses metric2d_ieee. "
                         "Total timed directly. Excludes preparation, JIT warmup, validation and reporting.",
                  limitations="RAM is a warm selected-row reference, not a full DB memory estimate. "
                              "Direct bytes count returned extents including repeats and alignment, not NAND "
                              "traffic. No host cache manipulation; device caches/load uncontrolled. "
                              "Small matched first-repeat sample; p95 descriptive only.")
    payload = json.dumps(report, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(payload + "\n")
    print(f"Saved {len(rows)} verified RAM/direct refinement pairs to {args.out}")


if __name__ == "__main__":
    main()
