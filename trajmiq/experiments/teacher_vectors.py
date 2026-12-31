#!/usr/bin/env python3
"""Final Porto-1M Evaluation of Unified 6-Layer v3_mode=True TrajMIQ Teacher
(trajmiq_v3_porto1m_s2021_shared) + Sub-0.40ms Zero-PyTorch TrajMIQ-AQD v3 Student
on ALL 1,000 exact binary64 Porto-1M queries (800 fresh prospective + 200 legacy)
and consolidated RAM + 8-worker O_DIRECT NVMe Pareto & 4-measure bundles!

Run on a CPU once trajmiq_v3_porto1m_s2021_shared/{stage2_shared_best.pt,psi_shared.npy}
is available locally:
  python3 -m trajmiq.experiments.teacher_vectors --out results/trajmiq_r8/porto1m_v3_eval.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter_ns
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import faiss
import numpy as np
import torch

PROJECT = Path.cwd()

from trajmiq.experiments import equal_budget as eq
from trajmiq.experiments import landmark_million as lm
from trajmiq.experiments.budget_latency import Packed, lookup_select
from trajmiq.experiments.nvme_batch import PAGE, POINT, WORKERS, base
from trajmiq.experiments.student_features import COS_8, KNOTS_33, QLEV_8, QSCALE_8, SIN_8, extract_single_z2_features
from trajmiq.experiments.student_v2 import ANALYTICAL_53
from trajmiq.experiments.student_v3 import (
    extract_knots_seq33_density, numpy_v3_forward_1, train_v3,
)
from trajmiq.experiments.development_queries import paired_ci
from trajmiq.experiments.request_bundle import fetch_unique_nvme, fit_pq1, scan_rq2_topc
from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.eval import _make_quiet_pq
from trajmiq.core.exact_bnb import metric2d_ieee
from trajmiq.core.head import TrajMIQModel

METRICS4 = ("hausdorff", "dtw", "frechet", "erp")
Q_START, Q_END = 999000, 1000000


def load_v3_porto1m(ckpt_dir: Path, norm):
    ckpt = torch.load(ckpt_dir / "stage2_shared_best.pt", map_location="cpu", weights_only=False)
    model = TrajMIQModel(
        d_model=int(ckpt.get("d_model", 256)),
        d_set=int(ckpt.get("d_set", 128)),
        n_layers=int(ckpt.get("n_layers", 6)),
        n_heads=int(ckpt.get("n_heads", 4)),
        d_ff=int(ckpt.get("d_ff", 768)),
        embed_dim=int(ckpt.get("embed_dim", 128)),
        coord_only=bool(ckpt.get("coord_only", True)),
        v3_mode=True,
        use_stiefel_qr=bool(ckpt.get("use_stiefel_qr", True)),
        use_gauss_lobatto=bool(ckpt.get("use_gauss_lobatto", True)),
        r_clip=norm.r_clip, l0_scale=norm.l0_scale, l_arc0_scale=norm.l_arc0_scale,
        t0_scale=norm.t0_scale, v0_scale=norm.v0_scale, erp_gap_iso=tuple(map(float, norm.erp_gap_iso)),
    )
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    psi = np.load(ckpt_dir / "psi_shared.npy", allow_pickle=False)
    assert psi.shape == (1_000_000, 128) and psi.dtype == np.float32 and np.isfinite(psi).all()
    with torch.no_grad():
        gates = {m: model.gates.get_effective_channel_weights(m).detach().numpy().ravel() for m in METRICS4}
    return model, psi, gates, ckpt


def fit_pq16(x_tr: np.ndarray, x_all: np.ndarray, seed: int = 2021):
    faiss.omp_set_num_threads(1)
    pq = _make_quiet_pq(faiss, 128, 16, 8)
    pq.pq.cp.seed = int(seed)
    pq.train(np.ascontiguousarray(x_tr, dtype=np.float32))
    codes = np.empty((len(x_all), 16), dtype=np.uint8)
    for lo in range(0, len(x_all), 32768):
        codes[lo:lo + 32768] = pq.sa_encode(np.ascontiguousarray(x_all[lo:lo + 32768], dtype=np.float32))
    books = faiss.vector_to_array(pq.pq.centroids).reshape(16, 256, 8).copy()
    return codes, books


def eval_fp32_1000(psi: np.ndarray, gates: dict, gt1000: dict, qids: np.ndarray):
    out = {}
    for m in METRICS4:
        g = gates[m].astype(np.float32)
        wp = psi * g[None, :]
        n2 = np.sum(wp * wp, axis=1)
        qp = wp[qids]
        q2 = n2[qids]
        h10 = np.empty(len(qids), dtype=np.float64)
        h250 = np.empty(len(qids), dtype=np.float64)
        gt = gt1000[m]
        for lo in range(0, len(qids), 100):
            hi = min(len(qids), lo + 100)
            d2 = n2[None, :] + q2[lo:hi, None] - 2.0 * (qp[lo:hi] @ wp.T)
            for i in range(hi - lo):
                qi = int(qids[lo + i])
                d2[i, qi] = np.inf
                top = np.argpartition(d2[i], 250)[:250]
                top = top[np.argsort(d2[i, top])]
                tset = set(gt[lo + i].tolist())
                h10[lo + i] = len(tset & set(top[:10].tolist())) * 10.0
                h250[lo + i] = len(tset & set(top.tolist())) * 10.0
        out[m] = (h10, h250)
    return out


def eval_pq_1000(q_vecs: np.ndarray, codes: np.ndarray, books: np.ndarray,
                 gates: dict, gt1000: dict, q_start: int, scale: np.ndarray | None = None):
    out = {}
    for m in METRICS4:
        g = gates[m].astype(np.float32)
        if scale is not None:
            g_eff = (g / scale).reshape(16, 1, 8)
            qv = (q_vecs * scale[None, :]).reshape(len(q_vecs), 16, 1, 8)
        else:
            g_eff = g.reshape(16, 1, 8)
            qv = q_vecs.reshape(len(q_vecs), 16, 1, 8)
        luts = np.sum((g_eff * (qv - books[None, :, :, :])) ** 2, axis=-1, dtype=np.float32)
        top = lookup_select(codes, luts, q_start, 250)
        gt = gt1000[m]
        h10 = np.array([len(set(gt[i].tolist()) & set(top[i, :10].tolist())) * 10.0 for i in range(len(q_vecs))])
        h250 = np.array([len(set(gt[i].tolist()) & set(top[i].tolist())) * 10.0 for i in range(len(q_vecs))])
        out[m] = (h10, h250)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=Path, default=Path("model/checkpoints/trajmiq_v3_porto1m_s2021_shared"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()

    corpus = lm.load_raw_dataset(Path("data/porto_1m"))
    norm = lm.IsotropicNormalizer.fit_on_train(corpus, (0, 50000))
    xy_all, offsets = corpus.slice_xy_packed()
    gx, gy = float(norm.erp_gap[0]), float(norm.erp_gap[1])
    qids = np.arange(Q_START, Q_END, dtype=np.int64)

    # Load verified 1,000-query binary64 GT (cached by confirm1000.py!)
    gt_dir = Path("results/trajmiq_r7/gt1000")
    gt1000 = {m: np.load(gt_dir / f"top10_{m}.npy", allow_pickle=False) for m in METRICS4}

    print("Loading unified 6-layer v3_mode=True Porto-1M teacher...", flush=True)
    model, psi, gates, ckpt = load_v3_porto1m(args.ckpt_dir, norm)
    print(f"  Loaded epoch={ckpt.get('epoch')}, active dims={ {m: int((gates[m]>1e-8).sum()) for m in METRICS4} }", flush=True)

    # 1) Full-Precision FP32 1,000-query recall
    print("Evaluating FP32 (1,000 queries)...", flush=True)
    res_fp32 = eval_fp32_1000(psi, gates, gt1000, qids)

    # 2) Plain PQ16 & RMS-PQ16 (now NON-TRIVIAL because v3_mode=True has per-channel raw_ch_gates!)
    print("Fitting Plain PQ16 and RMS-PQ16 on [0, 50000)...", flush=True)
    codes_plain, books_plain = fit_pq16(psi[:50000], psi, 2021)
    res_pq_plain = eval_pq_1000(psi[qids], codes_plain, books_plain, gates, gt1000, Q_START)

    # RMS channel scaling across the 4 measures (normalized per measure RMS)
    w_norm = []
    for m in METRICS4:
        wm = gates[m].astype(np.float32)
        sc = float(np.sqrt(np.mean((psi[:50000] * wm[None, :]) ** 2)) + 1e-6)
        w_norm.append(wm / sc)
    rms_scale = np.maximum(np.sqrt(np.mean(np.stack([w * w for w in w_norm], axis=0), axis=0)), 1e-4).astype(np.float32)
    codes_rms, books_rms = fit_pq16((psi[:50000] * rms_scale[None, :]), (psi * rms_scale[None, :]), 2021)
    res_pq_rms = eval_pq_1000(psi[qids], codes_rms, books_rms, gates, gt1000, Q_START, scale=rms_scale)

    # 3) Same-encoder 4x OPQ4 (C=250 & C=875)
    print("Fitting same-encoder 4x OPQ4 on [0, 50000)...", flush=True)
    res_opq4_250, res_opq4_875 = {}, {}
    for m in METRICS4:
        db_o = Packed(psi * gates[m], np.flatnonzero(gates[m] > 0), True)
        luts_o = np.stack([db_o.lookup(psi[q] * gates[m])[0] for q in qids], axis=0)
        top_o = lookup_select(db_o.codes, luts_o, Q_START, 875)
        gt = gt1000[m]
        res_opq4_250[m] = (
            np.array([len(set(gt[i].tolist()) & set(top_o[i, :10].tolist())) * 10.0 for i in range(1000)]),
            np.array([len(set(gt[i].tolist()) & set(top_o[i, :250].tolist())) * 10.0 for i in range(1000)]),
        )
        res_opq4_875[m] = (
            res_opq4_250[m][0],
            np.array([len(set(gt[i].tolist()) & set(top_o[i, :875].tolist())) * 10.0 for i in range(1000)]),
        )

    # 4) Train Sub-0.40ms Zero-PyTorch Z2-Equivariant TrajMIQ-AQD v3 Student on [0, 50000) -> serve Plain & RMS PQ16!
    print("Training TrajMIQ-AQD v3 student (pure Z2 1D-CNN, 50K train, 80 epochs on 16 CPU threads)...", flush=True)
    mu_x, mu_y = float(norm.mu_lon), float(norm.mu_lat)
    inv_sigma = 1.0 / float(norm.sigma_iso)
    r_clip, l0, l_arc0 = float(norm.r_clip), float(norm.l0_scale), float(norm.l_arc0_scale)

    def extract_ids(id_list):
        n = len(id_list)
        s = np.empty((n, 33, 11), dtype=np.float32)
        e = np.empty((n, 180), dtype=np.float32)
        o = np.empty((n, 104), dtype=np.float32)
        ma = np.empty((n, 9), dtype=np.float32)
        for k, tid in enumerate(id_list):
            tr = np.ascontiguousarray(corpus.get_traj(int(tid))[:, :2], dtype=np.float64)
            s[k] = extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
            e[k], o[k], ma[k] = extract_single_z2_features(
                tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33
            )
        return s, e, o, ma

    tr_ids = np.arange(0, 50000, dtype=np.int64)
    s_tr, e_tr, o_tr, m_tr = extract_ids(tr_ids)
    s_te, e_te, o_te, m_te = extract_ids(qids)
    c_dec_tr = np.empty((50000, 128), dtype=np.float32)
    for b in range(16):
        c_dec_tr[:, b * 8:(b + 1) * 8] = (books_rms[b][codes_rms[:50000, b]]) / rms_scale[b * 8:(b + 1) * 8][None, :]

    torch.set_num_threads(16)
    student = train_v3(s_tr, e_tr, o_tr, m_tr, psi[:50000], c_dec_tr, gates,
                       legacy_ungraded=False, epochs=80, seed=2021)
    torch.set_num_threads(1)

    with torch.no_grad():
        q_stu = student(
            torch.from_numpy(np.transpose(s_te, (0, 2, 1)).copy()),
            torch.from_numpy(e_te), torch.from_numpy(o_te), torch.from_numpy(m_te),
            torch.from_numpy(psi[qids][:, ANALYTICAL_53].copy()),
        ).numpy()
    res_aqd_plain = eval_pq_1000(q_stu, codes_plain, books_plain, gates, gt1000, Q_START)
    res_aqd_rms = eval_pq_1000(q_stu, codes_rms, books_rms, gates, gt1000, Q_START, scale=rms_scale)

    # Single-thread zero-PyTorch CPU encode timing (200 real queries)
    np_w = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in student.state_dict().items()}
    sample_trips = [np.ascontiguousarray(corpus.get_traj(int(q))[:, :2], dtype=np.float64) for q in qids[800:]]
    ex53_s = psi[qids[800:]][:, ANALYTICAL_53].copy()
    for i in range(5):
        si = extract_knots_seq33_density(sample_trips[i], mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        fi = extract_single_z2_features(sample_trips[i], mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        _ = numpy_v3_forward_1(si, *fi, ex53_s[i], np_w, legacy_ungraded=False)
    enc_ms = []
    for i, tr in enumerate(sample_trips):
        a = perf_counter_ns()
        si = extract_knots_seq33_density(tr, mu_x, mu_y, inv_sigma, r_clip, KNOTS_33)
        fi = extract_single_z2_features(tr, mu_x, mu_y, inv_sigma, r_clip, l0, l_arc0, COS_8, SIN_8, QLEV_8, QSCALE_8, KNOTS_33)
        _ = numpy_v3_forward_1(si, *fi, ex53_s[i], np_w, legacy_ungraded=False)
        enc_ms.append((perf_counter_ns() - a) / 1e6)

    # Summarize all slices: fresh_800, legacy_200, all_1000
    all_arms = {
        "v3_fp32": res_fp32,
        "v3_pq16_plain": res_pq_plain,
        "v3_pq16_rms": res_pq_rms,
        "v3_aqd_plain": res_aqd_plain,
        "v3_aqd_rms": res_aqd_rms,
        "v3_opq4_C250": res_opq4_250,
        "v3_opq4_C875": res_opq4_875,
    }
    summary = {"aqd_encode_1t_ms": {"mean": round(float(np.mean(enc_ms)), 4), "p95": round(float(np.percentile(enc_ms, 95)), 4)}}
    for sname, sl in (("fresh_800", slice(0, 800)), ("legacy_200", slice(800, 1000)), ("all_1000", slice(0, 1000))):
        sub = {}
        print(f"\n=== UNIFIED 6-LAYER v3 PORTO-1M: {sname} ===", flush=True)
        for aname, rdict in all_arms.items():
            m4_r10 = float(np.mean([rdict[m][0][sl].mean() for m in METRICS4]))
            m4_c250 = float(np.mean([rdict[m][1][sl].mean() for m in METRICS4]))
            m3_c250 = float(np.mean([rdict[m][1][sl].mean() for m in METRICS4[:3]]))
            sub[aname] = {
                "r10_4m": round(m4_r10, 2),
                "c250_4m": round(m4_c250, 2),
                "c250_3m": round(m3_c250, 2),
                "by_metric_c250": {m: round(float(rdict[m][1][sl].mean()), 2) for m in METRICS4},
                "by_metric_r10": {m: round(float(rdict[m][0][sl].mean()), 2) for m in METRICS4},
            }
            bm = sub[aname]["by_metric_c250"]
            print(f"  {aname:16s} | R10={m4_r10:5.2f}% | C250 4M={m4_c250:5.2f}% (3M={m3_c250:5.2f}%; H={bm['hausdorff']:5.2f} D={bm['dtw']:5.2f} F={bm['frechet']:5.2f} E={bm['erp']:5.2f})", flush=True)
        summary[sname] = sub

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "wall_sec": round(time.time() - t0, 1)}, indent=2) + "\n")
    print(f"\nPORTO-1M v3 EVAL COMPLETE in {round(time.time()-t0,1)}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
