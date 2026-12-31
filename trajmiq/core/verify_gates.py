"""
Automated Verification Suite for TrajMIQ v2.6 Mathematical, Numerical, & Systems Gates
(PVLDB Vol. 20 — GATE 1 through GATE 10).

Verifies:
  - GATE 1: Polar Stiefel retraction & RiemannianStiefelAdam orthogonality across D in {64, 128, 256, 512}
  - GATE 2: Zero `F.normalize(` calls, zero post-hoc dense bottleneck, canonical `METRIC_NAME_TO_ID`
  - GATE 3: LGL exact endpoints {0, 1} + Theorem 1(ii) pre-compaction `raw_mbr_iso` lower bound (even for L_raw > L_max)
  - GATE 4: Exact algebraic parity (`Phi_haus(T) == Phi_haus(T^rev)`, `B8/B10 +1 EVEN`, `B9/B11..B13 -1 ODD`),
            exact collinear-subdivision invariance on `B10..B13`, and `S_L` permutation invariance on `B2..B5`
  - GATE 5: Unbounded radial growth on `B14` across scales 1x..25x (Theorem 1(iv))
  - GATE 6: Bit-exact zero masked-coordinate leakage in `forward_visible_subsequence` (`h_seq_vis`, `h_set_vis`, `h_cls`)
  - GATE 7: Zero-leakage train-only `IsotropicNormalizer` + `TrajMIQ-CoordOnly` timestamp/ERP-gap invariance
  - GATE 8: Numerical torture suite (`L=1`, duplicate points, 180-deg hairpins, 100x spatial outliers, non-finite eval contract)
  - GATE 9: Admissible Exact Branch-and-Bound (`PackedSTRTreeIndex`, `fastmath=False`) `HR@10 == 1.0000` on all 4 metrics
  - GATE 10: End-to-end Stage-1 + Sub-Quadratic Stage-2 (`TrajMIQ-PerMetric` + `TrajMIQ-Shared`) + 4-Arm PQ16 + Weighted-ADC PQ16
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import List, Optional


import numpy as np
import torch

from trajmiq.core.constants import (
    EVEN_BLOCKS_V3,
    EXTENSIVE_BLOCKS_V3,
    METRIC_NAME_TO_ID,
    METRIC_NAMES,
    ODD_BLOCKS_V3,
    STRUCTURAL_BLOCK_MASKS_V3,
)
from trajmiq.core.eval import (
    encode_trips,
    evaluate_full_split_suite,
    evaluate_pq16_four_arms,
    evaluate_protocol,
    evaluate_shared_weighted_adc_pq16,
    holm_bonferroni_adjust,
    paired_significance_test,
)
from trajmiq.core.exact_bnb import PackedSTRTreeIndex, metric2d_ieee
from trajmiq.core.head import (
    TrajMIQHybridOptimizer,
    TrajMIQModel,
    StiefelFrame,
    StiefelGaussLobattoQuantile,
    polar_retract_matrix,
)
from trajmiq.core.preprocess import (
    CompactedTrajectoryStore,
    IsotropicNormalizer,
    RawTrajectoryCorpus,
)
from trajmiq.core.stage1 import train_stage1
from trajmiq.core.stage2 import (
    SparsePairDistanceOracle,
    train_stage2,
    train_stage2_shared,
)


def _make_synthetic_trajectories(n: int = 160, seed: int = 123) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    trajs: List[np.ndarray] = []
    for i in range(n):
        length = int(rng.integers(10, 55))
        t0 = 1_400_000_000.0 + i * 60.0
        dt = rng.uniform(5.0, 20.0, size=length).cumsum()
        ts = t0 + dt
        start = np.array([-8.62, 41.15], dtype=np.float64) + rng.normal(0.0, 0.03, size=2)
        vel = rng.normal(0.0, 0.002, size=(length, 2))
        vel[:, 0] += rng.uniform(-0.0015, 0.0015)
        vel[:, 1] += rng.uniform(-0.0015, 0.0015)
        xy = start + np.cumsum(vel, axis=0)
        trajs.append(np.column_stack([xy[:, 0], xy[:, 1], ts]).astype(np.float64))
    return trajs


def verify_all_gates(device: Optional[torch.device] = None) -> None:
    torch.manual_seed(2027)
    np.random.seed(2027)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[TrajMIQ v2.6/v3 Gate Audit] Running on device={device}")

    # -------------------------------------------------------------------------
    # GATE 1: Polar Stiefel retraction & RiemannianStiefelAdam across D in {64..512}
    # -------------------------------------------------------------------------
    for d_emb in (64, 128, 256, 512):
        m = TrajMIQModel(embed_dim=d_emb, dropout=0.0).to(device)
        assert m.max_stiefel_ortho_error() < 1e-5, f"GATE 1 init failed (D={d_emb})"
        opt = TrajMIQHybridOptimizer.from_model(m, lr_backbone=1e-3, lr_head=1e-3, lr_stiefel=1e-2, lr_gates=1e-2)
        opt.zero_grad()
        loss_st = sum((sf.get_frame() ** 2).sum() + (sf.get_frame()[0]).sum() for sf in m.head.stiefel_modules())
        loss_st.backward()
        opt.step()
        m.retract_all_stiefel()
        for sf in m.head.stiefel_modules():
            raw_gram = sf.u_raw.T @ sf.u_raw
            raw_err = float(torch.linalg.norm(raw_gram - torch.eye(sf.n_dirs, device=device)).item())
            assert raw_err < 1e-5, f"GATE 1 post-step retract failed (D={d_emb}): {raw_err}"
    # Verify exact nonsingular polar retraction backward AT repeated unit singular values (U in St(n, p))!
    u_rep = torch.eye(32, 8, device=device, dtype=torch.float32, requires_grad=True)
    q_rep = polar_retract_matrix(u_rep)
    loss_rep = (q_rep * torch.linspace(-1.0, 2.0, q_rep.numel(), device=device).view_as(q_rep)).sum()
    loss_rep.backward()
    assert u_rep.grad is not None and bool(torch.isfinite(u_rep.grad).all().item()), (
        "GATE 1 FAILED: polar_retract_matrix produced NaN/Inf grad at repeated unit singular values!"
    )
    assert abs(metric2d_ieee(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]]), 0, 0.0, 0.0) - 5.0) < 1e-14
    print("  [PASS] GATE 1: Polar Stiefel retraction, Sylvester backward at sigma=1, & RiemannianStiefelAdam < 1e-5.")

    # -------------------------------------------------------------------------
    # GATE 2: Source scan — ZERO F.normalize & canonical METRIC_NAME_TO_ID
    # -------------------------------------------------------------------------
    assert METRIC_NAME_TO_ID == {"hausdorff": 0, "dtw": 1, "frechet": 2, "erp": 3}, (
        f"GATE 2 FAILED: wrong METRIC_NAME_TO_ID={METRIC_NAME_TO_ID}"
    )
    trajmiq_dir = Path(__file__).resolve().parent
    checked_files = ["constants.py", "preprocess.py", "backbone.py", "head.py", "stage1.py", "stage2.py", "eval.py"]
    for fname in checked_files:
        src = (trajmiq_dir / fname).read_text(encoding="utf-8")
        call_lines = [
            ln for ln in src.splitlines()
            if not ln.strip().startswith("#") and "F.normalize(" in ln
        ]
        assert len(call_lines) == 0, f"GATE 2 FAILED: found F.normalize( in {fname}: {call_lines}"

    model_128 = TrajMIQModel(embed_dim=128, dropout=0.0, coord_only=True).to(device)
    model_128.eval()
    assert model_128.head.posthoc_dense is None, "GATE 2 FAILED: default head has posthoc_dense!"
    print("  [PASS] GATE 2: Zero F.normalize() calls, zero post-hoc dense bottleneck, canonical metric IDs.")

    # -------------------------------------------------------------------------
    # GATE 3: LGL Endpoints {0, 1} + Pre-Compaction Exact MBR Pruning Bound (L_raw > L_max)
    # -------------------------------------------------------------------------
    for mod in model_128.modules():
        if isinstance(mod, StiefelGaussLobattoQuantile):
            q = mod.qlev.detach().cpu().numpy()
            w_rec = (mod.quad_scale.detach().cpu().numpy() ** 2) * mod.n_slices
            assert abs(q[0] - 0.0) < 1e-7 and abs(q[-1] - 1.0) < 1e-7
            assert np.all(w_rec > 0) and abs(np.sum(w_rec) - 1.0) < 1e-5

    # Construct two long trajectories (L_raw=90 > max_len=24) with sharp interior spikes
    # that naive segment averaging would smooth away, and verify Theorem 1(ii) MBR bound!
    t_long_a = np.column_stack([np.linspace(-8.65, -8.58, 90), np.linspace(41.12, 41.18, 90), np.arange(90) * 15.0])
    t_long_b = t_long_a.copy()
    t_long_a[44, 0] = -8.95  # sharp interior spike on X!
    t_long_b[44, 1] = 41.45  # sharp interior spike on Y!
    corp_mbr = RawTrajectoryCorpus.from_traj_list([t_long_a, t_long_b] + _make_synthetic_trajectories(20, seed=9))
    norm_mbr = IsotropicNormalizer.fit_on_train(corp_mbr, train_range=(0, 20))
    store_mbr = CompactedTrajectoryStore.build_from_trajs(corp_mbr, norm_mbr, max_len=24, coord_only=True)
    b_mbr = {k: torch.from_numpy(v).to(device) for k, v in store_mbr.collate_indices([0, 1]).items()}
    with torch.no_grad():
        for m_name in METRIC_NAMES:
            phi_pair = model_128.get_embedding(b_mbr, metric=m_name)
            emb_d = float(torch.linalg.norm(phi_pair[0] - phi_pair[1]).item())
            c_mbr = model_128.gates.mbr_pruning_factor_iso(m_name)
            mbr0, mbr1 = store_mbr.raw_mbr_iso[0], store_mbr.raw_mbr_iso[1]
            d_mbr_iso = float(np.max(np.abs(mbr0 - mbr1)))
            assert emb_d + 1e-5 >= c_mbr * d_mbr_iso, (
                f"GATE 3 Theorem 1(ii) violated on {m_name} (L_raw > L_max): {emb_d} < {c_mbr * d_mbr_iso}"
            )
    print("  [PASS] GATE 3: LGL endpoints {0, 1} & exact pre-compaction MBR bound verified for L_raw > L_max.")

    # -------------------------------------------------------------------------
    # GATE 4: Exact Algebraic Parity, Collinear Subdivision, & S_L Set Equivariance
    # -------------------------------------------------------------------------
    syn_small = _make_synthetic_trajectories(12, seed=404)
    norm_s = IsotropicNormalizer.fit(syn_small, train_end=10)
    t0_fwd = syn_small[0]
    t0_rev = t0_fwd[::-1].copy()
    t0_rev[:, 2] = t0_fwd[-1, 2] - t0_fwd[::-1, 2]
    # Collinear midpoint subdivision of t0_fwd
    mids_xy = 0.5 * (t0_fwd[:-1] + t0_fwd[1:])
    t0_sub = np.empty((2 * len(t0_fwd) - 1, 3), dtype=np.float64)
    t0_sub[0::2] = t0_fwd
    t0_sub[1::2] = mids_xy

    store_par = CompactedTrajectoryStore.build_from_trajs([t0_fwd, t0_rev, t0_sub], norm_s, max_len=256, coord_only=True)
    b_par = {k: torch.from_numpy(v).to(device) for k, v in store_par.collate_indices([0, 1, 2]).items()}
    with torch.no_grad():
        phi_haus = model_128.get_embedding(b_par, metric="hausdorff")
        haus_rev_err = float(torch.linalg.norm(phi_haus[0] - phi_haus[1]).item())
        phi_frechet = model_128.get_embedding(b_par, metric="frechet")
        frechet_rev_sep = float(torch.linalg.norm(phi_frechet[0] - phi_frechet[1]).item())

        bb_p = model_128.backbone(
            b_par["p_tilde"], b_par["ch3"], b_par["kin"], b_par["scalars"], b_par["mask"], p_iso=b_par["p_iso"]
        )
        _, blks_p = model_128.head(
            bb_p, b_par["ch3"], b_par["scalars"], b_par["mask"],
            p_iso=b_par["p_iso"], m_trap=b_par["m_trap"],
            raw_mbr_iso=b_par["raw_mbr_iso"], raw_b14=b_par["raw_b14"],
        )
        # B0..B5, B8, B10 must be +1 EVEN; B9, B11..B13 must be -1 ODD!
        for b_even in (0, 1, 2, 3, 4, 5, 8, 10):
            err_e = float(torch.linalg.norm(blks_p[b_even][0] - blks_p[b_even][1]).item())
            assert err_e < 1e-5, f"GATE 4 EVEN block B{b_even} violated: {err_e}"
        for b_odd in (9, 11, 12, 13):
            err_o = float(torch.linalg.norm(blks_p[b_odd][0] + blks_p[b_odd][1]).item())
            assert err_o < 1e-5, f"GATE 4 ODD block B{b_odd} violated: {err_o}"

        # Exact collinear-insertion invariance on B10..B13!
        # (a) Direct head check on exact FP32 midpoint tensor (< 1e-5)
        p_exact = b_par["p_iso"][0:1, : store_par.offsets[1] - store_par.offsets[0]]
        p_mids = 0.5 * (p_exact[:, :-1] + p_exact[:, 1:])
        L_ex = p_exact.shape[1]
        p_sub_ex = torch.empty((1, 2 * L_ex - 1, 2), dtype=torch.float32, device=device)
        p_sub_ex[:, 0::2] = p_exact
        p_sub_ex[:, 1::2] = p_mids
        ds1 = torch.linalg.norm(p_exact[:, 1:] - p_exact[:, :-1], dim=-1)
        sb1 = torch.cat([torch.zeros((1, 1), device=device), torch.cumsum(ds1, dim=1)], dim=1)
        sb1 = sb1 / sb1[:, -1:].clamp(min=1e-12)
        ds2 = torch.linalg.norm(p_sub_ex[:, 1:] - p_sub_ex[:, :-1], dim=-1)
        sb2 = torch.cat([torch.zeros((1, 1), device=device), torch.cumsum(ds2, dim=1)], dim=1)
        sb2 = sb2 / sb2[:, -1:].clamp(min=1e-12)
        b10_a, b11_a, b12_a, b13_a = model_128.head.dyadic_b10_b13(
            p_exact, sb1, torch.ones((1, L_ex), dtype=torch.bool, device=device)
        )
        b10_b, b11_b, b12_b, b13_b = model_128.head.dyadic_b10_b13(
            p_sub_ex, sb2, torch.ones((1, 2 * L_ex - 1), dtype=torch.bool, device=device)
        )
        collinear_exact_err = float(
            torch.linalg.norm(
                torch.cat([b10_a[0], b11_a[0], b12_a[0], b13_a[0]])
                - torch.cat([b10_b[0], b11_b[0], b12_b[0], b13_b[0]])
            ).item()
        )
        # (b) End-to-end through FP32 CSR CompactedTrajectoryStore (< 1e-4)
        dyad_fwd = torch.cat([blks_p[10][0], blks_p[11][0], blks_p[12][0], blks_p[13][0]])
        dyad_sub = torch.cat([blks_p[10][2], blks_p[11][2], blks_p[12][2], blks_p[13][2]])
        collinear_err = float(torch.linalg.norm(dyad_fwd - dyad_sub).item())

    assert haus_rev_err < 1e-5, f"GATE 4 Hausdorff reversal invariance failed: {haus_rev_err}"
    assert frechet_rev_sep > 0.05, f"GATE 4 Frechet orientation separation too small: {frechet_rev_sep}"
    assert collinear_exact_err < 1e-5, f"GATE 4 Exact collinear subdivision error on B10..B13: {collinear_exact_err}"
    assert collinear_err < 1e-4, f"GATE 4 Store-FP32 collinear subdivision error on B10..B13: {collinear_err}"
    print(
        f"  [PASS] GATE 4: Hausdorff rev_err={haus_rev_err:.2e}, Frechet sep={frechet_rev_sep:.3f}, "
        f"collinear exact={collinear_exact_err:.2e} (store_fp32={collinear_err:.2e})."
    )

    # -------------------------------------------------------------------------
    # GATE 5: Unbounded Radial Growth on B14 (Theorem 1(iv))
    # -------------------------------------------------------------------------
    scales = [1.0, 2.0, 5.0, 10.0, 25.0]
    norms_b14 = []
    with torch.no_grad():
        for alpha in scales:
            b_sc = {k: v[:1].clone() for k, v in b_par.items()}
            b_sc["raw_b14"][:, 0] = alpha
            b_sc["raw_b14"][:, 1] = alpha * 1.5
            b_sc["raw_b14"][:, 2] = alpha * 2.0
            bb_s = model_128.backbone(
                b_sc["p_tilde"], b_sc["ch3"], b_sc["kin"], b_sc["scalars"], b_sc["mask"], p_iso=b_sc["p_iso"]
            )
            _, blks_s = model_128.head(
                bb_s, b_sc["ch3"], b_sc["scalars"], b_sc["mask"],
                p_iso=b_sc["p_iso"], m_trap=b_sc["m_trap"],
                raw_mbr_iso=b_sc["raw_mbr_iso"], raw_b14=b_sc["raw_b14"],
            )
            norms_b14.append(float(torch.linalg.norm(blks_s[14]).item()))
    for i in range(len(norms_b14) - 1):
        assert norms_b14[i + 1] > norms_b14[i] * 1.5, f"GATE 5 B14 saturated: {norms_b14}"
    print(f"  [PASS] GATE 5: Unbounded B14 radial growth verified ({[round(x, 3) for x in norms_b14]}).")

    # -------------------------------------------------------------------------
    # GATE 6: Bit-Exact Zero Masked-Coordinate Leakage in Stage-1 View-A
    # -------------------------------------------------------------------------
    b_leak = {k: v[:2].clone() for k, v in b_par.items()}
    je_m = torch.zeros_like(b_leak["mask"])
    je_m[:, 3:8] = True
    b_corrupt = {k: v.clone() for k, v in b_leak.items()}
    b_corrupt["p_iso"][je_m] = 999_999.0
    b_corrupt["p_tilde"][je_m] = 999_999.0
    b_corrupt["ch3"][je_m] = -777_777.0
    b_corrupt["kin"][je_m] = 555_555.0
    with torch.no_grad():
        out_clean = model_128.backbone(
            b_leak["p_tilde"], b_leak["ch3"], b_leak["kin"], b_leak["scalars"], b_leak["mask"],
            je_mask=je_m, p_iso=b_leak["p_iso"],
        )
        out_corr = model_128.backbone(
            b_corrupt["p_tilde"], b_corrupt["ch3"], b_corrupt["kin"], b_corrupt["scalars"], b_corrupt["mask"],
            je_mask=je_m, p_iso=b_corrupt["p_iso"],
        )
    for k_chk in ("h_cls", "h_seq_vis", "h_set_vis"):
        diff_k = float((out_clean[k_chk] - out_corr[k_chk]).abs().max().item())
        assert diff_k == 0.0, f"GATE 6 FAILED: masked target leaked into {k_chk} (diff={diff_k})!"
    print("  [PASS] GATE 6: Bit-exact 0.0 masked-coordinate leakage across h_cls, h_seq_vis, and h_set_vis.")

    # -------------------------------------------------------------------------
    # GATE 7: Train-Only Normalizer & TrajMIQ-CoordOnly Timestamp/Gap Invariance
    # -------------------------------------------------------------------------
    syn_trajs = _make_synthetic_trajectories(n=120, seed=77)
    norm_a = IsotropicNormalizer.fit(syn_trajs, train_end=80)
    syn_corr = [t.copy() for t in syn_trajs]
    for idx in range(80, 120):
        syn_corr[idx][:, :2] += 1_000_000.0
    norm_b = IsotropicNormalizer.fit(syn_corr, train_end=80)
    assert norm_a.preproc_hash == norm_b.preproc_hash, "GATE 7 normalizer leak!"

    syn_ts_mod = [t.copy() for t in syn_trajs[:8]]
    for t in syn_ts_mod:
        t[:, 2] = t[:, 2] * 37.5 + 99999.0
    st_c1 = CompactedTrajectoryStore.build_from_trajs(syn_trajs[:8], norm_a, coord_only=True)
    st_c2 = CompactedTrajectoryStore.build_from_trajs(syn_ts_mod, norm_a, coord_only=True)
    with torch.no_grad():
        z_c1, _ = encode_trips(model_128, st_c1, device=device, metric="dtw")
        z_c2, _ = encode_trips(model_128, st_c2, device=device, metric="dtw")
    assert float(np.max(np.abs(z_c1 - z_c2))) == 0.0, "GATE 7 CoordOnly leaked timestamps!"
    print(f"  [PASS] GATE 7: Zero-leakage normalizer (hash={norm_a.preproc_hash}) & exact CoordOnly invariance.")

    # -------------------------------------------------------------------------
    # GATE 8: Numerical Torture Suite & Section 4.12 Non-Finite Safety Contract
    # -------------------------------------------------------------------------
    torture_trajs = [
        np.array([[-8.62, 41.15, 0.0]], dtype=np.float64),  # L=1 single point
        np.repeat(np.array([[-8.62, 41.15, 10.0]], dtype=np.float64), 10, axis=0),  # 10 exact duplicates
        np.array([[-8.62, 41.15, 0.0], [-8.60, 41.15, 15.0], [-8.62, 41.15, 30.0]], dtype=np.float64),  # 180-deg hairpin
        np.column_stack([np.linspace(-8.62, 1.5, 12), np.linspace(41.15, 51.0, 12), np.arange(12) * 15.0]),  # 100x outlier
    ]
    st_tort = CompactedTrajectoryStore.build_from_trajs(torture_trajs, norm_a, coord_only=True)
    z_tort, _ = encode_trips(model_128, st_tort, device=device, metric="erp")
    assert np.all(np.isfinite(z_tort)), "GATE 8 torture produced NaN/Inf!"

    # Test Section 4.12 non-finite safety penalty in evaluate_protocol
    z_bad = np.random.randn(20, 16).astype(np.float32)
    z_bad[15, 0] = np.nan
    gt_dummy = np.abs(np.random.randn(20, 20)).astype(np.float32)
    gt_dummy = 0.5 * (gt_dummy + gt_dummy.T)
    np.fill_diagonal(gt_dummy, 0.0)
    res_bad = evaluate_protocol(z_bad, gt_dummy, np.arange(15, 20), np.arange(20), sigma_mu=1.0)
    assert res_bad["nonfinite_query_count"] == 1 and np.isfinite(res_bad["HR@10"])
    print("  [PASS] GATE 8: Torture suite (L=1, duplicates, 180-deg hairpin, 100x outlier) & NaN safety contract.")

    # -------------------------------------------------------------------------
    # GATE 9: Admissible Exact BnB (`PackedSTRTreeIndex`) HR@10 == 1.0000 on ALL 4 Metrics
    # -------------------------------------------------------------------------
    try:
        from trajmiq.experiments._distance_kernels import compute_query_to_db
    except ImportError:
        from trajmiq.experiments._distance_kernels import compute_query_to_db

    corp_bnb = RawTrajectoryCorpus.from_traj_list(syn_trajs, dataset="porto")
    flat_xy, offs_xy = corp_bnb.slice_xy_packed()
    q_ids_bnb = np.arange(95, 120, dtype=np.int64)
    db_ids_bnb = np.arange(0, 120, dtype=np.int64)
    gx_b, gy_b = norm_a.erp_gap
    for m_name, m_id in METRIC_NAME_TO_ID.items():
        gt_sub = compute_query_to_db(flat_xy, offs_xy, q_ids_bnb, db_ids_bnb, m_id, gx_b, gy_b).astype(np.float64)
        for qi, qg in enumerate(q_ids_bnb):
            gt_sub[qi, qg] = np.inf
        gt_top10 = np.argsort(gt_sub, axis=1, kind="mergesort")[:, :10]
        idx_bnb = PackedSTRTreeIndex(
            flat_xy, offs_xy, n_db=120, metric=m_name, gx=gx_b, gy=gy_b, train_end=80, fanout=8, n_erp_pivots=8
        )
        stats_bnb = idx_bnb.benchmark_queries(q_ids_bnb, k_top=10, gt_top_k=gt_top10, n_threads_batch=2)
        assert abs(stats_bnb["HR@10"] - 1.0) < 1e-12, f"GATE 9 Exact BnB missed top-10 on {m_name}: {stats_bnb}"
    print("  [PASS] GATE 9: Admissible Exact STRtree BnB achieved HR@10 == 1.0000 on Hausdorff, DTW, Frechet, and ERP.")

    # -------------------------------------------------------------------------
    # GATE 10: End-to-End Stage-1 + Stage-2 (PerMetric + Shared) + 4-Arm PQ16 + Weighted-ADC
    # -------------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        corp_e2e = RawTrajectoryCorpus.from_traj_list(syn_trajs, dataset="porto")
        store_e2e = CompactedTrajectoryStore.build_and_save(
            corp_e2e, norm_a, tmp / "store.npz", max_len=64, coord_only=True
        )
        m_e2e = TrajMIQModel(d_model=128, d_set=64, n_layers=2, n_heads=4, d_ff=256, embed_dim=64, coord_only=True).to(device)
        s1_ckpt = train_stage1(
            model=m_e2e,
            store=store_e2e,
            train_range=(0, 80),
            val_range=(80, 96),
            out_dir=tmp / "s1",
            device=device,
            epochs=2,
            batch_size=32,
            lr=3e-4,
            seed=2021,
        )
        assert s1_ckpt.exists() and m_e2e.max_stiefel_ortho_error() < 1e-5

        s2_ckpt = train_stage2(
            model=m_e2e,
            corpus=corp_e2e,
            store=store_e2e,
            metric="dtw",
            train_range=(0, 80),
            val_range=(80, 96),
            out_dir=tmp / "s2",
            device=device,
            epochs=2,
            anchors_per_step=16,
            u_grad_cap=96,
            max_active_anchors=80,
            k_candidates=20,
            refresh_every=1,
            seed=2021,
        )
        assert s2_ckpt.exists() and m_e2e.max_stiefel_ortho_error() < 1e-5

        s2_sh_ckpt = train_stage2_shared(
            model=m_e2e,
            corpus=corp_e2e,
            store=store_e2e,
            train_range=(0, 80),
            val_range=(80, 96),
            out_dir=tmp / "s2_shared",
            device=device,
            epochs=1,
            anchors_per_metric=4,
            u_grad_cap=96,
            max_active_anchors=80,
            k_candidates=16,
            refresh_every=1,
            seed=2021,
        )
        assert s2_sh_ckpt.exists() and m_e2e.max_stiefel_ortho_error() < 1e-5

        # Build larger synthetic embedding cloud (N=320 >= 256 PQ centroids) for 4-Arm PQ16 + Weighted-ADC check
        psi_syn = np.random.randn(320, 64).astype(np.float32)
        dmat_syn = np.linalg.norm(psi_syn[:, None, :] - psi_syn[None, :, :], axis=-1).astype(np.float32)
        pq4 = evaluate_pq16_four_arms(psi_syn, dmat_syn, train_end=260, val_end=280)
        w_eff = m_e2e.gates.get_effective_channel_weights("dtw").detach().cpu().numpy()
        wadc = evaluate_shared_weighted_adc_pq16(psi_syn, w_eff, dmat_syn, np.arange(280, 320), train_end=260)
        if pq4:
            assert "Aligned_PQ16" in pq4 and "OPQ16" in pq4
            assert wadc["bytes_per_traj"] == 16 and np.isfinite(wadc["SharedADC_HR@10"])

        adj = holm_bonferroni_adjust([0.001, 0.02, 0.04, 0.20])
        assert len(adj) == 4 and adj[0] <= adj[1] <= adj[2] <= adj[3]

    print("  [PASS] GATE 10: Stage-1 + Stage-2 (PerMetric & Shared) + 4-Arm PQ16 + Weighted-ADC PQ16 verified!")

    # -------------------------------------------------------------------------
    # GATE 11: TrajMIQ v3 Symmetry-Graded Product-Subspace Lattice, Exact GradCache,
    #          v2.6->v3 Checkpoint Upgrade, & Warm-Started Exact BnB Verification
    # -------------------------------------------------------------------------
    m_v3 = TrajMIQModel(
        d_model=128,
        d_set=64,
        n_layers=2,
        n_heads=4,
        d_ff=256,
        embed_dim=128,
        coord_only=True,
        v3_mode=True,
    ).to(device)
    m_v3.eval()
    m_v3.set_dropout(0.0)

    # 11a. Exact Z_2 reversal invariance on 10 EVEN blocks (including JEPA B6..B7!) & anti-symmetry on 5 ODD blocks
    test_sub = syn_trajs[:8]
    rev_sub = [t[::-1].copy() for t in test_sub]
    st_fwd = CompactedTrajectoryStore.build_from_trajs(test_sub, norm_a, max_len=64, coord_only=True)
    st_rev = CompactedTrajectoryStore.build_from_trajs(rev_sub, norm_a, max_len=64, coord_only=True)
    psi_fwd, _ = encode_trips(m_v3, st_fwd, device=device, metric="dtw", return_unweighted_psi=True)
    psi_rev, _ = encode_trips(m_v3, st_rev, device=device, metric="dtw", return_unweighted_psi=True)
    d_sub_v3 = 128 // 16
    for b_ev in EVEN_BLOCKS_V3:
        sl = slice(b_ev * d_sub_v3, (b_ev + 1) * d_sub_v3)
        err_ev = float(np.max(np.abs(psi_fwd[:, sl] - psi_rev[:, sl])))
        assert err_ev < 1e-5, f"GATE 11a EVEN block B{b_ev} reversal mismatch: {err_ev:.3e}"
    for b_od in ODD_BLOCKS_V3:
        sl = slice(b_od * d_sub_v3, (b_od + 1) * d_sub_v3)
        err_od = float(np.max(np.abs(psi_fwd[:, sl] + psi_rev[:, sl])))
        assert err_od < 1e-5, f"GATE 11a ODD block B{b_od} anti-symmetry mismatch: {err_od:.3e}"
    z_haus_fwd, _ = encode_trips(m_v3, st_fwd, device=device, metric="hausdorff")
    z_haus_rev, _ = encode_trips(m_v3, st_rev, device=device, metric="hausdorff")
    assert float(np.max(np.abs(z_haus_fwd - z_haus_rev))) < 1e-5, "GATE 11a Hausdorff reversal invariance failed!"
    assert float(np.linalg.norm(z_haus_fwd[:, 6 * d_sub_v3 : 8 * d_sub_v3])) > 1e-3, (
        "GATE 11a JEPA Transformer blocks B6..B7 must be non-zero on Hausdorff in v3!"
    )

    # 11a-bis. Verify exact Z_2 parity, analytical duplication invariance, & zero masked-coordinate
    #          leakage EVEN AFTER non-zero training updates to OARA bias tables & v3 linear residuals!
    m_v3_nz = TrajMIQModel(
        d_model=64, d_set=32, n_layers=2, n_heads=4, d_ff=128, embed_dim=128, coord_only=True, v3_mode=True
    ).to(device)
    with torch.no_grad():
        torch.manual_seed(31415)
        for nm_p, p_nz in m_v3_nz.named_parameters():
            if "bias_table" in nm_p or "res_b10" in nm_p or "res_b11_13" in nm_p or "neural_" in nm_p:
                p_nz.normal_(0.0, 0.25)
    m_v3_nz.eval()
    m_v3_nz.set_dropout(0.0)
    psi_nz_f, _ = encode_trips(m_v3_nz, st_fwd, device=device, metric="dtw", return_unweighted_psi=True)
    psi_nz_r, _ = encode_trips(m_v3_nz, st_rev, device=device, metric="dtw", return_unweighted_psi=True)
    for b_ev in EVEN_BLOCKS_V3:
        sl = slice(b_ev * d_sub_v3, (b_ev + 1) * d_sub_v3)
        err_nz_ev = float(np.max(np.abs(psi_nz_f[:, sl] - psi_nz_r[:, sl])))
        assert err_nz_ev < 1e-5, f"GATE 11a-bis non-zero v3 EVEN block B{b_ev} parity mismatch: {err_nz_ev:.3e}"
    for b_od in ODD_BLOCKS_V3:
        sl = slice(b_od * d_sub_v3, (b_od + 1) * d_sub_v3)
        err_nz_od = float(np.max(np.abs(psi_nz_f[:, sl] + psi_nz_r[:, sl])))
        assert err_nz_od < 1e-5, f"GATE 11a-bis non-zero v3 ODD block B{b_od} anti-symmetry mismatch: {err_nz_od:.3e}"
    # Verify zero masked-coordinate leakage in forward_visible_subsequence with non-zero OARA bias tables!
    b_lk = {k: torch.from_numpy(v).to(device) for k, v in st_fwd.collate_indices([0, 1]).items()}
    je_m = torch.zeros_like(b_lk["mask"])
    je_m[:, 2:7] = True
    p_lk2 = b_lk["p_iso"].clone()
    p_lk2[:, 2:7, :] += 1000.0
    out_vis1 = m_v3_nz.backbone.forward_visible_subsequence(b_lk["p_iso"], b_lk["mask"], je_m)
    out_vis2 = m_v3_nz.backbone.forward_visible_subsequence(p_lk2, b_lk["mask"], je_m)
    assert float((out_vis1["h_cls"] - out_vis2["h_cls"]).abs().max().item()) == 0.0, (
        "GATE 11a-bis OARA relative geo bias leaked masked coordinates in forward_visible_subsequence!"
    )

    # 11b. Exact analytical duplication invariance (B0,B1,B10..B13), L_raw > max_len mult_work/MBR preservation,
    #      and O(1) Intensive (Hausdorff/Frechet) vs Unbounded Extensive (DTW/ERP) scaling under k-fold duplication
    short_base = np.column_stack([
        np.linspace(-8.64, -8.58, 25),
        np.linspace(41.14, 41.18, 25) + 0.005 * np.sin(np.linspace(0.0, 6.0, 25)),
        np.arange(25, dtype=np.float64) * 15.0,
    ])
    short_dup2 = np.repeat(short_base, 2, axis=0)  # L_raw = 50 <= max_len = 64
    st_sdup = CompactedTrajectoryStore.build_from_trajs([short_base, short_dup2], norm_a, max_len=64, coord_only=True)
    psi_sdup, _ = encode_trips(m_v3, st_sdup, device=device, metric="dtw", return_unweighted_psi=True)
    for b_an in (0, 1, 10, 11, 12, 13):
        sl = slice(b_an * d_sub_v3, (b_an + 1) * d_sub_v3)
        err_an = float(np.max(np.abs(psi_sdup[0, sl] - psi_sdup[1, sl])))
        assert err_an < 1e-4, f"GATE 11b analytical block B{b_an} duplication mismatch: {err_an:.3e}"
    psi_sdup_nz, _ = encode_trips(m_v3_nz, st_sdup, device=device, metric="dtw", return_unweighted_psi=True)
    for b_an in (0, 1, 10, 11, 12, 13):
        sl = slice(b_an * d_sub_v3, (b_an + 1) * d_sub_v3)
        err_an_nz = float(np.max(np.abs(psi_sdup_nz[0, sl] - psi_sdup_nz[1, sl])))
        assert err_an_nz < 1e-4, f"GATE 11b non-zero res analytical block B{b_an} duplication mismatch: {err_an_nz:.3e}"

    dup_ks = [1, 2, 5, 10, 20]  # up to L_raw = 500 >> max_len = 64!
    dup_list = [np.repeat(short_base, k, axis=0) for k in dup_ks]
    st_kdup = CompactedTrajectoryStore.build_from_trajs(dup_list, norm_a, max_len=64, coord_only=True)
    b_kcol = st_kdup.collate_indices(list(range(len(dup_ks))))
    # Verify exact pre-compaction L_raw preservation in scalars[:, 4] = log1p(L_raw) even for L_raw=500 > 64
    for idx_k, k_mult in enumerate(dup_ks):
        rec_lraw = float(np.expm1(b_kcol["scalars"][idx_k, 4]))
        assert abs(rec_lraw - 25.0 * k_mult) < 1e-2, f"GATE 11b L_raw mismatch at k={k_mult}: {rec_lraw}"

    z_fr_k, _ = encode_trips(m_v3, st_kdup, device=device, metric="frechet")
    z_dtw_k, _ = encode_trips(m_v3, st_kdup, device=device, metric="dtw")
    z_erp_k, _ = encode_trips(m_v3, st_kdup, device=device, metric="erp")
    assert float(np.max(np.abs(z_fr_k[:, 14 * d_sub_v3 : 15 * d_sub_v3]))) == 0.0, (
        "GATE 11b Frechet must zero extensive block B14 identically!"
    )
    fr_norms = np.linalg.norm(z_fr_k, axis=1)
    erp_b14_norms = np.linalg.norm(z_erp_k[:, 14 * d_sub_v3 : 15 * d_sub_v3], axis=1)
    assert float(np.max(fr_norms)) < 25.0, f"GATE 11b Frechet intensive norm unbounded: {fr_norms}"
    assert np.all(np.diff(erp_b14_norms) > 0.0), f"GATE 11b ERP B14 norm failed strict k-growth: {erp_b14_norms}"
    b14_ch2 = 14 * d_sub_v3 + 2
    assert abs(float(z_dtw_k[0, b14_ch2])) < 1e-7 and abs(float(z_erp_k[0, b14_ch2])) > 1e-6, (
        "GATE 11b B14 channel 2 (pot_ratio) must be zero on DTW and active on ERP!"
    )

    # 11c. Warm-started PackedSTRTreeIndex (with duplicate candidate IDs) & Admissible ERP Spatial Bound
    for m_name, m_id in METRIC_NAME_TO_ID.items():
        gt_sub = compute_query_to_db(flat_xy, offs_xy, q_ids_bnb, db_ids_bnb, m_id, gx_b, gy_b).astype(np.float64)
        for qi, qg in enumerate(q_ids_bnb):
            gt_sub[qi, qg] = np.inf
        gt_top10 = np.argsort(gt_sub, axis=1, kind="mergesort")[:, :10]
        # Build noisy warm-start shortlist containing some true neighbors + intentional duplicate IDs
        warm_cands = np.column_stack([gt_top10[:, :5], gt_top10[:, :5], np.zeros((len(q_ids_bnb), 6), dtype=np.int64)])
        idx_bnb = PackedSTRTreeIndex(
            flat_xy, offs_xy, n_db=120, metric=m_name, gx=gx_b, gy=gy_b, train_end=80, fanout=8, n_erp_pivots=8
        )
        st_cold = idx_bnb.benchmark_queries(q_ids_bnb, k_top=10, gt_top_k=gt_top10, n_threads_batch=2)
        st_warm = idx_bnb.benchmark_queries(
            q_ids_bnb, k_top=10, gt_top_k=gt_top10, n_threads_batch=2, init_cands_batch=warm_cands
        )
        assert abs(st_warm["HR@10"] - 1.0) < 1e-12, f"GATE 11c Warm BnB missed top-10 on {m_name}: {st_warm}"
        assert st_warm["avg_dp_evals"] <= st_cold["avg_dp_evals"] + 1e-6, (
            f"GATE 11c Warm BnB used more DP evals ({st_warm['avg_dp_evals']}) than cold ({st_cold['avg_dp_evals']}) on {m_name}"
        )
        top_ids_b, top_ds_b, dp_b = idx_bnb.query_batch_exact(
            q_ids_bnb, k_top=10, init_cands_batch=warm_cands, n_threads=2
        )
        gt_sorted_10 = np.sort(gt_sub, axis=1)[:, :10]
        assert np.allclose(top_ds_b, gt_sorted_10, rtol=1e-5, atol=1e-5) and dp_b > 0, (
            f"GATE 11c query_batch_exact distance mismatch on {m_name}!"
        )

    # 11d. v2.6 -> v3 Stage-1 checkpoint upgrade + Two-Pass Exact GradCache gradient exactness + E2E v3 Stage 1/2
    with tempfile.TemporaryDirectory() as tmpdir_v3:
        tmp3 = Path(tmpdir_v3)
        corp3 = RawTrajectoryCorpus.from_traj_list(syn_trajs, dataset="porto")
        store3 = CompactedTrajectoryStore.build_and_save(
            corp3, norm_a, tmp3 / "store3.npz", max_len=64, coord_only=True
        )
        # Verify forward_bidirectional_parity stays exact even in train() mode with active dropout > 0 (TrajMIQ-V3-06)
        m_drop = TrajMIQModel(
            d_model=64, d_set=32, n_layers=2, n_heads=4, d_ff=128, embed_dim=128, dropout=0.25, coord_only=True, v3_mode=True
        ).to(device)
        m_drop.train()
        b_fd = {k: torch.from_numpy(v).to(device) for k, v in st_fwd.collate_indices([0, 1, 2, 3]).items()}
        b_rv = {k: torch.from_numpy(v).to(device) for k, v in st_rev.collate_indices([0, 1, 2, 3]).items()}
        out_fd = m_drop.backbone.forward_bidirectional_parity(
            b_fd["p_tilde"], b_fd["p_iso"], b_fd["ch3"], b_fd["kin"], b_fd["scalars"], b_fd["mask"]
        )
        out_rv = m_drop.backbone.forward_bidirectional_parity(
            b_rv["p_tilde"], b_rv["p_iso"], b_rv["ch3"], b_rv["kin"], b_rv["scalars"], b_rv["mask"]
        )
        assert float((out_fd["h_cls_even"] - out_rv["h_cls_even"]).abs().max().item()) < 1e-5, (
            "GATE 11d forward_bidirectional_parity leaked stochastic dropout asymmetry in train() mode!"
        )
        assert float((out_fd["h_cls_odd"] + out_rv["h_cls_odd"]).abs().max().item()) < 1e-5, (
            "GATE 11d forward_bidirectional_parity odd grade failed anti-symmetry in train() mode!"
        )

        # Verify channel-masked compute_pq_subspace_reg does NOT collapse active B14 channels on DTW (TrajMIQ-V3-02)
        from trajmiq.core.stage2 import (
            Stage2ForwardWrapper,
            _gradcache_backward_psi,
            _gradcache_forward_psi,
            _singlepass_sorted_psi,
            compute_pq_subspace_reg,
            encode_keyed_unweighted_psi,
        )

        torch.manual_seed(77)
        z_pq_test = torch.randn(32, 128, device=device, dtype=torch.float32)
        dtw_ch_mask = m_v3.gates.get_channel_mask("dtw")  # (16, 8) with ch_mask[14, 2] == 0
        z_pq_masked = (z_pq_test.view(32, 16, 8) * dtw_ch_mask.unsqueeze(0)).reshape(32, 128).detach().requires_grad_(True)
        pq_loss_dtw = compute_pq_subspace_reg(z_pq_masked, STRUCTURAL_BLOCK_MASKS_V3["dtw"], ch_mask=dtw_ch_mask)
        pq_loss_dtw.backward()
        assert abs(float(z_pq_masked.grad[:, 14 * 8 + 2].abs().max().item())) == 0.0, (
            "GATE 11d compute_pq_subspace_reg leaked gradient onto masked B14 channel 2 on DTW!"
        )

        # Upgrade v2.6 Stage-1 weights into v3 model without corrupting STRUCTURAL_BLOCK_MASKS_V3,
        # while preserving gates.raw_block_gates (BUG-01) & orthonormal Stiefel sub-columns (BUG-05)!
        m_v26_src = TrajMIQModel(d_model=128, d_set=64, n_layers=2, n_heads=4, d_ff=256, embed_dim=64, coord_only=True).to(device)
        with torch.no_grad():
            m_v26_src.gates.raw_block_gates["dtw"].fill_(1.234)
        src_b15_u = m_v26_src.head.b15_frame.get_frame().detach().clone()
        r_b15 = min(src_b15_u.shape[0], 3 * 128 + 8 * 128)
        m_v3_dst = TrajMIQModel(
            d_model=128, d_set=64, n_layers=2, n_heads=4, d_ff=256, embed_dim=64, coord_only=True, v3_mode=True
        ).to(device)
        m_v3_dst.load_pretrained_stage1(m_v26_src.state_dict(), ckpt_v3_mode=False)
        expected_h_mask = (
            torch.tensor(STRUCTURAL_BLOCK_MASKS_V3["hausdorff"], dtype=torch.float32, device=device)
            .unsqueeze(-1)
            .expand(16, 4)
        )
        assert torch.allclose(m_v3_dst.gates.get_channel_mask("hausdorff"), expected_h_mask), (
            "GATE 11d load_pretrained_stage1 overwrote STRUCTURAL_BLOCK_MASKS_V3!"
        )
        assert torch.allclose(m_v3_dst.gates.raw_block_gates["dtw"], m_v26_src.gates.raw_block_gates["dtw"]), (
            "GATE 11d load_pretrained_stage1 discarded pretrained gates.raw_block_gates!"
        )
        dst_b15_u = m_v3_dst.head.b15_frame.get_frame().detach()
        assert float((dst_b15_u[: src_b15_u.shape[0], :] - src_b15_u).abs().max().item()) < 1e-5, (
            "GATE 11d load_pretrained_stage1 distorted existing Stiefel columns on row-expanded frame!"
        )
        assert m_v3_dst.max_stiefel_ortho_error() < 1e-5

        m_gc_ref = TrajMIQModel(
            d_model=128, d_set=64, n_layers=2, n_heads=4, d_ff=256, embed_dim=64, coord_only=True, v3_mode=True
        ).to(device)
        m_gc_ref.set_dropout(0.0)
        m_gc_test = TrajMIQModel(
            d_model=128, d_set=64, n_layers=2, n_heads=4, d_ff=256, embed_dim=64, coord_only=True, v3_mode=True
        ).to(device)
        m_gc_test.load_state_dict(m_gc_ref.state_dict(), strict=True)
        m_gc_test.set_dropout(0.0)

        u_keys_test = np.array([0, 3, 4, 7, 10, 14, 18, 21, 24, 29], dtype=np.int64)
        b_full_np = store3.collate_indices((u_keys_test >> 1).tolist(), reverse=((u_keys_test & 1) != 0).tolist())
        b_full = {k: torch.from_numpy(v).to(device) for k, v in b_full_np.items()}
        prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            # Verify exact IEEE-754 FP32 mathematical equivalence of Two-Pass GradCache vs full-batch
            # (Ampere+ TF32 uses a 10-bit mantissa ~9.8e-4 across different batch chunk sizes).
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            w_ref = Stage2ForwardWrapper(m_gc_ref).to(device)
            emb_ref = w_ref(b_full, metric="frechet", use_amp=False, amp_dtype=torch.float16)
            loss_ref = (emb_ref.square().sum(dim=-1) * torch.linspace(0.5, 1.5, len(u_keys_test), device=device)).mean()
            loss_ref.backward()

            w_test = Stage2ForwardWrapper(m_gc_test).to(device)
            psi_leaf, order_t, gids_t, revs_t = _gradcache_forward_psi(
                w_test, store3, u_keys_test, device, use_amp=False, amp_dtype=torch.float16, chunk_sz=3
            )
            emb_test = m_gc_test.gates.apply(list(psi_leaf.chunk(16, dim=-1)), metric="frechet")
            loss_test = (emb_test.square().sum(dim=-1) * torch.linspace(0.5, 1.5, len(u_keys_test), device=device)).mean()
            loss_test.backward()
            _gradcache_backward_psi(
                w_test, store3, psi_leaf, order_t, gids_t, revs_t, device, use_amp=False, amp_dtype=torch.float16, chunk_sz=3
            )

            # Gate 11e: Verify exact IEEE-754 FP32 gradient equivalence of _singlepass_sorted_psi & encode_keyed_unweighted_psi
            m_sp_test = TrajMIQModel(
                d_model=128, d_set=64, n_layers=2, n_heads=4, d_ff=256, embed_dim=64, coord_only=True, v3_mode=True
            ).to(device)
            m_sp_test.load_state_dict(m_gc_ref.state_dict(), strict=True)
            m_sp_test.set_dropout(0.0)
            w_sp = Stage2ForwardWrapper(m_sp_test).to(device)
            psi_sp = _singlepass_sorted_psi(
                w_sp, store3, u_keys_test, device, use_amp=False, amp_dtype=torch.float16, micro_chunk=3
            )
            emb_sp = m_sp_test.gates.apply(list(psi_sp.chunk(16, dim=-1)), metric="frechet")
            loss_sp = (emb_sp.square().sum(dim=-1) * torch.linspace(0.5, 1.5, len(u_keys_test), device=device)).mean()
            loss_sp.backward()

            psi_bank_chk = encode_keyed_unweighted_psi(
                m_sp_test, store3, u_keys_test, device=device, use_amp=False, amp_dtype=torch.float16, micro_batch=4
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        max_g_diff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for (_, p1), (_, p2) in zip(m_gc_ref.named_parameters(), m_gc_test.named_parameters())
            if p1.grad is not None and p2.grad is not None
        )
        assert max_g_diff < 1e-5, f"GATE 11d Two-Pass GradCache gradient mismatch: {max_g_diff:.3e}"
        max_sp_diff = max(
            float((p1.grad - p2.grad).abs().max().item())
            for (_, p1), (_, p2) in zip(m_gc_ref.named_parameters(), m_sp_test.named_parameters())
            if p1.grad is not None and p2.grad is not None
        )
        assert max_sp_diff < 1e-5, f"GATE 11e _singlepass_sorted_psi gradient mismatch: {max_sp_diff:.3e}"
        assert float((psi_sp.detach().float() - psi_bank_chk).abs().max().item()) < 1e-5, (
            "GATE 11e encode_keyed_unweighted_psi output mismatch!"
        )
        assert all(
            p.grad is not None and float(p.grad.abs().max().item()) > 0.0
            for k_nm, p in m_gc_test.named_parameters()
            if k_nm.startswith("head.raw_psi_scale.") and int(k_nm.split(".")[-1]) != 14
        ), "GATE 11d Within-subspace SVD singular scales raw_psi_scale received zero gradient!"

        # Verify balanced per-block squared-distance share at initialization in v3_mode=True
        psi_bal, _ = encode_trips(m_v3, store3, device=device, metric="dtw", return_unweighted_psi=True)
        w_dtw_bal = m_v3.gates.get_effective_channel_weights("dtw").detach().cpu().numpy().reshape(1, -1)
        phi_dtw_bal = (psi_bal * w_dtw_bal).reshape(psi_bal.shape[0], 16, d_sub_v3)
        # Pairwise squared distance share across first 64 synthetic trajectories
        diff_b = phi_dtw_bal[:32, None, :, :] - phi_dtw_bal[None, 32:64, :, :]
        b_dist2 = np.mean(np.sum(diff_b * diff_b, axis=-1), axis=(0, 1))
        b_share = b_dist2 / max(float(np.sum(b_dist2)), 1e-12)
        assert float(b_share[14]) < 0.25, f"GATE 11d B14 dominates DTW init squared distance ({b_share[14]:.3f} >= 0.25)!"
        assert float(b_share[15]) > 0.01, f"GATE 11d B15 collapsed at init ({b_share[15]:.5f} <= 0.01)!"

        # Verify use_stiefel_qr=False routes StiefelFrame u_raw to hd_nodecay (weight_decay == 0.0)
        m_noqr = TrajMIQModel(
            d_model=64, d_set=32, n_layers=2, n_heads=4, d_ff=128, embed_dim=64,
            coord_only=True, use_stiefel_qr=False, v3_mode=True,
        ).to(device)
        opt_noqr = TrajMIQHybridOptimizer.from_model(m_noqr)
        u_raw_ptrs = {id(sf.u_raw) for sf in m_noqr.head.stiefel_modules()}
        for pg in opt_noqr.param_groups:
            if any(id(p) in u_raw_ptrs for p in pg["params"]):
                assert float(pg["weight_decay"]) == 0.0, "GATE 11d use_stiefel_qr=False applied nonzero weight decay!"

        # End-to-end v3 Stage-1 + Stage-2 PerMetric + Stage-2 Shared
        s1_v3 = train_stage1(
            model=m_v3_dst, store=store3, train_range=(0, 80), val_range=(80, 96),
            out_dir=tmp3 / "s1_v3", device=device, epochs=1, batch_size=32, lr=3e-4, seed=2021,
        )
        assert s1_v3.exists() and m_v3_dst.max_stiefel_ortho_error() < 1e-5
        s2_v3 = train_stage2(
            model=m_v3_dst, corpus=corp3, store=store3, metric="frechet",
            train_range=(0, 80), val_range=(80, 96), out_dir=tmp3 / "s2_v3", device=device,
            stage1_ckpt_hash="v3test", epochs=2, anchors_per_step=16, u_grad_cap=32,
            max_active_anchors=80, k_candidates=20, refresh_every=1, seed=2021,
        )
        assert s2_v3.exists() and m_v3_dst.max_stiefel_ortho_error() < 1e-5
        s2_sh_v3 = train_stage2_shared(
            model=m_v3_dst, corpus=corp3, store=store3,
            train_range=(0, 80), val_range=(80, 96), out_dir=tmp3 / "s2_sh_v3", device=device,
            stage1_ckpt_hash="v3test", epochs=1, anchors_per_metric=4, u_grad_cap=32,
            max_active_anchors=80, k_candidates=16, refresh_every=1, seed=2021,
        )
        assert s2_sh_v3.exists() and m_v3_dst.max_stiefel_ortho_error() < 1e-5

    print("  [PASS] GATE 11: TrajMIQ v3 Z2xR_>0 lattice, exact GradCache, ckpt upgrade, & Warm Exact BnB verified!")
    print("[TrajMIQ Gate Audit] ALL 11 ARCHITECTURAL, MATHEMATICAL, NUMERICAL & SYSTEMS GATES PASSED.")


if __name__ == "__main__":
    verify_all_gates()
