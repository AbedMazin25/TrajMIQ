"""
Main Training, Multi-Metric Shared Indexing, Ablation, and Robustness CLI for TrajMIQ v2.6 (PVLDB Vol. 20).

Supports:
  1. Stage-1 Zero-Leakage Distance-Free Spatio-Temporal JEPA (`--mode stage1`, single-GPU or DDP `torchrun`)
  2. Stage-2 Sub-Quadratic Multi-Measure Specialization (`--mode stage2`, `TrajMIQ-PerMetric`)
  3. Stage-2 Single-Forward Shared 4-Metric Specialization (`--mode stage2_shared`, `TrajMIQ-Shared` -> 16 B/traj shared PQ16!)
  4. Combined Stage-1 -> Stage-2 pipeline (`--mode both`)
  5. Checkpoint evaluation + out-of-distribution robustness suite (`--mode eval_only --robustness`)
  6. Million-scale training scalability on `porto_1m` (`--dataset porto_1m --n-subset ...`)
  7. Complete architectural, loss, and `CoordOnly` vs `Full` ablation flags for Section 5.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist

_HERE = Path.cwd()

from trajmiq.core.constants import METRIC_NAMES
from trajmiq.core.eval import (
    encode_trips,
    evaluate_full_split_suite,
    evaluate_pq16_four_arms,
    evaluate_protocol,
    evaluate_shared_weighted_adc_pq16,
)
from trajmiq.core.head import TrajMIQModel
from trajmiq.core.preprocess import (
    CompactedTrajectoryStore,
    IsotropicNormalizer,
    RawTrajectoryCorpus,
    compute_coord_transport_128,
    load_raw_dataset,
)
from trajmiq.core.stage1 import train_stage1
from trajmiq.core.stage2 import train_stage2, train_stage2_shared


def _file_sha1_short(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:12]


def prepare_or_load_dataset_cache(
    dataset: str,
    data_root: Path,
    train_end: int,
    max_len: int = 256,
    n_subset: Optional[int] = None,
    coord_only: bool = True,
) -> Tuple[RawTrajectoryCorpus, IsotropicNormalizer, CompactedTrajectoryStore, np.ndarray]:
    """
    Load raw trajectory corpus and atomically build/load zero-leakage TrajMIQ v2.6 CSR cache:
      - normalizer.json (fitted strictly on `[0, train_end)`)
      - compacted_L{max_len}.npz (CSR store with `p_iso_flat`, `m_trap_flat`, `raw_mbr_iso`, `raw_b14`)
      - coord_transport_128.npy (deterministic closed-form multi-scale coordinate transport)
    """
    ds = dataset.lower()
    ds_dir = data_root / ds
    mode_tag = "coord" if coord_only else "full"
    tag = f"trajmiq_v26_t{train_end}_L{max_len}_{mode_tag}" + (f"_n{n_subset}" if n_subset else "")
    cache_dir = ds_dir / tag
    cache_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_raw_dataset(data_root, ds, limit_n=n_subset)

    norm_path = cache_dir / "normalizer.json"
    comp_path = cache_dir / f"compacted_L{max_len}.npz"
    ct_path = cache_dir / "coord_transport_128.npy"
    lock_path = cache_dir / ".build.lock"

    if not (norm_path.exists() and comp_path.exists() and ct_path.exists()):
        acquired = False
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            acquired = True
        except FileExistsError:
            print(f"[Cache] Waiting for peer worker building {cache_dir}...", flush=True)
            for _ in range(900):
                if norm_path.exists() and comp_path.exists() and ct_path.exists():
                    break
                time.sleep(1.0)

        if acquired:
            try:
                print(
                    f"[Cache] Building zero-leakage TrajMIQ v2.6 CSR cache for {ds} "
                    f"(N={corpus.n_trajs}, train_end={train_end}, L={max_len}, coord_only={coord_only})...",
                    flush=True,
                )
                normalizer = IsotropicNormalizer.fit_on_train(corpus, train_range=(0, train_end))
                tmp_norm = cache_dir / f"normalizer.{os.getpid()}.tmp"
                normalizer.save(tmp_norm)
                os.replace(tmp_norm, norm_path)

                tmp_comp = cache_dir / f"compacted.{os.getpid()}.npz"
                store_built = CompactedTrajectoryStore.build_and_save(
                    corpus, normalizer, tmp_comp, max_len=max_len, coord_only=coord_only
                )
                os.replace(tmp_comp, comp_path)

                ct128 = compute_coord_transport_128(store_built, normalizer)
                tmp_ct = cache_dir / f"ct128.{os.getpid()}.npy"
                with open(tmp_ct, "wb") as f_ct:
                    np.save(f_ct, ct128)
                os.replace(tmp_ct, ct_path)
            finally:
                if lock_path.exists():
                    try:
                        lock_path.unlink()
                    except OSError:
                        pass

    normalizer = IsotropicNormalizer.load(norm_path)
    store = CompactedTrajectoryStore.load(comp_path, normalizer=normalizer)
    ct128 = np.load(ct_path)
    return corpus, normalizer, store, ct128


def load_gt_distance_matrix(dataset: str, metric: str, data_root: Path) -> np.ndarray:
    """Load precomputed exact (N, N) float32 ground-truth distance matrix (.pkl or .npy)."""
    ds_dir = data_root / dataset.lower()
    meta_path = ds_dir / "meta.json"
    m_key = metric.lower()
    candidates: List[Path] = []
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        entry = meta.get("distances", {}).get(m_key)
        if entry is not None and "path" in entry:
            candidates.append(ds_dir / entry["path"])
    candidates.extend([
        ds_dir / f"dis_{m_key}.pkl",
        ds_dir / f"dis_{m_key}_10000.npy",
        ds_dir / f"dis_{m_key}_10000.pkl",
        ds_dir / f"dis_{m_key}.npy",
    ])
    for p in candidates:
        if p.exists():
            if p.suffix.lower() == ".pkl":
                with open(p, "rb") as f:
                    arr = pickle.load(f)
                return np.asarray(arr, dtype=np.float32)
            return np.load(p, mmap_mode=None).astype(np.float32)
    raise FileNotFoundError(
        f"Could not find GT distance matrix for {dataset}/{metric} under {ds_dir} "
        f"(checked {[str(c.name) for c in candidates]})"
    )


def run_robustness_suite(
    model: TrajMIQModel,
    corpus: RawTrajectoryCorpus,
    normalizer: IsotropicNormalizer,
    base_embeddings: np.ndarray,
    dist_matrix: np.ndarray,
    metric: str,
    sigma_mu: float,
    device: torch.device,
    val_end: int = 7000,
    max_len: int = 256,
) -> Dict[str, Any]:
    """
    Out-of-distribution trajectory perturbation & length-stratification suite
    evaluated strictly on unseen test queries `[val_end, N)` against gallery `[0, N)`:
      1. Sampling-rate degradation: keep 75%, 50%, 25% of GPS vertices on test queries.
      2. Spatial GPS noise: inject isotropic Gaussian jitter sigma in {10m, 30m, 50m}.
      3. Trajectory length quartiles Q1..Q4 on clean test queries.
    """
    n_total = corpus.n_trajs
    test_q = np.arange(val_end, n_total, dtype=np.int64)
    all_g = np.arange(0, n_total, dtype=np.int64)
    rng = np.random.default_rng(2027)
    out: Dict[str, Any] = {"subsampling": {}, "gps_jitter": {}, "length_quartiles": {}}

    # 1. Subsampling keep-rates on test queries
    for keep_rate in (0.75, 0.50, 0.25):
        pert_test: List[np.ndarray] = []
        for idx in test_q:
            t = corpus.get_traj(int(idx))
            L = len(t)
            if L <= 4:
                pert_test.append(t)
                continue
            n_keep = max(2, int(round(L * keep_rate)))
            chosen = np.sort(rng.choice(L, size=n_keep, replace=False))
            pert_test.append(t[chosen])
        p_store = CompactedTrajectoryStore.build_from_trajs(
            pert_test, normalizer, max_len=max_len, coord_only=model.coord_only
        )
        z_pert_q, _ = encode_trips(model, p_store, device=device, metric=metric, batch_size=256)
        z_mixed = base_embeddings.copy()
        z_mixed[test_q] = z_pert_q
        m_res = evaluate_protocol(z_mixed, dist_matrix, test_q, all_g, sigma_mu=sigma_mu)
        out["subsampling"][f"keep_{int(keep_rate * 100)}pct"] = {
            "HR@10": m_res["HR@10"],
            "HR@50": m_res["HR@50"],
            "R10@50": m_res["R10@50"],
            "Spearman": m_res["Spearman"],
        }

    # 2. Spatial GPS Gaussian noise (10m, 30m, 50m -> 1 deg lat ~ 111,111m)
    for meters in (10, 30, 50):
        deg_std = float(meters) / 111_111.0
        pert_test = []
        for idx in test_q:
            t = corpus.get_traj(int(idx)).copy()
            noise_xy = rng.normal(0.0, deg_std, size=(len(t), 2)).astype(t.dtype)
            t[:, :2] += noise_xy
            pert_test.append(t)
        p_store = CompactedTrajectoryStore.build_from_trajs(
            pert_test, normalizer, max_len=max_len, coord_only=model.coord_only
        )
        z_pert_q, _ = encode_trips(model, p_store, device=device, metric=metric, batch_size=256)
        z_mixed = base_embeddings.copy()
        z_mixed[test_q] = z_pert_q
        m_res = evaluate_protocol(z_mixed, dist_matrix, test_q, all_g, sigma_mu=sigma_mu)
        out["gps_jitter"][f"jitter_{meters}m"] = {
            "HR@10": m_res["HR@10"],
            "HR@50": m_res["HR@50"],
            "R10@50": m_res["R10@50"],
            "Spearman": m_res["Spearman"],
        }

    # 3. Length-stratified quartiles Q1..Q4 on clean test queries
    raw_lens = np.diff(corpus.offsets)
    test_lens = raw_lens[test_q].astype(np.float64)
    qs = np.quantile(test_lens, [0.0, 0.25, 0.50, 0.75, 1.0])
    for q_idx in range(4):
        lo, hi = qs[q_idx], qs[q_idx + 1]
        sel = (test_lens >= lo) & (test_lens < hi if q_idx < 3 else test_lens <= hi)
        sub_q = test_q[sel]
        if len(sub_q) >= 5:
            m_res = evaluate_protocol(base_embeddings, dist_matrix, sub_q, all_g, sigma_mu=sigma_mu)
            out["length_quartiles"][f"Q{q_idx + 1}"] = {
                "len_min": float(lo),
                "len_max": float(hi),
                "n_queries": int(len(sub_q)),
                "HR@10": m_res["HR@10"],
                "R10@50": m_res["R10@50"],
                "Spearman": m_res["Spearman"],
                "MAE": m_res["MAE"],
            }

    return out


def build_model_from_args(
    args: argparse.Namespace,
    device: torch.device,
    normalizer: Optional[IsotropicNormalizer] = None,
    v3_override: Optional[bool] = None,
) -> TrajMIQModel:
    v3_flag = bool(args.trajmiq_v3 if v3_override is None else v3_override)
    return TrajMIQModel(
        d_model=args.d_model,
        d_set=args.d_set,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        d_ff=args.d_ff,
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        r_clip=normalizer.r_clip if normalizer is not None else 4.0,
        l0_scale=normalizer.l0_scale if normalizer is not None else 50.0,
        l_arc0_scale=normalizer.l_arc0_scale if normalizer is not None else 1.0,
        t0_scale=normalizer.t0_scale if normalizer is not None else 300.0,
        v0_scale=normalizer.v0_scale if normalizer is not None else 1.0,
        erp_gap_iso=(
            (float(normalizer.erp_gap_iso[0]), float(normalizer.erp_gap_iso[1]))
            if normalizer is not None
            else (0.0, 0.0)
        ),
        coord_only=not args.full_kinematics,
        use_stiefel_qr=not args.no_stiefel_qr,
        use_gauss_lobatto=not args.no_gauss_lobatto,
        zero_dyadic_blocks=args.no_dyadic,
        zero_mass_blocks=args.no_mass_blocks,
        posthoc_dense_ablation=args.posthoc_dense_ablation,
        disable_measure_gates=args.no_measure_gates,
        sphere_l2_ablation=args.sphere_l2_ablation,
        v3_mode=v3_flag,
    ).to(device)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="TrajMIQ Stage-1 & Stage-2 Trainer / Evaluator")
    ap.add_argument("--dataset", type=str, default="porto", help="porto | tdrive | geolife | porto_1m")
    ap.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["stage1", "stage2", "stage2_shared", "both", "eval_only"],
    )
    ap.add_argument(
        "--metric",
        type=str.lower,
        default="dtw",
        choices=["dtw", "hausdorff", "frechet", "erp", "all"],
        help="dtw | hausdorff | frechet | erp | all",
    )
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--seed", type=int, default=2021)
    ap.add_argument(
        "--trajmiq-v3",
        action="store_true",
        help="Enable TrajMIQ v3 Z2 x R_>0 symmetry-graded lattice, Two-Pass Exact GradCache, L2-SP, and EMA",
    )

    # Split & scale parameters
    ap.add_argument("--train-end", type=int, default=6000)
    ap.add_argument("--val-end", type=int, default=7000)
    ap.add_argument("--n-subset", type=int, default=None, help="Optional subset size for porto_1m scaling")
    ap.add_argument("--max-len", type=int, default=256)

    # Architecture parameters (v2.6 default: <2.5 GB peak VRAM on 1080 Ti!)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-set", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--d-ff", type=int, default=768)
    ap.add_argument("--embed-dim", type=int, default=128, choices=[64, 128, 256, 512])
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--full-kinematics", action="store_true", help="Run TrajMIQ-Full (timestamp kinematics enabled)")

    # Stage 1 hyperparameters
    ap.add_argument("--s1-epochs", type=int, default=60)
    ap.add_argument("--s1-batch-size", type=int, default=64)
    ap.add_argument("--s1-lr", type=float, default=5e-4)

    # Stage 2 hyperparameters
    ap.add_argument("--s2-epochs", type=int, default=35)
    ap.add_argument("--s2-batch-size", type=int, default=32, help="Anchors per step B_a")
    ap.add_argument("--u-grad-cap", type=int, default=128, help="Max live unique keys in autograd graph")
    ap.add_argument("--s2-shard-size", type=int, default=25000)
    ap.add_argument("--s2-k-cand", type=int, default=64)
    ap.add_argument("--refresh-every", type=int, default=5)
    ap.add_argument("--s2-lr-bb", type=float, default=5e-5)
    ap.add_argument("--s2-lr-head", type=float, default=3e-4)
    ap.add_argument("--w-rank", type=float, default=0.5)
    ap.add_argument("--freeze-backbone", action="store_true")

    # Pretrained & Checkpoint controls
    ap.add_argument("--pretrained", type=str, default=None, help="Stage-1 stage1_best.pt path")
    ap.add_argument("--eval-ckpt", type=str, default=None, help="Stage-2 checkpoint path for eval_only")
    ap.add_argument("--scratch", action="store_true", help="Train Stage 2 from scratch (w/o Stage-1 JEPA)")

    # Ablations
    ap.add_argument("--dense-oracle-ablation", action="store_true", help="Arm B exact O(N^2) train oracle")
    ap.add_argument("--no-stiefel-qr", action="store_true")
    ap.add_argument("--no-gauss-lobatto", action="store_true")
    ap.add_argument("--no-dyadic", action="store_true")
    ap.add_argument("--no-mass-blocks", action="store_true")
    ap.add_argument("--posthoc-dense-ablation", action="store_true")
    ap.add_argument("--no-measure-gates", action="store_true")
    ap.add_argument("--no-coord-cominer", action="store_true")
    ap.add_argument("--sphere-l2-ablation", action="store_true", help="Unit-sphere collapse control")

    # Extras
    ap.add_argument("--save-per-query", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--pq-four-arms",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Theorem 3 4-arm PQ16 test",
    )
    ap.add_argument("--robustness", action="store_true", help="Run subsampling/jitter/length-quartile suite")
    ap.add_argument("--ddp", action="store_true", help="Enable DistributedDataParallel via torchrun")
    ap.add_argument("--data-dir", type=str, default=str(_HERE / "data"))
    ap.add_argument("--ckpt-root", type=str, default=str(_HERE / "model" / "checkpoints"))
    ap.add_argument("--results-root", type=str, default=str(_HERE / "results" / "trajmiq"))
    return ap.parse_args()


def _init_ddp_if_needed(args: argparse.Namespace) -> Tuple[torch.device, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.ddp or world_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=2))
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        return torch.device("cuda", local_rank), rank, world_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device, 0, 1


def _run_single_stage2_and_eval(
    args: argparse.Namespace,
    metric: str,
    s1_ckpt_path: Optional[Path],
    corpus: RawTrajectoryCorpus,
    normalizer: IsotropicNormalizer,
    store: CompactedTrajectoryStore,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[str, Any]:
    run_tag = f"{args.run_id}_{metric}" if args.metric.lower() == "all" else args.run_id
    ckpt_dir = Path(args.ckpt_root) / run_tag
    res_dir = Path(args.results_root) / run_tag
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)

    model = build_model_from_args(args, device, normalizer)
    s1_hash = "scratch"
    if s1_ckpt_path is not None and not args.scratch:
        ckpt = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
        for dim_k, arg_v in (("d_model", args.d_model), ("d_set", args.d_set)):
            if dim_k in ckpt and int(ckpt[dim_k]) != int(arg_v):
                raise ValueError(
                    f"Stage-1 checkpoint {s1_ckpt_path} has {dim_k}={ckpt[dim_k]} != CLI {arg_v}!"
                )
        missing, unexpected = model.load_pretrained_stage1(
            ckpt["model_state_dict"],
            ckpt_v3_mode=bool(ckpt.get("v3_mode", False)),
        )
        s1_hash = _file_sha1_short(s1_ckpt_path)
        if rank == 0:
            print(
                f"[Stage2:{metric}] Loaded Stage-1 {s1_ckpt_path} "
                f"(hash={s1_hash}, ckpt_v3={bool(ckpt.get('v3_mode', False))}->v3={model.v3_mode}, "
                f"missing={len(missing)}, unexp={len(unexpected)})",
                flush=True,
            )

    is_10k = args.dataset.lower() in ("porto", "tdrive", "geolife") and corpus.n_trajs == 10000
    full_gt_mat: Optional[np.ndarray] = None
    if is_10k:
        try:
            full_gt_mat = load_gt_distance_matrix(args.dataset, metric, Path(args.data_dir))
        except FileNotFoundError as exc:
            if rank == 0:
                print(f"[Stage2:{metric}] Note: {exc}; Stage 2 will compute val GT via Numba on the fly.", flush=True)

    if args.dense_oracle_ablation and full_gt_mat is None:
        raise RuntimeError(
            f"--dense-oracle-ablation requires precomputed full_gt_mat for {args.dataset}/{metric}; "
            "run trajmiq/experiments/compute_distances.py first."
        )
    dense_train_mat = (
        full_gt_mat[: args.train_end, : args.train_end]
        if (args.dense_oracle_ablation and full_gt_mat is not None)
        else None
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0_s2 = time.perf_counter()

    best_s2_path = train_stage2(
        model=model,
        corpus=corpus,
        store=store,
        metric=metric,
        train_range=(0, args.train_end),
        val_range=(args.train_end, args.val_end),
        out_dir=ckpt_dir,
        device=device,
        stage1_ckpt_hash=s1_hash,
        epochs=args.s2_epochs,
        anchors_per_step=args.s2_batch_size,
        u_grad_cap=args.u_grad_cap,
        max_active_anchors=args.s2_shard_size,
        k_candidates=args.s2_k_cand,
        refresh_every=args.refresh_every,
        lr_backbone=args.s2_lr_bb,
        lr_head=args.s2_lr_head,
        w_rank=args.w_rank,
        freeze_backbone=args.freeze_backbone,
        use_coord_cominer=not args.no_coord_cominer,
        dense_oracle_matrix=dense_train_mat,
        precomputed_val_gt=full_gt_mat,
        seed=args.seed,
        rank=rank,
        world_size=world_size,
    )
    s2_wall_sec = time.perf_counter() - t0_s2
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    if rank != 0:
        if dist.is_initialized():
            dist.barrier()
        return {}

    best_ckpt = torch.load(best_s2_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    sigma_mu = float(best_ckpt.get("sigma_mu", 1.0))
    oracle_calls = int(best_ckpt.get("oracle_calls", 0))

    z_all, encode_sec = encode_trips(model, store, device=device, metric=metric, batch_size=256)
    if args.sphere_l2_ablation:
        norms = np.linalg.norm(z_all, axis=1, keepdims=True)
        z_all = z_all / np.maximum(norms, 1e-8)

    np.save(ckpt_dir / f"embeddings_{metric}.npy", z_all)

    g_vec, a_val = model.gates.get_gates(metric)
    gate_info = {
        "block_gates": [float(x) for x in g_vec.detach().cpu().tolist()],
        "effective_channel_weights": model.gates.get_effective_channel_weights(metric).detach().cpu().tolist(),
        "global_scale": float(a_val.detach().cpu().item()),
        "mbr_pruning_factor_iso": model.gates.mbr_pruning_factor_iso(metric),
        "stiefel_max_ortho_err": model.max_stiefel_ortho_error(),
    }

    result_payload: Dict[str, Any] = {
        "run_id": run_tag,
        "dataset": args.dataset,
        "metric": metric,
        "variant": "TrajMIQ-Full" if args.full_kinematics else "TrajMIQ-CoordOnly",
        "v3_mode": bool(model.v3_mode),
        "seed": args.seed,
        "embed_dim": args.embed_dim,
        "n_trajectories": corpus.n_trajs,
        "train_end": args.train_end,
        "val_end": args.val_end,
        "preproc_hash": normalizer.preproc_hash,
        "stage1_ckpt_hash": s1_hash,
        "erp_gap": list(normalizer.erp_gap),
        "stage2_wall_sec": float(s2_wall_sec),
        "encode_all_sec": float(encode_sec),
        "peak_vram_mb": peak_vram_mb,
        "oracle_calls": oracle_calls,
        "oracle_fraction_of_n2": float(
            oracle_calls / max(1.0, 0.5 * args.train_end * (args.train_end - 1))
        ),
        "gate_info": gate_info,
        "stage2_summary": {
            "best_epoch": int(best_ckpt.get("epoch", 0)),
            "val_metrics": best_ckpt.get("val_metrics", {}),
            "sigma_mu": sigma_mu,
        },
    }

    if full_gt_mat is not None:
        eval_suite = evaluate_full_split_suite(
            embeddings=z_all,
            dist_matrix=full_gt_mat,
            train_end=args.train_end,
            val_end=args.val_end,
            sigma_mu=sigma_mu,
            include_pq16=True,
            return_per_query_test=args.save_per_query,
        )
        if args.save_per_query and "per_query" in eval_suite["test_vs_all"]:
            pq_dict = eval_suite["test_vs_all"].pop("per_query")
            np.savez_compressed(res_dir / "per_query_test.npz", **pq_dict)
        if args.pq_four_arms:
            eval_suite["pq16_four_arms"] = evaluate_pq16_four_arms(
                z_all, full_gt_mat, train_end=args.train_end, val_end=args.val_end, seed=args.seed
            )
        result_payload["evaluation"] = eval_suite

        t_all = eval_suite["test_vs_all"]
        t_only = eval_suite["test_vs_test"]
        pq16 = eval_suite.get("pq16_test_vs_all", {})
        print(
            f"[RESULT {run_tag}] ({peak_vram_mb:.0f}MB VRAM) test_vs_all: "
            f"HR@1={t_all['HR@1']:.4f} HR@10={t_all['HR@10']:.4f} "
            f"HR@50={t_all['HR@50']:.4f} R10@50={t_all['R10@50']:.4f} MRR={t_all['MRR']:.4f} "
            f"Spearman={t_all['Spearman']:.4f} Pearson={t_all['Pearson']:.4f} MAE={t_all['MAE']:.5f} | "
            f"test_vs_test HR@10={t_only['HR@10']:.4f} | PQ16 HR@10={pq16.get('PQ16_HR@10', -1.0):.4f}",
            flush=True,
        )

        if args.robustness:
            print(f"[Robustness {run_tag}] Running subsampling, GPS jitter, and length quartiles...", flush=True)
            result_payload["robustness"] = run_robustness_suite(
                model=model,
                corpus=corpus,
                normalizer=normalizer,
                base_embeddings=z_all,
                dist_matrix=full_gt_mat,
                metric=metric,
                sigma_mu=sigma_mu,
                device=device,
                val_end=args.val_end,
                max_len=args.max_len,
            )

    with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)
    if dist.is_initialized():
        dist.barrier()
    return result_payload


def _run_stage2_shared_and_eval(
    args: argparse.Namespace,
    s1_ckpt_path: Optional[Path],
    corpus: RawTrajectoryCorpus,
    normalizer: IsotropicNormalizer,
    store: CompactedTrajectoryStore,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[str, Any]:
    ckpt_dir = Path(args.ckpt_root) / args.run_id
    res_dir = Path(args.results_root) / args.run_id
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        res_dir.mkdir(parents=True, exist_ok=True)

    model = build_model_from_args(args, device, normalizer)
    s1_hash = "scratch"
    if s1_ckpt_path is not None and not args.scratch:
        ckpt = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
        for dim_k, arg_v in (("d_model", args.d_model), ("d_set", args.d_set)):
            if dim_k in ckpt and int(ckpt[dim_k]) != int(arg_v):
                raise ValueError(
                    f"Stage-1 checkpoint {s1_ckpt_path} has {dim_k}={ckpt[dim_k]} != CLI {arg_v}!"
                )
        model.load_pretrained_stage1(
            ckpt["model_state_dict"],
            ckpt_v3_mode=bool(ckpt.get("v3_mode", False)),
        )
        s1_hash = _file_sha1_short(s1_ckpt_path)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    best_sh_path = train_stage2_shared(
        model=model,
        corpus=corpus,
        store=store,
        train_range=(0, args.train_end),
        val_range=(args.train_end, args.val_end),
        out_dir=ckpt_dir,
        device=device,
        stage1_ckpt_hash=s1_hash,
        epochs=args.s2_epochs,
        anchors_per_metric=max(4, args.s2_batch_size // 4),
        u_grad_cap=args.u_grad_cap,
        max_active_anchors=args.s2_shard_size,
        k_candidates=args.s2_k_cand if args.trajmiq_v3 else min(48, args.s2_k_cand),
        refresh_every=args.refresh_every,
        lr_backbone=args.s2_lr_bb,
        lr_head=args.s2_lr_head,
        w_rank=args.w_rank,
        use_coord_cominer=not args.no_coord_cominer,
        seed=args.seed,
        rank=rank,
        world_size=world_size,
    )
    wall_sec = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    if rank != 0:
        if dist.is_initialized():
            dist.barrier()
        return {}

    best_ckpt = torch.load(best_sh_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"], strict=True)
    sigmas_dict = best_ckpt.get("sigmas", {})

    # Encode unweighted shared base embedding Psi(T) ONCE across the entire corpus!
    psi_all, encode_sec = encode_trips(
        model, store, device=device, metric="dtw", batch_size=256, return_unweighted_psi=True
    )
    np.save(ckpt_dir / "psi_shared.npy", psi_all)

    metrics_eval: Dict[str, Any] = {}
    is_10k = args.dataset.lower() in ("porto", "tdrive", "geolife") and corpus.n_trajs == 10000
    if is_10k:
        test_q = np.arange(args.val_end, corpus.n_trajs, dtype=np.int64)
        for m_name in METRIC_NAMES:
            try:
                gt_mat = load_gt_distance_matrix(args.dataset, m_name, Path(args.data_dir))
            except FileNotFoundError:
                continue
            w_ch = model.gates.get_effective_channel_weights(m_name).detach().cpu().numpy()  # (16, d_sub)
            if model.disable_measure_gates or model.head.posthoc_dense is not None or model.sphere_l2_ablation:
                phi_m, _ = encode_trips(model, store, device=device, metric=m_name, batch_size=256)
            else:
                phi_m = (psi_all * w_ch.reshape(1, -1)).astype(np.float32)
            sig_m = float(sigmas_dict.get(m_name, 1.0))
            suite_m = evaluate_full_split_suite(
                embeddings=phi_m,
                dist_matrix=gt_mat,
                train_end=args.train_end,
                val_end=args.val_end,
                sigma_mu=sig_m,
                include_pq16=True,
                return_per_query_test=False,
            )
            if model.head.posthoc_dense is None and not model.sphere_l2_ablation:
                w_eff = np.ones_like(w_ch) if model.disable_measure_gates else w_ch
                suite_m["shared_weighted_adc_pq16"] = evaluate_shared_weighted_adc_pq16(
                    psi_unweighted=psi_all,
                    block_weights=w_eff,
                    dist_matrix=gt_mat,
                    query_indices=test_q,
                    train_end=args.train_end,
                )
                wadc_val = suite_m["shared_weighted_adc_pq16"].get("SharedADC_HR@10")
                wadc_str = f"{wadc_val:.4f}" if wadc_val is not None else "N/A(skipped)"
            else:
                wadc_str = "N/A(ablation)"
            metrics_eval[m_name] = suite_m
            print(
                f"[TrajMIQ-Shared {args.run_id}:{m_name}] FlatL2 HR@10={suite_m['test_vs_all']['HR@10']:.4f} | "
                f"Shared-16B-WADC-PQ16 HR@10={wadc_str}",
                flush=True,
            )

    payload = {
        "run_id": args.run_id,
        "dataset": args.dataset,
        "variant": "TrajMIQ-Shared-Full" if args.full_kinematics else "TrajMIQ-Shared-CoordOnly",
        "v3_mode": bool(model.v3_mode),
        "seed": args.seed,
        "embed_dim": args.embed_dim,
        "preproc_hash": normalizer.preproc_hash,
        "stage1_ckpt_hash": s1_hash,
        "stage2_shared_wall_sec": float(wall_sec),
        "encode_shared_psi_sec": float(encode_sec),
        "peak_vram_mb": peak_vram_mb,
        "evaluation_by_metric": metrics_eval,
    }
    with open(res_dir / "metrics_shared.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    if dist.is_initialized():
        dist.barrier()
    return payload


def main() -> None:
    args = parse_args()
    device, rank, world_size = _init_ddp_if_needed(args)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    eval_ckpt_preloaded: Optional[Dict[str, Any]] = None
    if args.mode == "eval_only":
        assert args.eval_ckpt is not None, "--eval-ckpt is required for --mode eval_only"
        eval_ckpt_preloaded = torch.load(Path(args.eval_ckpt), map_location=device, weights_only=False)
        args.embed_dim = int(eval_ckpt_preloaded.get("embed_dim", args.embed_dim))
        args.d_model = int(eval_ckpt_preloaded.get("d_model", args.d_model))
        args.d_set = int(eval_ckpt_preloaded.get("d_set", args.d_set))
        args.n_layers = int(eval_ckpt_preloaded.get("n_layers", args.n_layers))
        args.n_heads = int(eval_ckpt_preloaded.get("n_heads", args.n_heads))
        args.d_ff = int(eval_ckpt_preloaded.get("d_ff", args.d_ff))
        if "coord_only" in eval_ckpt_preloaded:
            args.full_kinematics = not bool(eval_ckpt_preloaded["coord_only"])
        if "use_stiefel_qr" in eval_ckpt_preloaded:
            args.no_stiefel_qr = not bool(eval_ckpt_preloaded["use_stiefel_qr"])
        if "use_gauss_lobatto" in eval_ckpt_preloaded:
            args.no_gauss_lobatto = not bool(eval_ckpt_preloaded["use_gauss_lobatto"])
        if "zero_dyadic_blocks" in eval_ckpt_preloaded:
            args.no_dyadic = bool(eval_ckpt_preloaded["zero_dyadic_blocks"])
        if "zero_mass_blocks" in eval_ckpt_preloaded:
            args.no_mass_blocks = bool(eval_ckpt_preloaded["zero_mass_blocks"])
        if "posthoc_dense_ablation" in eval_ckpt_preloaded:
            args.posthoc_dense_ablation = bool(eval_ckpt_preloaded["posthoc_dense_ablation"])
        if "disable_measure_gates" in eval_ckpt_preloaded:
            args.no_measure_gates = bool(eval_ckpt_preloaded["disable_measure_gates"])
        if "sphere_l2_ablation" in eval_ckpt_preloaded:
            args.sphere_l2_ablation = bool(eval_ckpt_preloaded["sphere_l2_ablation"])

    coord_only = not args.full_kinematics
    if rank == 0:
        ver_str = "TrajMIQ v3" if (eval_ckpt_preloaded.get("v3_mode", args.trajmiq_v3) if eval_ckpt_preloaded else args.trajmiq_v3) else "TrajMIQ v2.6"
        print(
            f"[{ver_str}] run_id={args.run_id} dataset={args.dataset} mode={args.mode} "
            f"metric={args.metric} coord_only={coord_only} seed={args.seed} D={args.embed_dim} "
            f"device={device} world_size={world_size}",
            flush=True,
        )

    corpus, normalizer, store, _ = prepare_or_load_dataset_cache(
        dataset=args.dataset,
        data_root=Path(args.data_dir),
        train_end=args.train_end,
        max_len=args.max_len,
        n_subset=args.n_subset,
        coord_only=coord_only,
    )
    if dist.is_initialized():
        dist.barrier()

    s1_ckpt_path: Optional[Path] = Path(args.pretrained) if args.pretrained else None

    if args.mode in ("stage1", "both"):
        s1_dir = Path(args.ckpt_root) / (f"{args.run_id}_s1" if args.mode == "both" else args.run_id)
        s1_res_dir = Path(args.results_root) / (f"{args.run_id}_s1" if args.mode == "both" else args.run_id)
        if rank == 0:
            s1_dir.mkdir(parents=True, exist_ok=True)
            s1_res_dir.mkdir(parents=True, exist_ok=True)

        model_s1 = build_model_from_args(args, device, normalizer)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t0_s1 = time.perf_counter()
        s1_ckpt_path = train_stage1(
            model=model_s1,
            store=store,
            train_range=(0, args.train_end),
            val_range=(args.train_end, args.val_end),
            out_dir=s1_dir,
            device=device,
            epochs=args.s1_epochs,
            batch_size=args.s1_batch_size,
            lr=args.s1_lr,
            seed=args.seed,
            rank=rank,
            world_size=world_size,
        )
        s1_wall_sec = time.perf_counter() - t0_s1
        s1_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
            if device.type == "cuda"
            else 0.0
        )
        if rank == 0:
            s1_meta = {
                "run_id": args.run_id,
                "dataset": args.dataset,
                "coord_only": coord_only,
                "v3_mode": bool(model_s1.v3_mode),
                "stage1_wall_sec": float(s1_wall_sec),
                "peak_vram_mb": s1_vram_mb,
                "n_trajectories": corpus.n_trajs,
                "train_end": args.train_end,
                "preproc_hash": normalizer.preproc_hash,
                "ckpt_path": str(s1_ckpt_path),
            }
            with open(s1_res_dir / "stage1_metrics.json", "w", encoding="utf-8") as f:
                json.dump(s1_meta, f, indent=2)
            print(
                f"[Stage1] Completed in {s1_wall_sec:.1f}s (peak VRAM {s1_vram_mb:.1f} MB) -> {s1_ckpt_path}",
                flush=True,
            )

    if args.mode in ("stage2", "both"):
        metrics_to_run = (
            list(METRIC_NAMES) if args.metric.lower() == "all" else [args.metric.lower()]
        )
        for m_name in metrics_to_run:
            _run_single_stage2_and_eval(
                args=args,
                metric=m_name,
                s1_ckpt_path=s1_ckpt_path,
                corpus=corpus,
                normalizer=normalizer,
                store=store,
                device=device,
                rank=rank,
                world_size=world_size,
            )

    if args.mode == "stage2_shared":
        _run_stage2_shared_and_eval(
            args=args,
            s1_ckpt_path=s1_ckpt_path,
            corpus=corpus,
            normalizer=normalizer,
            store=store,
            device=device,
            rank=rank,
            world_size=world_size,
        )

    if args.mode == "eval_only":
        if rank == 0:
            assert eval_ckpt_preloaded is not None
            ckpt = eval_ckpt_preloaded
            v3_ckpt = bool(ckpt.get("v3_mode", args.trajmiq_v3))
            model = build_model_from_args(args, device, normalizer, v3_override=v3_ckpt)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            sigmas_map = ckpt.get("sigmas", {})
            eval_metrics_list = list(METRIC_NAMES) if args.metric.lower() == "all" else [args.metric.lower()]
            for m_name in eval_metrics_list:
                sigma_mu = float(sigmas_map.get(m_name, ckpt.get("sigma_mu", 1.0)))
                full_gt_mat = load_gt_distance_matrix(args.dataset, m_name, Path(args.data_dir))
                z_all, encode_sec = encode_trips(model, store, device=device, metric=m_name, batch_size=256)
                suite = evaluate_full_split_suite(
                    embeddings=z_all,
                    dist_matrix=full_gt_mat,
                    train_end=args.train_end,
                    val_end=args.val_end,
                    sigma_mu=sigma_mu,
                    include_pq16=True,
                    return_per_query_test=args.save_per_query,
                )
                if args.pq_four_arms:
                    suite["pq16_four_arms"] = evaluate_pq16_four_arms(
                        z_all, full_gt_mat, train_end=args.train_end, val_end=args.val_end, seed=args.seed
                    )
                run_tag_ev = f"{args.run_id}_{m_name}" if args.metric.lower() == "all" else args.run_id
                res_dir = Path(args.results_root) / run_tag_ev
                res_dir.mkdir(parents=True, exist_ok=True)
                if args.save_per_query and "per_query" in suite["test_vs_all"]:
                    pq_dict = suite["test_vs_all"].pop("per_query")
                    np.savez_compressed(res_dir / "per_query_test.npz", **pq_dict)
                payload: Dict[str, Any] = {
                    "run_id": run_tag_ev,
                    "dataset": args.dataset,
                    "metric": m_name,
                    "encode_all_sec": encode_sec,
                    "evaluation": suite,
                }
                if args.robustness:
                    payload["robustness"] = run_robustness_suite(
                        model=model,
                        corpus=corpus,
                        normalizer=normalizer,
                        base_embeddings=z_all,
                        dist_matrix=full_gt_mat,
                        metric=m_name,
                        sigma_mu=sigma_mu,
                        device=device,
                        val_end=args.val_end,
                        max_len=args.max_len,
                    )
                with open(res_dir / "metrics.json", "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)
                print(f"[EvalOnly {run_tag_ev}] test_vs_all HR@10={suite['test_vs_all']['HR@10']:.4f}", flush=True)
        if dist.is_initialized():
            dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
