"""
Leak-free isotropic preprocessing, exact pre-compaction extrema & extensive moments,
palindrome-symmetric arc-length compaction, bounded Menger curvature, true trapezoidal
arc-length vertex masses, and GPU-vectorized subsequence feature recomputation for TrajMIQ v2.6.

Strict PVLDB Zero-Leakage & Algebraic Parity Guarantees:
  1. ALL normalizers (`mu_lon`, `mu_lat`, `sigma_iso`, `l0_scale`, `l_arc0_scale`,
     `t0_scale`, `v0_scale`, `erp_gap`) are fit STRICTLY on `train=[0, train_end)`.
  2. Single global coordinate frame everywhere:
       p_iso   = (p - mu_train) / sigma_iso          (RAW UNCLIPPED, routed to Head B0..B15)
       p_tilde = clamp(p_iso, -R_clip, +R_clip)      (CLIPPED to [-R_clip, R_clip]^2 for RoPE)
     Zero per-trajectory recentering anywhere.
  3. True trapezoidal arc-length vertex masses `m_trap` and bounded Menger curvature
     `kappa_loc_i = asinh(4*Area_i / max(a_i*b_i*c_i, 1e-8))` are computed in FP64/FP32
     with palindrome-symmetric reduction so `T^rev` reverses them bit-identically.
  4. `TrajMIQ-CoordOnly` (`coord_only=True`, primary variant) strictly zeroes all temporal
     and ERP-gap channels (`ch3[:, 5:] = 0`, `kin[:, 4:] = 0`, `scalars[19:] = 0`).
"""

from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .constants import (
    L_MAX_DEFAULT,
    POINT_AUX_COORD_DIM,
    POINT_AUX_DIM,
    POINT_KIN_COORD_DIM,
    POINT_KIN_DIM,
    RAW_B14_DIM,
    R_CLIP_DEFAULT,
    TRAJ_SCALAR_COORD_DIM,
    TRAJ_SCALAR_DIM,
)

# Backwards-compatible alias
POINT_KIN_RAW_DIM: int = POINT_KIN_DIM


# ---------------------------------------------------------------------------
# Dataset loading (supports 10K trajectory_dataset.pkl and 1.001M packed NPZ)
# ---------------------------------------------------------------------------

@dataclass
class RawTrajectoryCorpus:
    """Flat CSR representation of variable-length (lon, lat, t) trajectories."""
    flat_xyt: np.ndarray   # (M_total, 3) float32: [lon, lat, timestamp_sec]
    offsets: np.ndarray    # (N + 1,) int64
    dataset: str
    split: Dict[str, Tuple[int, int]]
    meta: dict

    def __len__(self) -> int:
        return int(len(self.offsets) - 1)

    @property
    def n_trajs(self) -> int:
        return len(self)

    def __getitem__(self, idx: int) -> np.ndarray:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        return self.get_traj(idx)

    def __iter__(self):
        for i in range(len(self)):
            yield self.get_traj(i)

    def get_traj(self, idx: int) -> np.ndarray:
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        return self.flat_xyt[s:e]

    def slice_xy_packed(
        self, indices: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (flat_xy float64, offsets int64) for Numba distance kernels."""
        if indices is None:
            return np.ascontiguousarray(self.flat_xyt[:, :2], dtype=np.float64), self.offsets
        indices = np.asarray(indices, dtype=np.int64)
        lens = self.offsets[indices + 1] - self.offsets[indices]
        new_offsets = np.zeros(len(indices) + 1, dtype=np.int64)
        np.cumsum(lens, out=new_offsets[1:])
        out_xy = np.empty((int(new_offsets[-1]), 2), dtype=np.float64)
        for k, tid in enumerate(indices):
            s = int(self.offsets[tid])
            e = int(self.offsets[tid + 1])
            out_xy[new_offsets[k]:new_offsets[k + 1]] = self.flat_xyt[s:e, :2]
        return out_xy, new_offsets

    @classmethod
    def from_traj_list(
        cls,
        trajs: Sequence[np.ndarray],
        dataset: str = "custom",
        split: Optional[Dict[str, Tuple[int, int]]] = None,
        meta: Optional[dict] = None,
    ) -> "RawTrajectoryCorpus":
        """Build a RawTrajectoryCorpus in-memory from any sequence of (L_i, 2|3) arrays."""
        n = len(trajs)
        offsets = np.zeros(n + 1, dtype=np.int64)
        for i, t in enumerate(trajs):
            arr_i = np.asarray(t)
            n_pts = 1 if arr_i.ndim <= 1 else max(int(arr_i.shape[0]), 1)
            offsets[i + 1] = offsets[i] + n_pts
        total_pts = int(offsets[-1])
        flat_xyt = np.zeros((total_pts, 3), dtype=np.float32)
        dt_fallback = _default_sampling_dt(dataset)
        for i, t in enumerate(trajs):
            arr = np.asarray(t, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.shape[0] == 0:
                arr = np.zeros((1, 2), dtype=np.float64)
            L = arr.shape[0]
            s, e = int(offsets[i]), int(offsets[i + 1])
            flat_xyt[s:e, 0] = arr[:, 0].astype(np.float32)
            flat_xyt[s:e, 1] = arr[:, 1].astype(np.float32)
            if arr.shape[1] >= 3:
                t_rel = arr[:, 2] - arr[0, 2]
                if np.all(np.abs(t_rel) < 1e-6) and L > 1:
                    t_rel = np.arange(L, dtype=np.float64) * dt_fallback
                t_rel = np.maximum.accumulate(np.maximum(t_rel, 0.0))
                flat_xyt[s:e, 2] = t_rel.astype(np.float32)
            else:
                flat_xyt[s:e, 2] = np.arange(L, dtype=np.float32) * dt_fallback
        m_dict = dict(meta) if meta is not None else {}
        sp = split if split is not None else default_splits_for_dataset(dataset, n, m_dict)
        return cls(flat_xyt=flat_xyt, offsets=offsets, dataset=dataset, split=sp, meta=m_dict)


def default_splits_for_dataset(dataset: str, n_total: int, meta: dict) -> Dict[str, Tuple[int, int]]:
    """
    Canonical strict zero-leakage splits:
      - 10K datasets (porto, tdrive, geolife):
          train=[0, 6000), val=[6000, 7000), test=[7000, 10000)
      - Porto-1M (N_total = 1,001,000):
          DB=[0, 1,000,000) with train=[0, 50000), val=[50000, 51000),
          unlabeled=[51000, 1000000), and disjoint held-out test=[1000000, 1001000).
    """
    if dataset == "porto_1m" or n_total >= 100000:
        sp = meta.get("split", {})
        tr_default_hi = min(50000, max(1, int(0.6 * n_total)))
        tr = tuple(sp.get("train", [0, tr_default_hi]))
        va = tuple(sp.get("val", [tr[1], min(tr[1] + 1000, n_total)]))
        if "test_queries" in sp:
            te_raw = sp["test_queries"]
            if int(te_raw[1]) <= n_total:
                te = (int(te_raw[0]), int(te_raw[1]))
            else:
                te = (max(va[1], n_total - 1000), n_total)
        elif n_total >= 1001000:
            te = (1000000, min(1001000, n_total))
        else:
            te = (max(va[1], n_total - min(1000, n_total - va[1])), n_total)
        db = tuple(sp.get("db", [0, min(1000000, te[0] if te[0] > va[1] else n_total)]))
        return {
            "train": (int(tr[0]), int(tr[1])),
            "val": (int(va[0]), int(va[1])),
            "test": (int(te[0]), int(te[1])),
            "db": (int(db[0]), int(db[1])),
        }
    if n_total >= 3:
        n_train = max(1, min(n_total - 2, int(0.6 * n_total)))
        n_val_end = max(n_train + 1, min(n_total - 1, int(0.7 * n_total)))
    else:
        n_train = max(1, n_total)
        n_val_end = n_total
    return {
        "train": (0, n_train),
        "val": (n_train, n_val_end),
        "test": (n_val_end, n_total),
    }


def _default_sampling_dt(dataset: str) -> float:
    d = dataset.lower()
    if "porto" in d:
        return 15.0
    if "tdrive" in d:
        return 180.0
    if "geolife" in d:
        return 5.0
    return 15.0


def load_raw_dataset(
    data_root: Union[str, Path],
    dataset: Optional[str] = None,
    limit_n: Optional[int] = None,
) -> RawTrajectoryCorpus:
    """
    Load dataset into a compact CSR RawTrajectoryCorpus.
    Supports both `load_raw_dataset(data_root, dataset)` and 1-arg `load_raw_dataset(dataset_dir)`.
    """
    p_root = Path(data_root)
    if dataset is None:
        data_dir = p_root
        dataset = p_root.name
    else:
        cand = p_root / dataset
        if cand.exists():
            data_dir = cand
        elif p_root.name == dataset and p_root.exists():
            data_dir = p_root
        else:
            data_dir = cand

    meta_path = data_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    npz_path = data_dir / meta.get("packed_npz", "packed_trajs.npz")
    if npz_path.exists():
        z = np.load(npz_path, mmap_mode="r")
        offsets_full = z["offsets"]
        n_full = len(offsets_full) - 1
        n_use = min(n_full, int(limit_n)) if limit_n is not None else n_full
        offsets = np.asarray(offsets_full[: n_use + 1], dtype=np.int64).copy()
        pt_end = int(offsets[-1])
        pts_key = "flat_xyt" if "flat_xyt" in z.files else "points"
        pts_raw = np.asarray(z[pts_key][:pt_end], dtype=np.float32)
        if pts_raw.shape[1] >= 3:
            flat_xyt = pts_raw[:, :3].copy()
        else:
            flat_xyt = np.zeros((pt_end, 3), dtype=np.float32)
            flat_xyt[:, :2] = pts_raw[:, :2]
            dt_fb = _default_sampling_dt(dataset)
            for i in range(n_use):
                s, e = int(offsets[i]), int(offsets[i + 1])
                flat_xyt[s:e, 2] = np.arange(e - s, dtype=np.float32) * dt_fb
        splits = default_splits_for_dataset(dataset, n_use, meta)
        return RawTrajectoryCorpus(
            flat_xyt=flat_xyt, offsets=offsets,
            dataset=dataset, split=splits, meta=meta,
        )

    candidates = [
        meta.get("trajectories"),
        meta.get("traj_pkl"),
        "trajs_10000.pkl",
        "trajectory_dataset.pkl",
    ]
    traj_path = None
    for cand_name in candidates:
        if cand_name and (data_dir / cand_name).exists():
            traj_path = data_dir / cand_name
            break
    if traj_path is None:
        raise FileNotFoundError(f"Could not find trajectory pickle in {data_dir} (checked {candidates})")
    with open(traj_path, "rb") as f:
        trajs = pickle.load(f)
    if limit_n is not None:
        trajs = trajs[: int(limit_n)]

    n = len(trajs)
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i, t in enumerate(trajs):
        offsets[i + 1] = offsets[i] + max(len(t), 1)
    total_pts = int(offsets[-1])
    flat_xyt = np.zeros((total_pts, 3), dtype=np.float32)
    dt_fallback = _default_sampling_dt(dataset)

    for i, t in enumerate(trajs):
        arr = np.asarray(t, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            arr = np.zeros((1, 2), dtype=np.float64)
        L = arr.shape[0]
        s, e = int(offsets[i]), int(offsets[i + 1])
        flat_xyt[s:e, 0] = arr[:, 0].astype(np.float32)
        flat_xyt[s:e, 1] = arr[:, 1].astype(np.float32)
        if arr.shape[1] >= 3:
            t_rel = arr[:, 2] - arr[0, 2]
            if np.all(np.abs(t_rel) < 1e-6) and L > 1:
                t_rel = np.arange(L, dtype=np.float64) * dt_fallback
            t_rel = np.maximum.accumulate(np.maximum(t_rel, 0.0))
            flat_xyt[s:e, 2] = t_rel.astype(np.float32)
        else:
            flat_xyt[s:e, 2] = np.arange(L, dtype=np.float32) * dt_fallback

    splits = default_splits_for_dataset(dataset, n, meta)
    return RawTrajectoryCorpus(
        flat_xyt=flat_xyt, offsets=offsets,
        dataset=dataset, split=splits, meta=meta,
    )


# ---------------------------------------------------------------------------
# Strict Train-Only Isotropic Normalizer (Zero-Leakage Split Contract)
# ---------------------------------------------------------------------------

@dataclass
class IsotropicNormalizer:
    mu_lon: float
    mu_lat: float
    sigma_iso: float
    erp_gap_lon: float
    erp_gap_lat: float
    r_clip: float
    l0_scale: float
    t0_scale: float
    train_range: Tuple[int, int]
    preproc_hash: str
    l_arc0_scale: float = 1.0
    v0_scale: float = 1.0

    @classmethod
    def fit_on_train(
        cls,
        corpus: RawTrajectoryCorpus,
        train_range: Optional[Tuple[int, int]] = None,
        r_clip: float = R_CLIP_DEFAULT,
    ) -> "IsotropicNormalizer":
        if train_range is None:
            train_range = corpus.split["train"]
        lo, hi = int(train_range[0]), int(train_range[1])
        assert 0 <= lo < hi <= len(corpus), f"Invalid train_range {train_range}"

        pt_lo = int(corpus.offsets[lo])
        pt_hi = int(corpus.offsets[hi])
        train_xy = corpus.flat_xyt[pt_lo:pt_hi, :2].astype(np.float64)

        # Dataset-mean centering on train split (Section 2 unified p_iso frame)
        mu_lon = float(train_xy[:, 0].mean())
        mu_lat = float(train_xy[:, 1].mean())
        radii = np.hypot(train_xy[:, 0] - mu_lon, train_xy[:, 1] - mu_lat)
        sigma_iso = float(max(np.quantile(radii, 0.99), 1e-6))

        erp_gap_lon = mu_lon
        erp_gap_lat = mu_lat

        train_lens = (corpus.offsets[lo + 1:hi + 1] - corpus.offsets[lo:hi]).astype(np.float64)
        l0_scale = float(max(np.median(train_lens), 1.0))

        durs: List[float] = []
        arcs: List[float] = []
        speeds: List[float] = []
        inv_sig = 1.0 / sigma_iso
        for idx in range(lo, hi):
            s = int(corpus.offsets[idx])
            e = int(corpus.offsets[idx + 1])
            if e > s:
                durs.append(max(float(corpus.flat_xyt[e - 1, 2] - corpus.flat_xyt[s, 2]), 1.0))
            if e - s >= 2:
                seg_xy = (corpus.flat_xyt[s:e, :2].astype(np.float64) - np.array([mu_lon, mu_lat])) * inv_sig
                ds = np.hypot(np.diff(seg_xy[:, 0]), np.diff(seg_xy[:, 1]))
                arcs.append(float(ds.sum()))
                if len(speeds) < 20000:
                    dt = np.maximum(np.diff(corpus.flat_xyt[s:e, 2].astype(np.float64)), 1.0)
                    v_med = float(np.median(ds / dt))
                    if v_med > 0.0:
                        speeds.append(v_med)

        t0_scale = float(max(np.median(durs) if durs else 600.0, 1.0))
        l_arc0_scale = float(max(np.median(arcs) if arcs else 1.0, 1e-4))
        v0_scale = float(max(np.median(speeds) if speeds else (l_arc0_scale / t0_scale), 1e-6))

        payload = (
            f"v26|{mu_lon:.10f}|{mu_lat:.10f}|{sigma_iso:.10f}|"
            f"{l0_scale:.4f}|{l_arc0_scale:.6f}|{lo}|{hi}|{r_clip:.4f}"
        )
        preproc_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

        return cls(
            mu_lon=mu_lon,
            mu_lat=mu_lat,
            sigma_iso=sigma_iso,
            erp_gap_lon=erp_gap_lon,
            erp_gap_lat=erp_gap_lat,
            r_clip=float(r_clip),
            l0_scale=l0_scale,
            t0_scale=t0_scale,
            train_range=(lo, hi),
            preproc_hash=preproc_hash,
            l_arc0_scale=l_arc0_scale,
            v0_scale=v0_scale,
        )

    @property
    def erp_gap(self) -> Tuple[float, float]:
        return (self.erp_gap_lon, self.erp_gap_lat)

    @property
    def erp_gap_iso(self) -> np.ndarray:
        gx = (self.erp_gap_lon - self.mu_lon) / self.sigma_iso
        gy = (self.erp_gap_lat - self.mu_lat) / self.sigma_iso
        return np.array([gx, gy], dtype=np.float32)

    @property
    def erp_gap_tilde(self) -> np.ndarray:
        return np.clip(self.erp_gap_iso, -self.r_clip, self.r_clip).astype(np.float32)

    @classmethod
    def fit(
        cls,
        corpus_or_trajs: Union[RawTrajectoryCorpus, Sequence[np.ndarray]],
        train_end: int,
        r_clip: float = R_CLIP_DEFAULT,
    ) -> "IsotropicNormalizer":
        corpus = (
            corpus_or_trajs
            if isinstance(corpus_or_trajs, RawTrajectoryCorpus)
            else RawTrajectoryCorpus.from_traj_list(corpus_or_trajs)
        )
        return cls.fit_on_train(corpus, train_range=(0, int(train_end)), r_clip=r_clip)

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, Path]) -> "IsotropicNormalizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def normalize_xy_iso(self, xy: np.ndarray) -> np.ndarray:
        """Unclipped isotropic coordinates p_iso = (xy - mu_train) / sigma_iso."""
        out = np.empty((len(xy), 2), dtype=np.float32)
        out[:, 0] = ((xy[:, 0].astype(np.float64) - self.mu_lon) / self.sigma_iso).astype(np.float32)
        out[:, 1] = ((xy[:, 1].astype(np.float64) - self.mu_lat) / self.sigma_iso).astype(np.float32)
        return out

    def normalize_xy(self, xy: np.ndarray) -> np.ndarray:
        """Box-clamped RoPE coordinates p_tilde = clamp(p_iso, -r_clip, +r_clip)."""
        p_iso = self.normalize_xy_iso(xy)
        return np.clip(p_iso, -self.r_clip, self.r_clip).astype(np.float32)

    def to_dict(self) -> dict:
        return {
            "mu_lon": self.mu_lon,
            "mu_lat": self.mu_lat,
            "sigma_iso": self.sigma_iso,
            "erp_gap_lon": self.erp_gap_lon,
            "erp_gap_lat": self.erp_gap_lat,
            "r_clip": self.r_clip,
            "l0_scale": self.l0_scale,
            "t0_scale": self.t0_scale,
            "l_arc0_scale": self.l_arc0_scale,
            "v0_scale": self.v0_scale,
            "train_range": list(self.train_range),
            "preproc_hash": self.preproc_hash,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "IsotropicNormalizer":
        return cls(
            mu_lon=float(d["mu_lon"]),
            mu_lat=float(d["mu_lat"]),
            sigma_iso=float(d["sigma_iso"]),
            erp_gap_lon=float(d["erp_gap_lon"]),
            erp_gap_lat=float(d["erp_gap_lat"]),
            r_clip=float(d["r_clip"]),
            l0_scale=float(d["l0_scale"]),
            t0_scale=float(d["t0_scale"]),
            train_range=(int(d["train_range"][0]), int(d["train_range"][1])),
            preproc_hash=str(d["preproc_hash"]),
            l_arc0_scale=float(d.get("l_arc0_scale", 1.0)),
            v0_scale=float(d.get("v0_scale", 1.0)),
        )


# ---------------------------------------------------------------------------
# Reversal-Symmetric Geometry & Bounded Menger Curvature Helpers (NumPy + Torch)
# ---------------------------------------------------------------------------

def _symmetric_arclength_and_curvature_np(p_iso: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Given unclipped p_iso (L, 2) float32/float64, compute in FP64:
      - s_bar     : (L,) float32 in [0, 1], satisfying 1 - s_bar(T^rev)[L-1-i] == s_bar(T)[i]
      - m_trap    : (L,) float32 true trapezoidal arc-length masses (uniform 1/L fallback)
      - kappa_loc : (L,) float32 bounded Menger curvature asinh(4*Area / max(a*b*c, 1e-8))
      - l_arc     : float total arc length in isotropic units
    """
    L = int(p_iso.shape[0])
    if L <= 1:
        s_bar = np.zeros(L, dtype=np.float32)
        m_trap = np.ones(L, dtype=np.float32) / float(max(L, 1))
        kappa = np.zeros(L, dtype=np.float32)
        return s_bar, m_trap, kappa, 0.0

    p64 = p_iso.astype(np.float64)
    # (x_{i+1} - x_i)^2 == (x_i - x_{i+1})^2 bit-identically in IEEE-754
    dx = p64[1:, 0] - p64[:-1, 0]
    dy = p64[1:, 1] - p64[:-1, 1]
    ds = np.sqrt(dx * dx + dy * dy)  # (L-1,)

    cum_fwd = np.zeros(L, dtype=np.float64)
    np.cumsum(ds, out=cum_fwd[1:])
    cum_bwd = np.zeros(L, dtype=np.float64)
    np.cumsum(ds[::-1], out=cum_bwd[1:])
    cum_bwd = cum_bwd[::-1]
    l_arc = float(0.5 * (cum_fwd[-1] + cum_bwd[0]))

    if l_arc > 1e-8:
        s_sym = 0.5 * (cum_fwd + np.maximum(l_arc - cum_bwd, 0.0)) / l_arc
        s_bar = np.clip(s_sym, 0.0, 1.0).astype(np.float32)
        s_bar[0] = 0.0
        s_bar[-1] = 1.0
        m64 = np.zeros(L, dtype=np.float64)
        m64[0] = 0.5 * ds[0]
        m64[-1] = 0.5 * ds[-1]
        if L > 2:
            m64[1:-1] = 0.5 * (ds[:-1] + ds[1:])
        m_trap = m64.astype(np.float32)
    else:
        s_bar = np.linspace(0.0, 1.0, L, dtype=np.float32)
        m_trap = np.full(L, 1.0 / float(L), dtype=np.float32)

    kappa = np.zeros(L, dtype=np.float32)
    if L >= 3:
        # Vectors from p_i to neighbors p_{i-1} and p_{i+1}: under reversal (u, v) <-> (v, u)
        u = p64[:-2] - p64[1:-1]  # (L-2, 2)
        v = p64[2:] - p64[1:-1]   # (L-2, 2)
        a = ds[:-1]
        b = ds[1:]
        cdx = p64[2:, 0] - p64[:-2, 0]
        cdy = p64[2:, 1] - p64[:-2, 1]
        c = np.sqrt(cdx * cdx + cdy * cdy)
        # |u_x * v_y - u_y * v_x| == |v_x * u_y - v_y * u_x| bit-identically in IEEE-754!
        cross_abs = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        two_area = cross_abs  # 4 * Area_i = 2 * |u x v|
        denom = np.maximum((a * b) * c, 1e-8)
        kappa[1:-1] = np.arcsinh(2.0 * two_area / denom).astype(np.float32)

    return s_bar, m_trap, kappa, l_arc


def _palindrome_segment_splits(L_raw: int, max_len: int) -> List[np.ndarray]:
    """
    Partition [0 .. L_raw-1] into `max_len` non-empty contiguous index segments
    with exact endpoints `[0]` and `[L_raw-1]` and palindrome-symmetric interior
    bin sizes `sizes[k] == sizes[n_mid - 1 - k]`, so `compact(T^rev) == reverse(compact(T))`!
    """
    n_mid = max_len - 2
    M = L_raw - 2
    # If n_mid is even and M is odd, an exact integer palindrome of length n_mid cannot sum to an odd M;
    # reduce n_mid by 1 (still <= max_len - 1 total compacted points) so n_mid is odd and exact symmetry holds!
    if (n_mid % 2 == 0) and (M % 2 == 1) and n_mid >= 2:
        n_mid -= 1
    base = M // n_mid
    rem = M % n_mid
    sizes = np.full(n_mid, base, dtype=np.int64)
    # Distribute remainder `rem` symmetrically from outside-in (and exact center when rem is odd)
    half_rem = rem // 2
    for k in range(half_rem):
        sizes[k] += 1
        sizes[n_mid - 1 - k] += 1
    if rem % 2 == 1:
        sizes[n_mid // 2] += 1

    cuts = np.zeros(n_mid + 1, dtype=np.int64)
    np.cumsum(sizes, out=cuts[1:])
    interior = [np.arange(1 + int(cuts[k]), 1 + int(cuts[k + 1]), dtype=np.int64) for k in range(n_mid)]
    return [np.array([0], dtype=np.int64)] + interior + [np.array([L_raw - 1], dtype=np.int64)]


def _build_compacted_features_np(
    p_iso_c: np.ndarray,
    mult_c: np.ndarray,
    t_c: np.ndarray,
    raw_mbr_iso: np.ndarray,
    raw_b14: np.ndarray,
    raw_std_xy: np.ndarray,
    t_dur: float,
    start_gap_d: float,
    end_gap_d: float,
    norm: IsotropicNormalizer,
    coord_only: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build `(p_tilde_c, m_trap_c, ch3_c, kin_c, scalars)` from compacted `p_iso_c`
    and pre-compaction exact statistics.
    """
    L = int(p_iso_c.shape[0])
    r_clip = float(norm.r_clip)
    p_tilde_c = np.clip(p_iso_c, -r_clip, r_clip).astype(np.float32)

    s_bar_c, m_trap_c, kappa_c, l_arc_c = _symmetric_arclength_and_curvature_np(p_iso_c)
    m_max = float(max(np.max(m_trap_c) if L > 0 else 1.0, 1e-8))
    m_frac_c = (m_trap_c / m_max).astype(np.float32) if l_arc_c > 1e-8 else np.ones(L, dtype=np.float32)

    total_mult = float(max(np.sum(mult_c), 1.0))
    cum_m_bar = (np.cumsum(mult_c, dtype=np.float64) / total_mult).astype(np.float32)

    # Sequential kinematics on p_iso_c
    cos_th = np.ones(L, dtype=np.float32)
    sin_th = np.zeros(L, dtype=np.float32)
    cos_dth = np.ones(L, dtype=np.float32)
    sin_dth = np.zeros(L, dtype=np.float32)
    dt_speed = np.zeros(L, dtype=np.float32)
    accel_dt = np.zeros(L, dtype=np.float32)

    if L >= 2:
        p64 = p_iso_c.astype(np.float64)
        dp = np.zeros((L, 2), dtype=np.float64)
        dp[1:] = p64[1:] - p64[:-1]
        dp[0] = dp[1]
        step_len = np.hypot(dp[:, 0], dp[:, 1])
        denom = np.maximum(step_len, 1e-8)
        cth = dp[:, 0] / denom
        sth = dp[:, 1] / denom
        # Zero-step fallback
        zero_step = step_len <= 1e-8
        cth[zero_step] = 1.0
        sth[zero_step] = 0.0
        cos_th = cth.astype(np.float32)
        sin_th = sth.astype(np.float32)
        cos_dth[1:] = np.clip(cth[1:] * cth[:-1] + sth[1:] * sth[:-1], -1.0, 1.0).astype(np.float32)
        sin_dth[1:] = np.clip(cth[:-1] * sth[1:] - sth[:-1] * cth[1:], -1.0, 1.0).astype(np.float32)

        if not coord_only:
            t64 = t_c.astype(np.float64)
            dt = np.ones(L, dtype=np.float64)
            dt[1:] = np.maximum(t64[1:] - t64[:-1], 1.0)
            dt[0] = dt[1]
            v = step_len / dt
            v0 = max(float(norm.v0_scale), 1e-6)
            dt_speed = np.arcsinh(v / v0).astype(np.float32)
            dv = np.zeros(L, dtype=np.float64)
            dv[1:] = v[1:] - v[:-1]
            accel_dt = np.arcsinh(dv / v0).astype(np.float32)

    if coord_only:
        t_norm = np.zeros(L, dtype=np.float32)
        log1p_tdur_pt = np.zeros(L, dtype=np.float32)
        erp_gap_pt = np.zeros(L, dtype=np.float32)
    else:
        t_norm = (t_c / max(t_dur, 1.0)).astype(np.float32) if t_dur > 0.0 else np.zeros(L, dtype=np.float32)
        log1p_tdur_pt = np.full(L, np.log1p(max(t_dur, 0.0) / max(norm.t0_scale, 1.0)), dtype=np.float32)
        g_iso = norm.erp_gap_iso
        erp_gap_pt = np.arcsinh(
            np.hypot(p_iso_c[:, 0] - g_iso[0], p_iso_c[:, 1] - g_iso[1]) / max(r_clip, 1e-6)
        ).astype(np.float32)

    ch3_c = np.stack([
        s_bar_c,
        np.log1p(np.maximum(m_trap_c, 0.0)).astype(np.float32),
        m_frac_c,
        kappa_c,
        cum_m_bar,
        t_norm,
        log1p_tdur_pt,
        dt_speed,
        erp_gap_pt,
    ], axis=-1).astype(np.float32)

    kin_c = np.stack([
        cos_th,
        sin_th,
        cos_dth,
        sin_dth,
        accel_dt,
    ], axis=-1).astype(np.float32)

    # Global trajectory scalars (24-D, NO 1/min_x singularity!)
    l_raw_val = float(raw_b14[0] * norm.l0_scale)
    l_arc_val = float(raw_b14[1] * norm.l_arc0_scale)
    rad_ratio = float(raw_b14[2])
    erp_ratio = float(raw_b14[3])
    mean_x, mean_y = float(raw_b14[4]), float(raw_b14[5])
    min_x, max_x, min_y, max_y = [float(x) for x in raw_mbr_iso]

    p_start = p_iso_c[0]
    p_end = p_iso_c[-1]
    chord = float(np.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]))
    start_asinh = np.arcsinh(p_start / max(r_clip, 1e-6))
    end_asinh = np.arcsinh(p_end / max(r_clip, 1e-6))

    scalars = np.zeros(TRAJ_SCALAR_DIM, dtype=np.float32)
    scalars[0:4] = raw_mbr_iso
    scalars[4] = np.log1p(max(l_raw_val, 0.0))
    scalars[5] = np.log1p(max(l_arc_val, 0.0))
    scalars[6] = rad_ratio
    scalars[7] = mean_x
    scalars[8] = mean_y
    scalars[9] = float(raw_std_xy[0])
    scalars[10] = float(raw_std_xy[1])
    scalars[11] = max(max_x - min_x, 0.0)
    scalars[12] = max(max_y - min_y, 0.0)
    scalars[13] = float(start_asinh[0])
    scalars[14] = float(start_asinh[1])
    scalars[15] = float(end_asinh[0])
    scalars[16] = float(end_asinh[1])
    scalars[17] = np.log1p(max(chord, 0.0))
    scalars[18] = np.log1p(max(l_arc_val, 0.0) / max(chord, 1e-4))

    if not coord_only:
        scalars[19] = np.log1p(max(t_dur, 0.0))
        scalars[20] = max(t_dur, 0.0) / max(norm.t0_scale, 1.0)
        scalars[21] = erp_ratio
        scalars[22] = np.log1p(max(start_gap_d, 0.0))
        scalars[23] = np.log1p(max(end_gap_d, 0.0))

    return p_tilde_c, m_trap_c, ch3_c, kin_c, scalars


def compact_trajectory_arclength(
    raw_xyt: np.ndarray,
    norm: IsotropicNormalizer,
    max_len: int = L_MAX_DEFAULT,
    coord_only: bool = False,
    return_extended: bool = False,
):
    """
    Process one raw trajectory `(L_raw, 2|3)` into compacted `(L <= max_len)` arrays.

    By default returns `(p_tilde_c, ch3_c, kin_c, scalars)` for backwards compatibility;
    when `return_extended=True`, returns `(p_iso_c, p_tilde_c, m_trap_c, ch3_c, kin_c,
    scalars, raw_mbr_iso, raw_b14)`.
    """
    arr = np.asarray(raw_xyt, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        arr = np.zeros((1, 3), dtype=np.float64)
    L_raw = int(arr.shape[0])

    p_iso_raw = norm.normalize_xy_iso(arr[:, :2])  # (L_raw, 2) float32 UNCLIPPED
    p64 = p_iso_raw.astype(np.float64)
    if arr.shape[1] >= 3:
        t_sec = np.maximum(arr[:, 2] - float(arr[0, 2]), 0.0)
    else:
        t_sec = np.arange(L_raw, dtype=np.float64) * 15.0
    t_dur = float(max(t_sec[-1] if L_raw > 0 else 0.0, 0.0))

    # Exact pre-compaction raw extrema & extensive moments (Theorem 1(ii) & 1(iv))
    raw_mbr_iso = np.array([
        float(np.min(p64[:, 0])),
        float(np.max(p64[:, 0])),
        float(np.min(p64[:, 1])),
        float(np.max(p64[:, 1])),
    ], dtype=np.float32)

    if L_raw >= 2:
        ds_raw = np.sqrt((p64[1:, 0] - p64[:-1, 0]) ** 2 + (p64[1:, 1] - p64[:-1, 1]) ** 2)
        # Palindrome-symmetric sum
        l_arc_raw = float(0.5 * (np.sum(ds_raw) + np.sum(ds_raw[::-1])))
    else:
        l_arc_raw = 0.0

    radii_raw = np.sqrt(p64[:, 0] ** 2 + p64[:, 1] ** 2)
    radial_sum = float(0.5 * (np.sum(radii_raw) + np.sum(radii_raw[::-1])))

    g_iso = norm.erp_gap_iso.astype(np.float64)
    gap_d_raw = np.sqrt((p64[:, 0] - g_iso[0]) ** 2 + (p64[:, 1] - g_iso[1]) ** 2)
    erp_gap_sum = float(0.5 * (np.sum(gap_d_raw) + np.sum(gap_d_raw[::-1])))

    mean_x = float(0.5 * (np.mean(p64[:, 0]) + np.mean(p64[::-1, 0])))
    mean_y = float(0.5 * (np.mean(p64[:, 1]) + np.mean(p64[::-1, 1])))
    raw_std_xy = np.array([
        float(np.std(p64[:, 0])) if L_raw > 1 else 0.0,
        float(np.std(p64[:, 1])) if L_raw > 1 else 0.0,
    ], dtype=np.float32)

    raw_b14 = np.array([
        float(L_raw) / max(norm.l0_scale, 1.0),
        l_arc_raw / max(norm.l_arc0_scale, 1e-4),
        radial_sum / max(norm.l0_scale, 1.0),
        0.0 if coord_only else (erp_gap_sum / max(norm.l0_scale, 1.0)),
        mean_x,
        mean_y,
    ], dtype=np.float32)

    if L_raw <= max_len:
        p_iso_c = p_iso_raw
        mult_c = np.ones(L_raw, dtype=np.float32)
        t_c = t_sec.astype(np.float32)
    else:
        segs = _palindrome_segment_splits(L_raw, max_len)
        L = len(segs)
        p_iso_c = np.empty((L, 2), dtype=np.float32)
        mult_c = np.empty(L, dtype=np.float32)
        t_c = np.empty(L, dtype=np.float32)
        for j, seg in enumerate(segs):
            if j == 0:
                p_iso_c[j] = p_iso_raw[0]
            elif j == L - 1:
                p_iso_c[j] = p_iso_raw[-1]
            else:
                pts = p64[seg]
                # Palindrome-symmetric segment mean
                p_iso_c[j, 0] = float(0.5 * (pts[:, 0].mean() + pts[::-1, 0].mean()))
                p_iso_c[j, 1] = float(0.5 * (pts[:, 1].mean() + pts[::-1, 1].mean()))
            mult_c[j] = float(len(seg))
            t_c[j] = float(t_sec[seg].mean())

    p_tilde_c, m_trap_c, ch3_c, kin_c, scalars = _build_compacted_features_np(
        p_iso_c=p_iso_c,
        mult_c=mult_c,
        t_c=t_c,
        raw_mbr_iso=raw_mbr_iso,
        raw_b14=raw_b14,
        raw_std_xy=raw_std_xy,
        t_dur=t_dur,
        start_gap_d=float(gap_d_raw[0]),
        end_gap_d=float(gap_d_raw[-1]),
        norm=norm,
        coord_only=coord_only,
    )

    if return_extended:
        return p_iso_c, p_tilde_c, m_trap_c, ch3_c, kin_c, scalars, raw_mbr_iso, raw_b14
    return p_tilde_c, ch3_c, kin_c, scalars


# ---------------------------------------------------------------------------
# GPU-Vectorized FP32 Subsequence Feature Recomputation (View-A & View-B)
# ---------------------------------------------------------------------------

def recompute_subsequence_features_torch(
    p_iso_sub=None,
    valid_mask_sub=None,
    r_clip: float = R_CLIP_DEFAULT,
    l0_scale: float = 50.0,
    l_arc0_scale: float = 1.0,
    l_raw_override=None,
    coord_only: bool = True,
    erp_gap_iso=None,
    *,
    p_iso=None,
    ch3_orig=None,
    scalars_orig=None,
    keep_mask=None,
    t0_scale: float = 600.0,
    v0_scale: float = 1.0,
    g_iso=None,
):
    """
    Recompute ALL per-point and global trajectory features strictly from a visible
    or subsampled subsequence on GPU in pure FP32.

    Supports both:
      - Pre-compacted `(p_iso_sub, valid_mask_sub)` (`backbone.py` View-A)
      - Uncompacted `(p_iso=..., keep_mask=..., ch3_orig=..., scalars_orig=...)` (`stage1.py` View-B),
        which automatically compacts `keep_mask` into contiguous `0 .. K_b - 1` tokens!
    """
    import torch

    with torch.amp.autocast("cuda", enabled=False):
        if erp_gap_iso is None and g_iso is not None:
            erp_gap_iso = g_iso

        t_sub = None
        if keep_mask is not None:
            src_p = p_iso.float() if p_iso is not None else p_iso_sub.float()
            km = keep_mask.bool()
            empty_km = ~km.any(dim=1)
            if bool(empty_km.any()):
                km = km.clone()
                km[empty_km, 0] = True
            B0, L0, _ = src_p.shape
            order = torch.argsort((~km).int(), dim=1, stable=True)
            k_counts = km.sum(dim=1)
            S_max = max(int(k_counts.max().item()), 1) if B0 > 0 else 1
            k_idx = order[:, :S_max]
            mask = torch.arange(S_max, device=src_p.device).unsqueeze(0) < k_counts.unsqueeze(1)
            p = torch.gather(src_p, 1, k_idx.unsqueeze(-1).expand(B0, S_max, 2)) * mask.unsqueeze(-1).float()
            if scalars_orig is not None and l_raw_override is None:
                orig_valid_len = (ch3_orig[..., 4] > 0).sum(dim=1).clamp(min=1).float() if ch3_orig is not None else float(max(L0, 1))
                l_raw_orig = torch.expm1(scalars_orig[:, 4].float().clamp(min=0.0)).clamp(min=1.0)
                l_raw_override = (l_raw_orig * (k_counts.float() / orig_valid_len)).clamp(min=1.0)
            if (not coord_only) and ch3_orig is not None and scalars_orig is not None:
                t_dur_full = torch.expm1(scalars_orig[:, 19].float().clamp(min=0.0)).unsqueeze(1)
                t_orig_sec = ch3_orig[..., 5].float() * t_dur_full
                t_g = torch.gather(t_orig_sec, 1, k_idx)
                t_sub = (t_g - t_g[:, :1]).clamp(min=0.0) * mask.float()
        else:
            p = p_iso_sub.float()                 # (B, S, 2)
            mask = valid_mask_sub.bool()          # (B, S)

        B, S, _ = p.shape
        device = p.device

        lengths = mask.sum(dim=1)                 # (B,) int64
        len_clamped = lengths.clamp(min=1)
        l_raw_f = (
            l_raw_override.float()
            if l_raw_override is not None
            else len_clamped.float()
        )                                         # (B,)

        p_tilde = torch.clamp(p, -float(r_clip), float(r_clip)) * mask.unsqueeze(-1).float()

        # Gather exact last valid point per trajectory (indices 0 .. L_b - 1 are contiguous!)
        last_idx = (len_clamped - 1).view(B, 1, 1).expand(B, 1, 2)
        p_end = torch.gather(p, 1, last_idx).squeeze(1)   # (B, 2)
        p_start = p[:, 0, :]                              # (B, 2)

        # Edge steps ds_e between i and i+1, valid iff both i and i+1 are valid
        if S >= 2:
            edge_valid = mask[:, :-1] & mask[:, 1:]       # (B, S-1)
            dp_edge = (p[:, 1:, :] - p[:, :-1, :]) * edge_valid.unsqueeze(-1).float()
            ds = torch.sqrt(dp_edge[..., 0] ** 2 + dp_edge[..., 1] ** 2) * edge_valid.float()
            cum_s = torch.zeros((B, S), dtype=torch.float32, device=device)
            cum_s[:, 1:] = torch.cumsum(ds, dim=1)
            l_arc = ds.sum(dim=1)                         # (B,)
        else:
            ds = torch.zeros((B, 0), dtype=torch.float32, device=device)
            cum_s = torch.zeros((B, S), dtype=torch.float32, device=device)
            l_arc = torch.zeros((B,), dtype=torch.float32, device=device)

        has_arc = l_arc > 1e-8                            # (B,)
        idx_grid = torch.arange(S, dtype=torch.float32, device=device).unsqueeze(0)  # (1, S)
        lin_denom = (len_clamped.float() - 1.0).clamp(min=1.0).unsqueeze(1)
        s_lin = torch.where(
            (lengths > 1).unsqueeze(1),
            (idx_grid / lin_denom).clamp(0.0, 1.0),
            torch.zeros_like(cum_s),
        )
        s_bar = torch.where(
            has_arc.unsqueeze(1),
            (cum_s / l_arc.clamp(min=1e-8).unsqueeze(1)).clamp(0.0, 1.0),
            s_lin,
        ) * mask.float()

        # True trapezoidal arc-length vertex masses m_trap
        m_trap = torch.zeros((B, S), dtype=torch.float32, device=device)
        if S >= 2:
            m_trap[:, :-1] = m_trap[:, :-1] + 0.5 * ds
            m_trap[:, 1:] = m_trap[:, 1:] + 0.5 * ds
        m_unif = (1.0 / len_clamped.float()).unsqueeze(1) * mask.float()
        m_trap = torch.where(has_arc.unsqueeze(1), m_trap * mask.float(), m_unif)

        m_max = m_trap.amax(dim=1, keepdim=True).clamp(min=1e-8)
        m_frac = torch.where(
            has_arc.unsqueeze(1),
            (m_trap / m_max) * mask.float(),
            mask.float(),
        )

        # Bounded Menger curvature kappa_loc on interior valid triples (i-1, i, i+1)
        kappa = torch.zeros((B, S), dtype=torch.float32, device=device)
        if S >= 3:
            tri_valid = mask[:, :-2] & mask[:, 1:-1] & mask[:, 2:]  # (B, S-2)
            u = p[:, :-2, :] - p[:, 1:-1, :]
            v = p[:, 2:, :] - p[:, 1:-1, :]
            a = ds[:, :-1]
            b = ds[:, 1:]
            cd = p[:, 2:, :] - p[:, :-2, :]
            c = torch.sqrt(cd[..., 0] ** 2 + cd[..., 1] ** 2)
            two_area = torch.abs(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0])
            denom_k = ((a * b) * c).clamp(min=1e-8)
            kappa[:, 1:-1] = torch.asinh(2.0 * two_area / denom_k) * tri_valid.float()

        # Sequential tangent & turning angles
        cos_th = torch.ones((B, S), dtype=torch.float32, device=device)
        sin_th = torch.zeros((B, S), dtype=torch.float32, device=device)
        cos_dth = torch.ones((B, S), dtype=torch.float32, device=device)
        sin_dth = torch.zeros((B, S), dtype=torch.float32, device=device)
        if S >= 2:
            dp_pt = torch.zeros((B, S, 2), dtype=torch.float32, device=device)
            dp_pt[:, 1:, :] = dp_edge
            dp_pt[:, 0, :] = dp_edge[:, 0, :]
            sl_pt = torch.sqrt(dp_pt[..., 0] ** 2 + dp_pt[..., 1] ** 2)
            pos_step = sl_pt > 1e-8
            cth = torch.where(pos_step, dp_pt[..., 0] / sl_pt.clamp(min=1e-8), torch.ones_like(sl_pt))
            sth = torch.where(pos_step, dp_pt[..., 1] / sl_pt.clamp(min=1e-8), torch.zeros_like(sl_pt))
            cos_th = cth * mask.float()
            sin_th = sth * mask.float()
            cos_dth[:, 1:] = torch.clamp(cth[:, 1:] * cth[:, :-1] + sth[:, 1:] * sth[:, :-1], -1.0, 1.0)
            sin_dth[:, 1:] = torch.clamp(cth[:, :-1] * sth[:, 1:] - sth[:, :-1] * cth[:, 1:], -1.0, 1.0)
            cos_dth = cos_dth * mask.float()
            sin_dth = sin_dth * mask.float()
        else:
            cos_th = cos_th * mask.float()
            cos_dth = cos_dth * mask.float()

        cum_m_bar = ((idx_grid + 1.0) / len_clamped.float().unsqueeze(1)).clamp(0.0, 1.0) * mask.float()
        zeros_bs = torch.zeros((B, S), dtype=torch.float32, device=device)
        if coord_only or t_sub is None:
            t_norm_pt = zeros_bs
            log_tdur_pt = zeros_bs
            dt_speed_pt = zeros_bs
            accel_pt = zeros_bs
            t_dur_b = torch.zeros((B,), dtype=torch.float32, device=device)
        else:
            last_t_idx = (len_clamped - 1).unsqueeze(1)
            t_dur_b = torch.gather(t_sub, 1, last_t_idx).squeeze(1).clamp(min=0.0)
            t_norm_pt = torch.where(
                (t_dur_b > 0.0).unsqueeze(1),
                (t_sub / t_dur_b.clamp(min=1.0).unsqueeze(1)) * mask.float(),
                zeros_bs,
            )
            log_tdur_pt = (
                torch.log1p(t_dur_b / max(float(t0_scale), 1.0)).unsqueeze(1).expand(B, S) * mask.float()
            )
            if S >= 2:
                dt_edge = (t_sub[:, 1:] - t_sub[:, :-1]).clamp(min=1.0)
                v_edge = (ds / dt_edge) * edge_valid.float()
                v_pt = torch.zeros((B, S), dtype=torch.float32, device=device)
                v_pt[:, 1:] = v_edge
                v_pt[:, 0] = v_edge[:, 0]
                v0_f = max(float(v0_scale), 1e-6)
                dt_speed_pt = torch.asinh(v_pt / v0_f) * mask.float()
                dv_pt = torch.zeros((B, S), dtype=torch.float32, device=device)
                dv_pt[:, 1:] = v_pt[:, 1:] - v_pt[:, :-1]
                accel_pt = torch.asinh(dv_pt / v0_f) * mask.float()
            else:
                dt_speed_pt = zeros_bs
                accel_pt = zeros_bs

        if coord_only or erp_gap_iso is None:
            erp_pt = zeros_bs
        else:
            g_t = erp_gap_iso.to(device=device, dtype=torch.float32).view(1, 1, 2)
            erp_pt = torch.asinh(
                torch.sqrt(((p - g_t) ** 2).sum(dim=-1)) / max(float(r_clip), 1e-6)
            ) * mask.float()

        ch3 = torch.stack([
            s_bar,
            torch.log1p(m_trap.clamp(min=0.0)) * mask.float(),
            m_frac,
            kappa,
            cum_m_bar,
            t_norm_pt,
            log_tdur_pt,
            dt_speed_pt,
            erp_pt,
        ], dim=-1)  # (B, S, 9)

        kin = torch.stack([
            cos_th,
            sin_th,
            cos_dth,
            sin_dth,
            accel_pt,
        ], dim=-1)  # (B, S, 5)

        # Exact extrema & moments on valid subsequence points
        inf_val = 1e9
        p_for_min = p.masked_fill(~mask.unsqueeze(-1), inf_val)
        p_for_max = p.masked_fill(~mask.unsqueeze(-1), -inf_val)
        min_xy = p_for_min.amin(dim=1)  # (B, 2)
        max_xy = p_for_max.amax(dim=1)  # (B, 2)
        has_any = lengths > 0
        min_xy = torch.where(has_any.unsqueeze(1), min_xy, torch.zeros_like(min_xy))
        max_xy = torch.where(has_any.unsqueeze(1), max_xy, torch.zeros_like(max_xy))
        raw_mbr_iso = torch.stack([min_xy[:, 0], max_xy[:, 0], min_xy[:, 1], max_xy[:, 1]], dim=-1)

        p_masked = p * mask.unsqueeze(-1).float()
        mean_xy = p_masked.sum(dim=1) / len_clamped.float().unsqueeze(1)
        var_xy = (((p - mean_xy.unsqueeze(1)) ** 2) * mask.unsqueeze(-1).float()).sum(dim=1) / len_clamped.float().unsqueeze(1)
        std_xy = torch.sqrt(var_xy.clamp(min=0.0))

        rad_pt = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2) * mask.float()
        # Scale radial sum proportionally if l_raw_override > lengths
        scale_mult = l_raw_f / len_clamped.float()
        rad_ratio = (rad_pt.sum(dim=1) * scale_mult) / max(float(l0_scale), 1.0)
        if coord_only or erp_gap_iso is None:
            erp_ratio = torch.zeros_like(rad_ratio)
            start_gap = torch.zeros_like(rad_ratio)
            end_gap = torch.zeros_like(rad_ratio)
        else:
            g_t2 = erp_gap_iso.to(device=device, dtype=torch.float32).view(1, 2)
            gp_d = torch.sqrt(((p - g_t2.unsqueeze(1)) ** 2).sum(dim=-1)) * mask.float()
            erp_ratio = (gp_d.sum(dim=1) * scale_mult) / max(float(l0_scale), 1.0)
            start_gap = torch.log1p(torch.sqrt(((p_start - g_t2) ** 2).sum(dim=-1)))
            end_gap = torch.log1p(torch.sqrt(((p_end - g_t2) ** 2).sum(dim=-1)))

        raw_b14 = torch.stack([
            l_raw_f / max(float(l0_scale), 1.0),
            l_arc / max(float(l_arc0_scale), 1e-4),
            rad_ratio,
            erp_ratio,
            mean_xy[:, 0],
            mean_xy[:, 1],
        ], dim=-1)  # (B, 6)

        chord = torch.sqrt(((p_end - p_start) ** 2).sum(dim=-1))
        st_asinh = torch.asinh(p_start / max(float(r_clip), 1e-6))
        en_asinh = torch.asinh(p_end / max(float(r_clip), 1e-6))
        z_b = torch.zeros_like(chord)

        sc_19 = z_b if (coord_only or t_sub is None) else torch.log1p(t_dur_b.clamp(min=0.0))
        sc_20 = z_b if (coord_only or t_sub is None) else (t_dur_b.clamp(min=0.0) / max(float(t0_scale), 1.0))

        scalars = torch.stack([
            raw_mbr_iso[:, 0],
            raw_mbr_iso[:, 1],
            raw_mbr_iso[:, 2],
            raw_mbr_iso[:, 3],
            torch.log1p(l_raw_f.clamp(min=0.0)),
            torch.log1p(l_arc.clamp(min=0.0)),
            rad_ratio,
            mean_xy[:, 0],
            mean_xy[:, 1],
            std_xy[:, 0],
            std_xy[:, 1],
            (max_xy[:, 0] - min_xy[:, 0]).clamp(min=0.0),
            (max_xy[:, 1] - min_xy[:, 1]).clamp(min=0.0),
            st_asinh[:, 0],
            st_asinh[:, 1],
            en_asinh[:, 0],
            en_asinh[:, 1],
            torch.log1p(chord.clamp(min=0.0)),
            torch.log1p(l_arc.clamp(min=0.0) / chord.clamp(min=1e-4)),
            sc_19,
            sc_20,
            erp_ratio,
            start_gap,
            end_gap,
        ], dim=-1)  # (B, 24)

        return {
            "p_iso": p * mask.unsqueeze(-1).float(),
            "p_tilde": p_tilde,
            "m_trap": m_trap,
            "ch3": ch3,
            "kin": kin,
            "scalars": scalars,
            "raw_mbr_iso": raw_mbr_iso,
            "raw_b14": raw_b14,
            "mask": mask,
            "lengths": lengths,
        }


# ---------------------------------------------------------------------------
# CompactedTrajectoryStore (CSR + dict-compatible interface)
# ---------------------------------------------------------------------------

def _compact_csr_chunk_worker(args):
    """ProcessPool worker for fast parallel CSR compaction on 1M-scale corpora (`porto_1m`)."""
    flat_chunk, rel_offsets, norm_dict, max_len, coord_only = args
    norm = IsotropicNormalizer.from_dict(norm_dict)
    m = len(rel_offsets) - 1
    p_iso_l, p_tilde_l, m_trap_l, ch3_l, kin_l = [], [], [], [], []
    sc_arr = np.empty((m, TRAJ_SCALAR_DIM), dtype=np.float32)
    mbr_arr = np.empty((m, 4), dtype=np.float32)
    b14_arr = np.empty((m, RAW_B14_DIM), dtype=np.float32)
    lens = np.empty(m, dtype=np.int64)
    for k in range(m):
        raw = flat_chunk[int(rel_offsets[k]):int(rel_offsets[k + 1])]
        p_iso_c, p_tilde_c, m_trap_c, ch3_c, kin_c, sc, mbr_i, b14_i = compact_trajectory_arclength(
            raw, norm, max_len=max_len, coord_only=coord_only, return_extended=True
        )
        p_iso_l.append(p_iso_c)
        p_tilde_l.append(p_tilde_c)
        m_trap_l.append(m_trap_c)
        ch3_l.append(ch3_c)
        kin_l.append(kin_c)
        sc_arr[k] = sc
        mbr_arr[k] = mbr_i
        b14_arr[k] = b14_i
        lens[k] = len(p_iso_c)
    return (
        np.concatenate(p_iso_l, axis=0).astype(np.float32),
        np.concatenate(p_tilde_l, axis=0).astype(np.float32),
        np.concatenate(m_trap_l, axis=0).astype(np.float32),
        np.concatenate(ch3_l, axis=0).astype(np.float32),
        np.concatenate(kin_l, axis=0).astype(np.float32),
        sc_arr,
        mbr_arr,
        b14_arr,
        lens,
    )


class CompactedTrajectoryStore:
    """
    Flat CSR store of compacted trajectories (`L <= max_len <= 256`) storing both
    raw unclipped `p_iso_flat`, clipped `p_tilde_flat`, true trapezoidal vertex
    masses `m_trap_flat`, pre-compaction exact `raw_mbr_iso` (N, 4), and `raw_b14` (N, 6).
    """

    CACHE_VERSION: str = "trajmiq_v26"

    def __init__(
        self,
        p_tilde_flat: np.ndarray,                # (M_c, 2) float32
        ch3_flat: np.ndarray,                    # (M_c, 9) float32
        kin_flat: np.ndarray,                    # (M_c, 5) float32
        scalars: np.ndarray,                     # (N, 24)  float32
        offsets: np.ndarray,                     # (N + 1,) int64
        normalizer: IsotropicNormalizer,
        max_len: int = L_MAX_DEFAULT,
        p_iso_flat: Optional[np.ndarray] = None, # (M_c, 2) float32
        m_trap_flat: Optional[np.ndarray] = None,# (M_c,)   float32
        raw_mbr_iso: Optional[np.ndarray] = None,# (N, 4)   float32
        raw_b14: Optional[np.ndarray] = None,    # (N, 6)   float32
        coord_only: bool = False,
    ):
        self.p_tilde_flat = np.asarray(p_tilde_flat, dtype=np.float32)
        self.p_iso_flat = (
            np.asarray(p_iso_flat, dtype=np.float32)
            if p_iso_flat is not None
            else self.p_tilde_flat.copy()
        )
        self.ch3_flat = np.asarray(ch3_flat, dtype=np.float32)
        self.kin_flat = np.asarray(kin_flat, dtype=np.float32)
        self.scalars = np.asarray(scalars, dtype=np.float32)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.normalizer = normalizer
        self.max_len = min(int(max_len), L_MAX_DEFAULT)
        self.coord_only = bool(coord_only)

        if m_trap_flat is not None:
            self.m_trap_flat = np.asarray(m_trap_flat, dtype=np.float32)
        else:
            self.m_trap_flat = np.expm1(np.maximum(self.ch3_flat[:, 1], 0.0)).astype(np.float32)

        N = int(len(self.offsets) - 1)
        if raw_mbr_iso is not None:
            self.raw_mbr_iso = np.asarray(raw_mbr_iso, dtype=np.float32)
        else:
            self.raw_mbr_iso = self.scalars[:, 0:4].copy()

        if raw_b14 is not None:
            self.raw_b14 = np.asarray(raw_b14, dtype=np.float32)
        else:
            self.raw_b14 = np.zeros((N, RAW_B14_DIM), dtype=np.float32)
            self.raw_b14[:, 0] = np.expm1(np.maximum(self.scalars[:, 4], 0.0)) / max(normalizer.l0_scale, 1.0)
            self.raw_b14[:, 1] = np.expm1(np.maximum(self.scalars[:, 5], 0.0)) / max(normalizer.l_arc0_scale, 1e-4)
            self.raw_b14[:, 2] = self.scalars[:, 6]
            self.raw_b14[:, 3] = self.scalars[:, 21]
            self.raw_b14[:, 4:6] = self.scalars[:, 7:9]

        self._padded_cache: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return int(len(self.offsets) - 1)

    @property
    def n_trajs(self) -> int:
        return len(self)

    @property
    def preproc_hash(self) -> str:
        return self.normalizer.preproc_hash

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def __contains__(self, key: str) -> bool:
        return key in {
            "preproc_hash", "lengths", "lengths_comp", "offsets", "scalars",
            "raw_mbr_iso", "raw_b14", "p_tilde", "p_iso", "ch3", "kin", "m_trap",
        }

    def __getitem__(self, key: str) -> Any:
        if key == "preproc_hash":
            return self.preproc_hash
        if key in ("lengths", "lengths_comp"):
            return self.lengths
        if key == "offsets":
            return self.offsets
        if key == "scalars":
            return self.scalars
        if key == "raw_mbr_iso":
            return self.raw_mbr_iso
        if key == "raw_b14":
            return self.raw_b14
        if key in ("p_tilde", "p_iso", "ch3", "kin", "m_trap"):
            if key not in self._padded_cache:
                N = len(self)
                lens = self.lengths
                L_pad = int(lens.max()) if N > 0 else 1
                src_map = {
                    "p_tilde": self.p_tilde_flat,
                    "p_iso": self.p_iso_flat,
                    "ch3": self.ch3_flat,
                    "kin": self.kin_flat,
                    "m_trap": self.m_trap_flat,
                }
                src = src_map[key]
                out_shape = (N, L_pad) if src.ndim == 1 else (N, L_pad, src.shape[1])
                arr = np.zeros(out_shape, dtype=np.float32)
                for i in range(N):
                    s, e = int(self.offsets[i]), int(self.offsets[i + 1])
                    arr[i, : e - s] = src[s:e]
                self._padded_cache[key] = arr
            return self._padded_cache[key]
        raise KeyError(key)

    def save(self, path: Union[str, Path]) -> None:
        np.savez(
            Path(path),
            p_iso_flat=self.p_iso_flat,
            p_tilde_flat=self.p_tilde_flat,
            m_trap_flat=self.m_trap_flat,
            ch3_flat=self.ch3_flat,
            kin_flat=self.kin_flat,
            scalars=self.scalars,
            raw_mbr_iso=self.raw_mbr_iso,
            raw_b14=self.raw_b14,
            offsets=self.offsets,
            norm_json=np.array(json.dumps(self.normalizer.to_dict())),
            max_len=np.array(int(self.max_len), dtype=np.int64),
            coord_only=np.array(int(self.coord_only), dtype=np.int64),
            cache_version=np.array(self.CACHE_VERSION),
        )

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        normalizer: Optional[IsotropicNormalizer] = None,
    ) -> "CompactedTrajectoryStore":
        z = np.load(Path(path), allow_pickle=False)
        norm_str = str(z["norm_json"].item()) if z["norm_json"].ndim == 0 else str(z["norm_json"])
        m_len = int(z["max_len"].item()) if "max_len" in z.files else L_MAX_DEFAULT
        c_only = bool(int(z["coord_only"].item())) if "coord_only" in z.files else False
        norm_obj = normalizer if normalizer is not None else IsotropicNormalizer.from_dict(json.loads(norm_str))
        return cls(
            p_tilde_flat=np.asarray(z["p_tilde_flat"], dtype=np.float32),
            p_iso_flat=np.asarray(z["p_iso_flat"], dtype=np.float32) if "p_iso_flat" in z.files else None,
            m_trap_flat=np.asarray(z["m_trap_flat"], dtype=np.float32) if "m_trap_flat" in z.files else None,
            ch3_flat=np.asarray(z["ch3_flat"], dtype=np.float32),
            kin_flat=np.asarray(z["kin_flat"], dtype=np.float32),
            scalars=np.asarray(z["scalars"], dtype=np.float32),
            raw_mbr_iso=np.asarray(z["raw_mbr_iso"], dtype=np.float32) if "raw_mbr_iso" in z.files else None,
            raw_b14=np.asarray(z["raw_b14"], dtype=np.float32) if "raw_b14" in z.files else None,
            offsets=np.asarray(z["offsets"], dtype=np.int64),
            normalizer=norm_obj,
            max_len=m_len,
            coord_only=c_only,
        )

    @classmethod
    def build_from_trajs(
        cls,
        trajs_or_corpus: Union[RawTrajectoryCorpus, Sequence[np.ndarray]],
        normalizer: IsotropicNormalizer,
        max_len: int = L_MAX_DEFAULT,
        dataset: str = "custom",
        coord_only: bool = False,
    ) -> "CompactedTrajectoryStore":
        corpus = (
            trajs_or_corpus
            if isinstance(trajs_or_corpus, RawTrajectoryCorpus)
            else RawTrajectoryCorpus.from_traj_list(trajs_or_corpus, dataset=dataset)
        )
        return cls.build_or_load(
            corpus, normalizer, max_len=max_len, cache_dir=None, coord_only=coord_only
        )

    @classmethod
    def build_and_save(
        cls,
        trajs_or_corpus: Union[RawTrajectoryCorpus, Sequence[np.ndarray]],
        normalizer: IsotropicNormalizer,
        out_path: Union[str, Path],
        max_len: int = L_MAX_DEFAULT,
        coord_only: bool = False,
    ) -> "CompactedTrajectoryStore":
        store = cls.build_from_trajs(
            trajs_or_corpus, normalizer, max_len=max_len, coord_only=coord_only
        )
        store.save(out_path)
        return store

    @classmethod
    def build_or_load(
        cls,
        corpus: RawTrajectoryCorpus,
        normalizer: IsotropicNormalizer,
        max_len: int = L_MAX_DEFAULT,
        cache_dir: Optional[Union[str, Path]] = None,
        limit_n: Optional[int] = None,
        coord_only: bool = False,
    ) -> "CompactedTrajectoryStore":
        max_len = min(int(max_len), L_MAX_DEFAULT)
        n = min(len(corpus), int(limit_n)) if limit_n is not None else len(corpus)
        mode_tag = "coord" if coord_only else "full"
        cache_file = None
        if cache_dir is not None:
            cdir = Path(cache_dir)
            cdir.mkdir(parents=True, exist_ok=True)
            cache_file = (
                cdir
                / f"{cls.CACHE_VERSION}_compact_{corpus.dataset}_{mode_tag}_n{n}_L{max_len}_{normalizer.preproc_hash}.npz"
            )
            if cache_file.exists():
                loaded = cls.load(cache_file)
                if loaded.ch3_flat.shape[1] == POINT_AUX_DIM and len(loaded) == n:
                    return loaded

        if n >= 20000:
            import concurrent.futures
            import os

            n_workers = min(max(1, (os.cpu_count() or 8) // 2), 24)
            chunk_sz = max(4000, (n + n_workers * 4 - 1) // (n_workers * 4))
            norm_dict = normalizer.to_dict()
            tasks = []
            for c_lo in range(0, n, chunk_sz):
                c_hi = min(n, c_lo + chunk_sz)
                pt_lo = int(corpus.offsets[c_lo])
                pt_hi = int(corpus.offsets[c_hi])
                rel_off = corpus.offsets[c_lo:c_hi + 1] - pt_lo
                tasks.append((corpus.flat_xyt[pt_lo:pt_hi], rel_off, norm_dict, max_len, coord_only))

            p_iso_list, p_tilde_list, m_trap_list, ch3_list, kin_list = [], [], [], [], []
            sc_chunks, mbr_chunks, b14_chunks, len_chunks = [], [], [], []
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
                for res in ex.map(_compact_csr_chunk_worker, tasks):
                    p_iso_list.append(res[0])
                    p_tilde_list.append(res[1])
                    m_trap_list.append(res[2])
                    ch3_list.append(res[3])
                    kin_list.append(res[4])
                    sc_chunks.append(res[5])
                    mbr_chunks.append(res[6])
                    b14_chunks.append(res[7])
                    len_chunks.append(res[8])
            scalars = np.concatenate(sc_chunks, axis=0)
            raw_mbr_iso = np.concatenate(mbr_chunks, axis=0)
            raw_b14 = np.concatenate(b14_chunks, axis=0)
            offsets = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(np.concatenate(len_chunks, axis=0), out=offsets[1:])
        else:
            p_iso_list, p_tilde_list, m_trap_list, ch3_list, kin_list = [], [], [], [], []
            scalars = np.empty((n, TRAJ_SCALAR_DIM), dtype=np.float32)
            raw_mbr_iso = np.empty((n, 4), dtype=np.float32)
            raw_b14 = np.empty((n, RAW_B14_DIM), dtype=np.float32)
            offsets = np.zeros(n + 1, dtype=np.int64)

            for i in range(n):
                raw = corpus.get_traj(i)
                p_iso_c, p_tilde_c, m_trap_c, ch3_c, kin_c, sc, mbr_i, b14_i = compact_trajectory_arclength(
                    raw, normalizer, max_len=max_len, coord_only=coord_only, return_extended=True
                )
                p_iso_list.append(p_iso_c)
                p_tilde_list.append(p_tilde_c)
                m_trap_list.append(m_trap_c)
                ch3_list.append(ch3_c)
                kin_list.append(kin_c)
                scalars[i] = sc
                raw_mbr_iso[i] = mbr_i
                raw_b14[i] = b14_i
                offsets[i + 1] = offsets[i] + len(p_iso_c)

        store = cls(
            p_iso_flat=np.concatenate(p_iso_list, axis=0).astype(np.float32),
            p_tilde_flat=np.concatenate(p_tilde_list, axis=0).astype(np.float32),
            m_trap_flat=np.concatenate(m_trap_list, axis=0).astype(np.float32),
            ch3_flat=np.concatenate(ch3_list, axis=0).astype(np.float32),
            kin_flat=np.concatenate(kin_list, axis=0).astype(np.float32),
            scalars=scalars,
            raw_mbr_iso=raw_mbr_iso,
            raw_b14=raw_b14,
            offsets=offsets,
            normalizer=normalizer,
            max_len=max_len,
            coord_only=coord_only,
        )
        if cache_file is not None:
            store.save(cache_file)
        return store

    def collate_indices(
        self,
        indices: Sequence[int],
        reverse: Union[bool, Sequence[bool]] = False,
        prefix_frac: Optional[float] = None,
        subsample_keep_prob: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        coord_only: Optional[bool] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Build a padded batch for trajectory indices (supporting scalar `reverse` OR
        per-sample `reverse` boolean array for `(traj_id, is_reversed)` Stage-2 slates!).
        """
        B = len(indices)
        use_coord_only = self.coord_only if coord_only is None else bool(coord_only)
        if isinstance(reverse, (bool, np.bool_)):
            rev_flags = [bool(reverse)] * B
        else:
            rev_flags = [bool(r) for r in reverse]

        lengths = np.empty(B, dtype=np.int64)
        segs_p_iso, segs_p_tilde, segs_m, segs_ch3, segs_kin = [], [], [], [], []
        segs_sc = np.empty((B, TRAJ_SCALAR_DIM), dtype=np.float32)
        segs_mbr = np.empty((B, 4), dtype=np.float32)
        segs_b14 = np.empty((B, RAW_B14_DIM), dtype=np.float32)

        norm = self.normalizer

        for b, idx in enumerate(indices):
            s = int(self.offsets[idx])
            e = int(self.offsets[idx + 1])
            p_iso = self.p_iso_flat[s:e]
            p_tilde = self.p_tilde_flat[s:e]
            m_trap = self.m_trap_flat[s:e]
            ch3 = self.ch3_flat[s:e]
            kin = self.kin_flat[s:e]
            sc = self.scalars[idx]
            mbr = self.raw_mbr_iso[idx]
            b14 = self.raw_b14[idx]

            need_rebuild = (
                rev_flags[b]
                or (subsample_keep_prob is not None and len(p_iso) > 4)
                or (prefix_frac is not None and len(p_iso) > 2)
            )

            if not need_rebuild:
                if use_coord_only and not self.coord_only:
                    ch3 = ch3.copy()
                    ch3[:, POINT_AUX_COORD_DIM:] = 0.0
                    kin = kin.copy()
                    kin[:, POINT_KIN_COORD_DIM:] = 0.0
                    sc = sc.copy()
                    sc[TRAJ_SCALAR_COORD_DIM:] = 0.0
                    b14 = b14.copy()
                    b14[3] = 0.0
            else:
                p_work = p_iso.copy()
                t_dur_orig = float(np.expm1(max(float(sc[19]), 0.0))) if not use_coord_only else 0.0
                t_work = ch3[:, 5] * max(t_dur_orig, 1.0) if not use_coord_only else np.zeros(len(p_work), dtype=np.float32)
                l_raw_orig = float(b14[0] * norm.l0_scale)
                if len(p_work) > 0:
                    mult_work = np.maximum(
                        np.rint(np.diff(ch3[:, 4].astype(np.float64), prepend=0.0) * max(l_raw_orig, 1.0)),
                        1.0,
                    ).astype(np.float32)
                else:
                    mult_work = np.ones(0, dtype=np.float32)
                mbr_work = mbr.copy()
                b14_work = b14.copy()
                did_sub_or_pref = False

                if subsample_keep_prob is not None and len(p_work) > 4:
                    did_sub_or_pref = True
                    gen = rng if rng is not None else np.random.default_rng()
                    L_orig = len(p_work)
                    n_keep = max(3, int(round(L_orig * float(subsample_keep_prob))))
                    if n_keep < L_orig:
                        interior = gen.choice(np.arange(1, L_orig - 1), size=n_keep - 2, replace=False)
                        keep_idx = np.concatenate([[0], np.sort(interior), [L_orig - 1]])
                        keep_ratio = float(len(keep_idx)) / float(L_orig)
                        p_work = p_work[keep_idx]
                        t_work = t_work[keep_idx]
                        mult_work = np.ones(len(keep_idx), dtype=np.float32) * max(l_raw_orig * keep_ratio / len(keep_idx), 1.0)
                        mbr_work = np.array([
                            float(p_work[:, 0].min()), float(p_work[:, 0].max()),
                            float(p_work[:, 1].min()), float(p_work[:, 1].max()),
                        ], dtype=np.float32)
                        _, _, _, l_arc_sub = _symmetric_arclength_and_curvature_np(p_work)
                        rad_sub = float(np.sum(np.hypot(p_work[:, 0], p_work[:, 1]))) * max(l_raw_orig * keep_ratio / len(keep_idx), 1.0)
                        b14_work = b14_work.copy()
                        b14_work[0] = (l_raw_orig * keep_ratio) / max(norm.l0_scale, 1.0)
                        b14_work[1] = l_arc_sub / max(norm.l_arc0_scale, 1e-4)
                        b14_work[2] = rad_sub / max(norm.l0_scale, 1.0)
                        b14_work[4] = float(p_work[:, 0].mean())
                        b14_work[5] = float(p_work[:, 1].mean())

                if prefix_frac is not None and len(p_work) > 2:
                    did_sub_or_pref = True
                    keep = max(2, int(round(len(p_work) * float(prefix_frac))))
                    p_work = p_work[:keep]
                    t_work = t_work[:keep]
                    mult_work = mult_work[:keep]
                    mbr_work = np.array([
                        float(p_work[:, 0].min()), float(p_work[:, 0].max()),
                        float(p_work[:, 1].min()), float(p_work[:, 1].max()),
                    ], dtype=np.float32)
                    _, _, _, l_arc_p = _symmetric_arclength_and_curvature_np(p_work)
                    l_raw_p = float(mult_work.sum())
                    rad_p = float(np.sum(np.hypot(p_work[:, 0], p_work[:, 1]) * mult_work))
                    b14_work = np.array([
                        l_raw_p / max(norm.l0_scale, 1.0),
                        l_arc_p / max(norm.l_arc0_scale, 1e-4),
                        rad_p / max(norm.l0_scale, 1.0),
                        0.0,
                        float(p_work[:, 0].mean()),
                        float(p_work[:, 1].mean()),
                    ], dtype=np.float32)

                if rev_flags[b]:
                    p_work = p_work[::-1].copy()
                    mult_work = mult_work[::-1].copy()
                    if len(t_work) > 0:
                        t_work = np.maximum(float(t_work[-1]) - t_work[::-1], 0.0).astype(np.float32)

                g_iso = norm.erp_gap_iso
                st_g = float(np.hypot(p_work[0, 0] - g_iso[0], p_work[0, 1] - g_iso[1]))
                en_g = float(np.hypot(p_work[-1, 0] - g_iso[0], p_work[-1, 1] - g_iso[1]))
                if did_sub_or_pref:
                    raw_std_w = np.array([
                        float(p_work[:, 0].std()) if len(p_work) > 1 else 0.0,
                        float(p_work[:, 1].std()) if len(p_work) > 1 else 0.0,
                    ], dtype=np.float32)
                else:
                    raw_std_w = sc[9:11].copy()
                if use_coord_only:
                    b14_work = b14_work.copy()
                    b14_work[3] = 0.0

                p_tilde, m_trap, ch3, kin, sc = _build_compacted_features_np(
                    p_iso_c=p_work,
                    mult_c=mult_work,
                    t_c=t_work,
                    raw_mbr_iso=mbr_work,
                    raw_b14=b14_work,
                    raw_std_xy=raw_std_w,
                    t_dur=float(t_work[-1]) if (len(t_work) > 0 and not use_coord_only) else 0.0,
                    start_gap_d=st_g,
                    end_gap_d=en_g,
                    norm=norm,
                    coord_only=use_coord_only,
                )
                p_iso = p_work
                mbr = mbr_work
                b14 = b14_work

            lengths[b] = len(p_iso)
            segs_p_iso.append(p_iso)
            segs_p_tilde.append(p_tilde)
            segs_m.append(m_trap)
            segs_ch3.append(ch3)
            segs_kin.append(kin)
            segs_sc[b] = sc
            segs_mbr[b] = mbr
            segs_b14[b] = b14

        L_max = int(lengths.max()) if B > 0 else 1
        p_iso_pad = np.zeros((B, L_max, 2), dtype=np.float32)
        p_tilde_pad = np.zeros((B, L_max, 2), dtype=np.float32)
        m_pad = np.zeros((B, L_max), dtype=np.float32)
        ch3_pad = np.zeros((B, L_max, POINT_AUX_DIM), dtype=np.float32)
        kin_pad = np.zeros((B, L_max, POINT_KIN_DIM), dtype=np.float32)
        mask = np.zeros((B, L_max), dtype=bool)

        for b in range(B):
            Lb = int(lengths[b])
            p_iso_pad[b, :Lb] = segs_p_iso[b]
            p_tilde_pad[b, :Lb] = segs_p_tilde[b]
            m_pad[b, :Lb] = segs_m[b]
            ch3_pad[b, :Lb] = segs_ch3[b]
            kin_pad[b, :Lb] = segs_kin[b]
            mask[b, :Lb] = True

        return {
            "p_iso": p_iso_pad,
            "p_tilde": p_tilde_pad,
            "m_trap": m_pad,
            "ch3": ch3_pad,
            "kin": kin_pad,
            "scalars": segs_sc,
            "raw_mbr_iso": segs_mbr,
            "raw_b14": segs_b14,
            "mask": mask,
            "lengths": lengths,
        }


class TrajectoryBatchCollate:
    """Callable batch collator wrapping CompactedTrajectoryStore into PyTorch tensors."""

    def __init__(self, store: CompactedTrajectoryStore, coord_only: Optional[bool] = None):
        self.store = store
        self.coord_only = coord_only

    def __len__(self) -> int:
        return len(self.store)

    def __call__(
        self,
        indices: Sequence[int],
        device: Optional[Any] = None,
        reverse: Union[bool, Sequence[bool]] = False,
        prefix_frac: Optional[float] = None,
        subsample_keep_prob: Optional[float] = None,
        rng: Optional[np.random.Generator] = None,
        coord_only: Optional[bool] = None,
    ) -> Dict[str, Any]:
        import torch
        idx_list = np.asarray(indices, dtype=np.int64).tolist()
        c_only = self.coord_only if coord_only is None else coord_only
        b_np = self.store.collate_indices(
            idx_list,
            reverse=reverse,
            prefix_frac=prefix_frac,
            subsample_keep_prob=subsample_keep_prob,
            rng=rng,
            coord_only=c_only,
        )
        if device is None:
            return {k: torch.from_numpy(v) for k, v in b_np.items()}
        return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b_np.items()}


# ---------------------------------------------------------------------------
# Parameter-Free Analytical Baselines & Co-Miner Features (Zero Parameters!)
# ---------------------------------------------------------------------------

def _canonical_weighted_quantiles_1d(vals: np.ndarray, weights: np.ndarray, q_levels: np.ndarray) -> np.ndarray:
    """
    Value-sorted measure-canonical empirical quantiles for (L, R) projections.
    Tied projection values aggregate their masses identically regardless of input order!
    """
    L, R = vals.shape
    Q = len(q_levels)
    if L == 1:
        return np.repeat(vals, Q, axis=0).T.astype(np.float32)

    out = np.empty((R, Q), dtype=np.float32)
    w_base = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = float(w_base.sum())
    if w_sum <= 1e-12:
        w_base = np.ones(L, dtype=np.float64) / float(L)
    else:
        w_base = w_base / w_sum

    for r in range(R):
        v_col = vals[:, r].astype(np.float64)
        uniq_v, inv = np.unique(v_col, return_inverse=True)
        if len(uniq_v) == 1:
            out[r] = float(uniq_v[0])
            continue
        uniq_w = np.bincount(inv, weights=w_base, minlength=len(uniq_v))
        cum = np.cumsum(uniq_w) - 0.5 * uniq_w
        c0, c1 = cum[0], cum[-1]
        knots = np.clip((cum - c0) / max(c1 - c0, 1e-12), 0.0, 1.0)
        knots[0] = 0.0
        knots[-1] = 1.0
        out[r] = np.interp(q_levels, knots, uniq_v).astype(np.float32)
    return out


def compute_coord_sw2_embeddings(
    store: CompactedTrajectoryStore,
    norm_or_dirs: Union[IsotropicNormalizer, int, None] = 16,
    n_dirs: Optional[int] = None,
    n_quantiles: int = 8,
    include_endpoints: bool = True,
    seed: int = 2021,
) -> np.ndarray:
    """
    Zero-parameter Coord-SW2 baseline on raw unclipped isotropic coordinates `p_iso`
    with true trapezoidal arc-length weights `m_trap`.
    Supports both `(store, n_dirs=16, ...)` and legacy `(store, normalizer, n_dirs=16, ...)`.
    """
    if isinstance(norm_or_dirs, IsotropicNormalizer) or norm_or_dirs is None:
        dirs_use = 16 if n_dirs is None else int(n_dirs)
    else:
        dirs_use = int(norm_or_dirs) if n_dirs is None else int(n_dirs)

    angles = np.linspace(0.0, np.pi, dirs_use, endpoint=False)
    rng = np.random.default_rng(seed)
    angles = angles + float(rng.uniform(0.0, np.pi / max(dirs_use, 1)))
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=0).astype(np.float32)  # (2, R)

    if include_endpoints:
        q_levels = np.linspace(0.0, 1.0, n_quantiles, dtype=np.float64)
        w_q = np.ones(n_quantiles, dtype=np.float32) / max(n_quantiles - 1, 1)
        w_q[0] *= 0.5
        w_q[-1] *= 0.5
    else:
        q_levels = (np.arange(n_quantiles, dtype=np.float64) + 0.5) / n_quantiles
        w_q = np.ones(n_quantiles, dtype=np.float32) / n_quantiles

    scale = np.sqrt(w_q / float(max(dirs_use, 1))).astype(np.float32)
    N = len(store)
    out = np.empty((N, dirs_use * n_quantiles), dtype=np.float32)

    for i in range(N):
        s = int(store.offsets[i])
        e = int(store.offsets[i + 1])
        p = store.p_iso_flat[s:e]
        mw = store.m_trap_flat[s:e]
        proj = p @ dirs
        q_mat = _canonical_weighted_quantiles_1d(proj, mw, q_levels) * scale[None, :]
        out[i] = q_mat.reshape(-1)
    return out


def compute_coord_transport_128(
    store: CompactedTrajectoryStore,
    norm_or_seed: Union[IsotropicNormalizer, int, None] = 2021,
    seed: int = 2021,
) -> np.ndarray:
    """
    128-D Parameter-Free Multi-Scale Analytical Coordinate-Transport Vector.
    Used both as the analytical baseline and as Source-2 co-miner in Stage-2 VP-CACR.
    Supports both `(store, seed=2021)` and `(store, normalizer)`.
    """
    _ = seed if isinstance(norm_or_seed, (IsotropicNormalizer, type(None))) else int(norm_or_seed)
    N = len(store)
    out = np.zeros((N, 128), dtype=np.float32)

    angles = np.array([0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0], dtype=np.float32)
    dirs4 = np.stack([np.cos(angles), np.sin(angles)], axis=0)
    q4 = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    wq4 = np.sqrt(np.array([1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0], dtype=np.float32) / 4.0)

    windows = [(0.0, 1.0), (0.0, 0.5), (0.5, 1.0), (0.25, 0.75)]
    grid_centers = np.linspace(-1.5, 1.5, 4, dtype=np.float32)

    for i in range(N):
        s = int(store.offsets[i])
        e = int(store.offsets[i + 1])
        p = store.p_iso_flat[s:e]
        p_cl = store.p_tilde_flat[s:e]
        s_bar = store.ch3_flat[s:e, 0]
        mw = store.m_trap_flat[s:e]
        sc = store.scalars[i]
        b14 = store.raw_b14[i]

        offset_d = 0
        for w_lo, w_hi in windows:
            in_w = (s_bar >= w_lo - 1e-6) & (s_bar <= w_hi + 1e-6)
            if not np.any(in_w):
                idx_near = int(np.argmin(np.abs(s_bar - 0.5 * (w_lo + w_hi))))
                pw = p[idx_near:idx_near + 1]
                ww = mw[idx_near:idx_near + 1]
            else:
                pw = p[in_w]
                ww = mw[in_w]
            proj = pw @ dirs4
            qm = _canonical_weighted_quantiles_1d(proj, ww, q4) * wq4[None, :]
            out[i, offset_d:offset_d + 16] = qm.reshape(-1)
            offset_d += 16

        q_edges = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]
        for w_idx, (w_lo, w_hi) in enumerate(q_edges):
            in_w = np.where((s_bar >= w_lo - 1e-6) & (s_bar <= w_hi + 1e-6))[0]
            base = 64 + 4 * w_idx
            if len(in_w) >= 2:
                pw = p[in_w]
                chord = pw[-1] - pw[0]
                mid = 0.5 * (pw[0] + pw[-1])
                rel = pw - mid[None, :]
                dp = pw[1:] - pw[:-1]
                levy = 0.5 * float(np.sum(
                    0.5 * (rel[:-1, 0] + rel[1:, 0]) * dp[:, 1]
                    - 0.5 * (rel[:-1, 1] + rel[1:, 1]) * dp[:, 0]
                ))
                levy_carnot = levy / np.sqrt(abs(levy) + 0.0025)
                w_arc = float(np.sum(np.hypot(dp[:, 0], dp[:, 1])))
                out[i, base:base + 4] = [0.5 * chord[0], 0.5 * chord[1], 0.5 * levy_carnot, 0.5 * w_arc]

        p_mid = p[len(p) // 2]
        out[i, 80:96] = [
            p[0, 0], p[0, 1], p[-1, 0], p[-1, 1],
            p_mid[0], p_mid[1], sc[7], sc[8],
            sc[9], sc[10], sc[11], sc[12],
            sc[17], b14[1],
            0.25 * b14[0], 0.25 * b14[2],
        ]

        gx = np.exp(-2.0 * (p_cl[:, 0:1] - grid_centers[None, :]) ** 2)
        gy = np.exp(-2.0 * (p_cl[:, 1:2] - grid_centers[None, :]) ** 2)
        w_norm = mw / max(float(mw.sum()), 1e-8)
        occ = np.einsum("l,li,lj->ij", w_norm, gx, gy)
        out[i, 96:112] = occ.reshape(-1) * 0.5

        out[i, 112:120] = [
            0.2 * sc[4], 0.2 * sc[5], 0.2 * sc[19], 0.3 * np.sqrt(max(float(b14[0]), 0.0)),
            0.25 * sc[0], 0.25 * sc[1], 0.25 * sc[2], 0.25 * sc[3],
        ]
        if len(p) >= 2:
            g_chord = p[-1] - p[0]
            g_mid = 0.5 * (p[0] + p[-1])
            g_rel = p - g_mid[None, :]
            g_dp = p[1:] - p[:-1]
            g_levy = 0.5 * float(np.sum(
                0.5 * (g_rel[:-1, 0] + g_rel[1:, 0]) * g_dp[:, 1]
                - 0.5 * (g_rel[:-1, 1] + g_rel[1:, 1]) * g_dp[:, 0]
            ))
            g_levy_c = g_levy / np.sqrt(abs(g_levy) + 0.0025)
            out[i, 120:124] = [0.5 * g_chord[0], 0.5 * g_chord[1], 0.5 * g_levy_c, 0.25 * (b14[0] - 1.0)]

    return out
