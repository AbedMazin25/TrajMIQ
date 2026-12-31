"""
Admissible Exact Branch-and-Bound Spatial & Metric Index Baselines for TrajMIQ v2.6
(PVLDB Vol. 20, Section 4.10).

Implements zero-false-dismissal (`HR@K == 1.0000` verified) exact trajectory top-K
search indexes in pure NumPy + Numba (`fastmath=False` everywhere, strict `lb > tau`
tie retention):
  1. Hausdorff (`metric_id=0`): Best-first Packed 2D STRtree R-tree with directed
     point-to-node MBR bounds + 4-face extremal interval bounds + early-abandoning
     exact Hausdorff kernel.
  2. DTW (`metric_id=1`): Best-first Packed 2D STRtree R-tree with multilevel
     endpoint `LB_Kim` + exact `LB_MBR_sum` (`sum_i dist(q_i, MBR)`) + row-wise
     early-abandoning DTW DP.
  3. Discrete Frechet (`metric_id=2`): Best-first Packed 2D STRtree R-tree with
     endpoint sub-MBR bounds + Hausdorff envelope bounds + row-wise early-abandoning
     Discrete Frechet DP.
  4. ERP (`metric_id=3`): 16-Pivot LAESA Metric Index (16 farthest-first training
     pivots + empty-trajectory gap-mass pivot) + Best-first STRtree + row-wise
     early-abandoning ERP DP.

Reports single-query latency (`BATCH_SIZE=1, T=1`: mean, p50, p95, p99 ms/query),
multi-core throughput (`T=16` QPS), candidate pruning fraction, and index RAM.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

try:
    import numba as nb
except ImportError:
    class _NumbaFallback:
        prange = staticmethod(range)
        config = type("_Cfg", (), {"NUMBA_NUM_THREADS": 1})()

        @staticmethod
        def njit(*args, **kwargs):
            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return lambda fn: fn

        @staticmethod
        def get_num_threads() -> int:
            return 1

        @staticmethod
        def set_num_threads(n: int) -> None:
            pass

    nb = _NumbaFallback()  # type: ignore[assignment]
import numpy as np


# =============================================================================
# Admissible Geometry & Early-Abandoning Exact Distance Kernels (fastmath=False)
# =============================================================================

_ULP_SAFETY = 1.0 - 1e-11


@nb.njit(fastmath=False)
def _pt_to_rect_dist(px: float, py: float, r: np.ndarray) -> float:
    dx = 0.0
    if px < r[0]:
        dx = r[0] - px
    elif px > r[2]:
        dx = px - r[2]
    dy = 0.0
    if py < r[1]:
        dy = r[1] - py
    elif py > r[3]:
        dy = py - r[3]
    return math.sqrt(dx * dx + dy * dy)


@nb.njit(fastmath=False)
def _val_to_interval_dist(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo - v
    if v > hi:
        return v - hi
    return 0.0


@nb.njit(fastmath=False)
def _query_to_rect_max_dist(q_pts: np.ndarray, rect: np.ndarray) -> float:
    """Exact `max_{a in Q} min_{x in rect} ||a - x||_2 <= sup_{a in Q} inf_{b in T} ||a - b||_2`."""
    mx = 0.0
    for i in range(q_pts.shape[0]):
        d = _pt_to_rect_dist(q_pts[i, 0], q_pts[i, 1], rect)
        if d > mx:
            mx = d
    return mx


@nb.njit(fastmath=False)
def _query_to_rect_sum_dist(q_pts: np.ndarray, rect: np.ndarray) -> float:
    """Exact `sum_{a in Q} min_{x in rect} ||a - x||_2 <= DTW(Q, T)` for all T subset rect."""
    total = 0.0
    for i in range(q_pts.shape[0]):
        total += _pt_to_rect_dist(q_pts[i, 0], q_pts[i, 1], rect)
    return total


@nb.njit(fastmath=False)
def _query_to_rect_erp_lb(q_pts: np.ndarray, rect: np.ndarray, gx: float, gy: float) -> float:
    """
    Exact admissible spatial MBR lower bound for ERP:
      Each vertex q_i in Q either matches some b_j in rect (cost >= dist(q_i, rect))
      or is deleted against gap g = (gx, gy) (cost ||q_i - g||_2), and remaining
      unmatched vertices of T contribute >= 0. Hence:
        ERP(Q, T) >= sum_{i=0}^{|Q|-1} min(dist(q_i, rect), ||q_i - g||_2).
    """
    total = 0.0
    for i in range(q_pts.shape[0]):
        px = q_pts[i, 0]
        py = q_pts[i, 1]
        d_rect = _pt_to_rect_dist(px, py, rect)
        if d_rect > 0.0:
            dx = px - gx
            dy = py - gy
            d_gap = math.sqrt(dx * dx + dy * dy)
            total += d_rect if d_rect < d_gap else d_gap
    return total


@nb.njit(fastmath=False)
def _extremal_interval_lb(q_mbr: np.ndarray, node_mbr: np.ndarray, node_ext: np.ndarray) -> float:
    """
    Exact 4-face Hausdorff lower bound against subtree extremal intervals:
      xmin(T) in [node_mbr[0], node_ext[0]]
      ymin(T) in [node_mbr[1], node_ext[1]]
      xmax(T) in [node_ext[2], node_mbr[2]]
      ymax(T) in [node_ext[3], node_mbr[3]]
    """
    d0 = _val_to_interval_dist(q_mbr[0], node_mbr[0], node_ext[0])
    d1 = _val_to_interval_dist(q_mbr[1], node_mbr[1], node_ext[1])
    d2 = _val_to_interval_dist(q_mbr[2], node_ext[2], node_mbr[2])
    d3 = _val_to_interval_dist(q_mbr[3], node_ext[3], node_mbr[3])
    m01 = d0 if d0 > d1 else d1
    m23 = d2 if d2 > d3 else d3
    return m01 if m01 > m23 else m23


@nb.njit(fastmath=False)
def _hausdorff_ea(a: np.ndarray, b: np.ndarray, tau: float) -> float:
    """Early-abandoning exact undirected 2D Hausdorff; returns > tau immediately if exceeded."""
    la = a.shape[0]
    lb = b.shape[0]
    tau2 = (tau * tau) * (1.0 + 1e-14) + 1e-30 if tau < 1e150 else 1e308
    h2 = 0.0
    for i in range(la):
        ax, ay = a[i, 0], a[i, 1]
        mn = 1e308
        for j in range(lb):
            dx = ax - b[j, 0]
            dy = ay - b[j, 1]
            d2 = dx * dx + dy * dy
            if d2 < mn:
                mn = d2
                if mn <= h2:
                    break
        if mn > tau2:
            return math.sqrt(mn)
        if mn > h2:
            h2 = mn
    for j in range(lb):
        bx, by = b[j, 0], b[j, 1]
        mn = 1e308
        for i in range(la):
            dx = a[i, 0] - bx
            dy = a[i, 1] - by
            d2 = dx * dx + dy * dy
            if d2 < mn:
                mn = d2
                if mn <= h2:
                    break
        if mn > tau2:
            return math.sqrt(mn)
        if mn > h2:
            h2 = mn
    return math.sqrt(h2)


@nb.njit(fastmath=False)
def _dtw_ea(a: np.ndarray, b: np.ndarray, tau: float) -> float:
    """Row-wise early-abandoning exact 2D Euclidean DTW (`fastmath=False`)."""
    la = a.shape[0]
    lb = b.shape[0]
    prev = np.full(lb + 1, 1e308, dtype=np.float64)
    curr = np.full(lb + 1, 1e308, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, la + 1):
        ax, ay = a[i - 1, 0], a[i - 1, 1]
        curr[0] = 1e308
        row_min = 1e308
        for j in range(1, lb + 1):
            dx = ax - b[j - 1, 0]
            dy = ay - b[j - 1, 1]
            cost = math.sqrt(dx * dx + dy * dy)
            m = prev[j - 1]
            if prev[j] < m:
                m = prev[j]
            if curr[j - 1] < m:
                m = curr[j - 1]
            val = cost + m
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > tau:
            return row_min
        prev, curr = curr, prev
    return prev[lb]


@nb.njit(fastmath=False)
def _frechet_ea(a: np.ndarray, b: np.ndarray, tau: float) -> float:
    """Row-wise early-abandoning exact 2D Discrete Frechet (`fastmath=False`)."""
    la = a.shape[0]
    lb = b.shape[0]
    prev = np.empty(lb, dtype=np.float64)
    curr = np.empty(lb, dtype=np.float64)

    ax0, ay0 = a[0, 0], a[0, 1]
    dx0 = ax0 - b[0, 0]
    dy0 = ay0 - b[0, 1]
    prev[0] = math.sqrt(dx0 * dx0 + dy0 * dy0)
    row_min = prev[0]
    for j in range(1, lb):
        dx = ax0 - b[j, 0]
        dy = ay0 - b[j, 1]
        d = math.sqrt(dx * dx + dy * dy)
        prev[j] = d if d > prev[j - 1] else prev[j - 1]
        if prev[j] < row_min:
            row_min = prev[j]
    if row_min > tau:
        return row_min

    for i in range(1, la):
        axi, ayi = a[i, 0], a[i, 1]
        dx = axi - b[0, 0]
        dy = ayi - b[0, 1]
        d0 = math.sqrt(dx * dx + dy * dy)
        curr[0] = d0 if d0 > prev[0] else prev[0]
        row_min = curr[0]
        for j in range(1, lb):
            dx = axi - b[j, 0]
            dy = ayi - b[j, 1]
            d = math.sqrt(dx * dx + dy * dy)
            m = prev[j - 1]
            if prev[j] < m:
                m = prev[j]
            if curr[j - 1] < m:
                m = curr[j - 1]
            val = d if d > m else m
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > tau:
            return row_min
        prev, curr = curr, prev
    return prev[lb - 1]


@nb.njit(fastmath=False)
def _erp_ea(a: np.ndarray, b: np.ndarray, gx: float, gy: float, tau: float) -> float:
    """Row-wise early-abandoning exact 2D ERP (`fastmath=False`)."""
    la = a.shape[0]
    lb = b.shape[0]
    gb = np.empty(lb, dtype=np.float64)
    for j in range(lb):
        dx = b[j, 0] - gx
        dy = b[j, 1] - gy
        gb[j] = math.sqrt(dx * dx + dy * dy)

    prev = np.empty(lb + 1, dtype=np.float64)
    curr = np.empty(lb + 1, dtype=np.float64)
    prev[0] = 0.0
    for j in range(1, lb + 1):
        prev[j] = prev[j - 1] + gb[j - 1]

    for i in range(1, la + 1):
        ax, ay = a[i - 1, 0], a[i - 1, 1]
        dga = math.sqrt((ax - gx) * (ax - gx) + (ay - gy) * (ay - gy))
        curr[0] = prev[0] + dga
        row_min = curr[0]
        for j in range(1, lb + 1):
            dx = ax - b[j - 1, 0]
            dy = ay - b[j - 1, 1]
            dab = math.sqrt(dx * dx + dy * dy)
            c_match = prev[j - 1] + dab
            c_del_a = prev[j] + dga
            c_del_b = curr[j - 1] + gb[j - 1]
            m = c_match
            if c_del_a < m:
                m = c_del_a
            if c_del_b < m:
                m = c_del_b
            curr[j] = m
            if m < row_min:
                row_min = m
        if row_min > tau:
            return row_min
        prev, curr = curr, prev
    return prev[lb]


@nb.njit(fastmath=False)
def metric2d_ieee(a: np.ndarray, b: np.ndarray, metric_id: int, gx: float, gy: float) -> float:
    """Exact IEEE-754 float64 2D trajectory distance (`fastmath=False`, no early abandon)."""
    if metric_id == 0:
        return _hausdorff_ea(a, b, 1e308)
    if metric_id == 1:
        return _dtw_ea(a, b, 1e308)
    if metric_id == 2:
        return _frechet_ea(a, b, 1e308)
    return _erp_ea(a, b, gx, gy, 1e308)


@nb.njit(parallel=True, fastmath=False)
def _compute_erp_pivots_f64(
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    pivot_ids: np.ndarray,
    n_db: int,
    gx: float,
    gy: float,
) -> np.ndarray:
    """Exact IEEE-754 float64 `(n_db, P)` ERP distance table for triangle-inequality pruning."""
    P = pivot_ids.shape[0]
    out = np.empty((n_db, P), dtype=np.float64)
    for i in nb.prange(n_db):
        b = flat_xy[offsets[i]:offsets[i + 1]]
        for p in range(P):
            pid = pivot_ids[p]
            a = flat_xy[offsets[pid]:offsets[pid + 1]]
            out[i, p] = _erp_ea(a, b, gx, gy, 1e308)
    return out


# =============================================================================
# Trajectory Summary Precomputation & Packed Static 2D STRtree Builder
# =============================================================================

@nb.njit(parallel=True, fastmath=False)
def compute_traj_bnb_summaries(
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    n_db: int,
    gx: float,
    gy: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-trajectory exact summaries for `[0, n_db)`:
      - mbr      : (n_db, 4) [xmin, ymin, xmax, ymax]
      - endpts   : (n_db, 4) [x_start, y_start, x_end, y_end]
      - erp_mass : (n_db,)   sum_i ||p_i - g||_2
      - traj_len : (n_db,)   int64 length
    """
    mbr = np.empty((n_db, 4), dtype=np.float64)
    endpts = np.empty((n_db, 4), dtype=np.float64)
    erp_mass = np.empty(n_db, dtype=np.float64)
    traj_len = np.empty(n_db, dtype=np.int64)

    for i in nb.prange(n_db):
        s = offsets[i]
        e = offsets[i + 1]
        traj_len[i] = e - s
        x0 = flat_xy[s, 0]
        y0 = flat_xy[s, 1]
        xmin, xmax = x0, x0
        ymin, ymax = y0, y0
        mass = 0.0
        for p in range(s, e):
            px = flat_xy[p, 0]
            py = flat_xy[p, 1]
            if px < xmin:
                xmin = px
            if px > xmax:
                xmax = px
            if py < ymin:
                ymin = py
            if py > ymax:
                ymax = py
            dx = px - gx
            dy = py - gy
            mass += math.sqrt(dx * dx + dy * dy)
        mbr[i, 0] = xmin
        mbr[i, 1] = ymin
        mbr[i, 2] = xmax
        mbr[i, 3] = ymax
        endpts[i, 0] = x0
        endpts[i, 1] = y0
        endpts[i, 2] = flat_xy[e - 1, 0]
        endpts[i, 3] = flat_xy[e - 1, 1]
        erp_mass[i] = mass
    return mbr, endpts, erp_mass, traj_len


class PackedSTRTreeIndex:
    """
    Static Sort-Tile-Recursive (STR) 2D R-tree over `[0, n_db)` packed into flat
    contiguous NumPy arrays for zero-Python-overhead Numba best-first search,
    plus optional 16-pivot LAESA metric table for ERP.
    """

    def __init__(
        self,
        flat_xy: np.ndarray,
        offsets: np.ndarray,
        n_db: int,
        metric: str,
        gx: float = 0.0,
        gy: float = 0.0,
        train_end: int = 6000,
        fanout: int = 16,
        n_erp_pivots: int = 16,
    ):
        self.flat_xy = np.ascontiguousarray(flat_xy, dtype=np.float64)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        self.n_db = int(n_db)
        self.metric = metric.lower()
        self.metric_id = {"hausdorff": 0, "dtw": 1, "frechet": 2, "erp": 3}[self.metric]
        self.gx = float(gx)
        self.gy = float(gy)
        self.fanout = int(fanout)
        if (self.flat_xy.ndim != 2 or self.flat_xy.shape[1] != 2 or self.offsets.ndim != 1
                or not (0 < self.n_db < len(self.offsets)) or self.offsets[0] != 0
                or self.offsets[-1] != len(self.flat_xy) or self.fanout < 2):
            raise ValueError('Invalid packed coordinates, offsets, database size or fanout')
        lengths = np.diff(self.offsets)
        if lengths.min() < 1 or lengths.max() > 2000:
            raise ValueError('Tree search requires 1 to 2,000 points per trajectory including queries')
        if not (abs(self.gx) <= 1e6 and abs(self.gy) <= 1e6):
            raise ValueError('Invalid ERP gap')
        # Check the coarse numerical domain without allocating a second copy of the corpus.
        if not (self.flat_xy.min() >= -1e6 and self.flat_xy.max() <= 1e6):
            raise ValueError('Expected finite XY coordinates of magnitude at most 1e6')

        t0 = time.perf_counter()
        self.mbr, self.endpts, self.erp_mass, self.traj_len = compute_traj_bnb_summaries(
            self.flat_xy, self.offsets, self.n_db, self.gx, self.gy
        )
        self._build_strtree()

        if self.metric_id == 3:
            self._build_erp_pivots(min(train_end, self.n_db), n_erp_pivots)
            self.init_oracle_calls = int(len(self.pivot_ids) * self.n_db)
        else:
            self.pivot_ids = np.zeros(0, dtype=np.int64)
            self.db_pivot_dists = np.zeros((0, 0), dtype=np.float64)
            self.node_piv_lo = np.zeros((len(self.node_is_leaf), 0), dtype=np.float64)
            self.node_piv_hi = np.zeros((len(self.node_is_leaf), 0), dtype=np.float64)
            self.init_oracle_calls = 0

        self.build_sec = time.perf_counter() - t0

    def _build_strtree(self) -> None:
        N = self.n_db
        B = self.fanout
        # Sort-Tile-Recursive leaf ordering on trajectory MBR centroids
        cx = 0.5 * (self.mbr[:, 0] + self.mbr[:, 2])
        cy = 0.5 * (self.mbr[:, 1] + self.mbr[:, 3])

        n_leaves = max(1, math.ceil(N / B))
        n_slices = max(1, int(math.ceil(math.sqrt(n_leaves))))
        slice_cap = B * math.ceil(n_leaves / n_slices)

        x_ord = np.argsort(cx, kind="mergesort")
        ordered_ids = np.empty(N, dtype=np.int64)
        pos = 0
        for sl_lo in range(0, N, slice_cap):
            sl_hi = min(N, sl_lo + slice_cap)
            sub = x_ord[sl_lo:sl_hi]
            y_ord = sub[np.argsort(cy[sub], kind="mergesort")]
            ordered_ids[pos:pos + len(y_ord)] = y_ord
            pos += len(y_ord)

        self.leaf_traj_ids = ordered_ids

        # Build bottom-up levels of packed nodes (root placed last, then reversed so root = 0!)
        levels_meta = []
        # Leaf level: each leaf covers [i*B, min(N, (i+1)*B)) in `leaf_traj_ids`
        leaf_spans = [(i * B, min(N, (i + 1) * B)) for i in range(n_leaves)]
        levels_meta.append(("leaf", leaf_spans))

        cur_count = n_leaves
        while cur_count > 1:
            nxt_count = math.ceil(cur_count / B)
            spans = [(i * B, min(cur_count, (i + 1) * B)) for i in range(nxt_count)]
            levels_meta.append(("internal", spans))
            cur_count = nxt_count

        # Assign top-down node IDs: root at level -1 gets ID 0
        levels_rev = list(reversed(levels_meta))
        level_offsets = []
        total_nodes = 0
        for _, spans in levels_rev:
            level_offsets.append(total_nodes)
            total_nodes += len(spans)

        node_is_leaf = np.zeros(total_nodes, dtype=np.uint8)
        node_child_lo = np.zeros(total_nodes, dtype=np.int64)
        node_child_hi = np.zeros(total_nodes, dtype=np.int64)
        node_mbr = np.zeros((total_nodes, 4), dtype=np.float64)
        node_ext = np.zeros((total_nodes, 4), dtype=np.float64)
        node_start_mbr = np.zeros((total_nodes, 4), dtype=np.float64)
        node_end_mbr = np.zeros((total_nodes, 4), dtype=np.float64)
        node_mass_bounds = np.zeros((total_nodes, 2), dtype=np.float64)
        node_min_len = np.zeros(total_nodes, dtype=np.int64)

        # Populate from bottom (leaves) up to root (node 0)
        for rev_idx in range(len(levels_rev) - 1, -1, -1):
            kind, spans = levels_rev[rev_idx]
            base_id = level_offsets[rev_idx]
            if kind == "leaf":
                for idx_s, (lo, hi) in enumerate(spans):
                    u = base_id + idx_s
                    node_is_leaf[u] = 1
                    node_child_lo[u] = lo
                    node_child_hi[u] = hi
                    tids = ordered_ids[lo:hi]
                    m = self.mbr[tids]
                    ep = self.endpts[tids]
                    ms = self.erp_mass[tids]
                    node_mbr[u] = [m[:, 0].min(), m[:, 1].min(), m[:, 2].max(), m[:, 3].max()]
                    node_ext[u] = [m[:, 0].max(), m[:, 1].max(), m[:, 2].min(), m[:, 3].min()]
                    node_start_mbr[u] = [ep[:, 0].min(), ep[:, 1].min(), ep[:, 0].max(), ep[:, 1].max()]
                    node_end_mbr[u] = [ep[:, 2].min(), ep[:, 3].min(), ep[:, 2].max(), ep[:, 3].max()]
                    node_mass_bounds[u] = [ms.min(), ms.max()]
                    node_min_len[u] = int(self.traj_len[tids].min())
            else:
                child_base = level_offsets[rev_idx + 1]
                for idx_s, (lo, hi) in enumerate(spans):
                    u = base_id + idx_s
                    c_lo = child_base + lo
                    c_hi = child_base + hi
                    node_is_leaf[u] = 0
                    node_child_lo[u] = c_lo
                    node_child_hi[u] = c_hi
                    cm = node_mbr[c_lo:c_hi]
                    ce = node_ext[c_lo:c_hi]
                    cs = node_start_mbr[c_lo:c_hi]
                    cd = node_end_mbr[c_lo:c_hi]
                    cms = node_mass_bounds[c_lo:c_hi]
                    node_mbr[u] = [cm[:, 0].min(), cm[:, 1].min(), cm[:, 2].max(), cm[:, 3].max()]
                    node_ext[u] = [ce[:, 0].max(), ce[:, 1].max(), ce[:, 2].min(), ce[:, 3].min()]
                    node_start_mbr[u] = [cs[:, 0].min(), cs[:, 1].min(), cs[:, 2].max(), cs[:, 3].max()]
                    node_end_mbr[u] = [cd[:, 0].min(), cd[:, 1].min(), cd[:, 2].max(), cd[:, 3].max()]
                    node_mass_bounds[u] = [cms[:, 0].min(), cms[:, 1].max()]
                    node_min_len[u] = int(node_min_len[c_lo:c_hi].min())

        self.node_is_leaf = node_is_leaf
        self.node_child_lo = node_child_lo
        self.node_child_hi = node_child_hi
        self.node_mbr = node_mbr
        self.node_ext = node_ext
        self.node_start_mbr = node_start_mbr
        self.node_end_mbr = node_end_mbr
        self.node_mass_bounds = node_mass_bounds
        self.node_min_len = node_min_len

    def _build_erp_pivots(self, n_pool: int, n_pivots: int) -> None:
        P = min(int(n_pivots), max(1, n_pool))
        # Farthest-first selection on endpoint+mass summary inside train_pool (fast & leak-free!)
        rng = np.random.default_rng(2027)
        feats = np.column_stack([self.endpts[:n_pool], self.erp_mass[:n_pool] * 0.1])
        chosen = [int(rng.integers(0, n_pool))]
        min_d2 = np.sum((feats - feats[chosen[0]]) ** 2, axis=1)
        for _ in range(1, P):
            nxt = int(np.argmax(min_d2))
            chosen.append(nxt)
            d2 = np.sum((feats - feats[nxt]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)

        self.pivot_ids = np.asarray(chosen, dtype=np.int64)
        # Pure IEEE-754 float64 pivot-to-DB distances (avoids float32 cast in _distance_kernels)
        self.db_pivot_dists = _compute_erp_pivots_f64(
            self.flat_xy, self.offsets, self.pivot_ids, self.n_db, self.gx, self.gy
        )

        # Propagate [min_piv, max_piv] up the STRtree so internal R-tree nodes also prune via 16 pivots!
        num_nodes = len(self.node_is_leaf)
        node_piv_lo = np.zeros((num_nodes, P), dtype=np.float64)
        node_piv_hi = np.zeros((num_nodes, P), dtype=np.float64)
        for u in range(num_nodes - 1, -1, -1):
            lo, hi = int(self.node_child_lo[u]), int(self.node_child_hi[u])
            if self.node_is_leaf[u] == 1:
                tids = self.leaf_traj_ids[lo:hi]
                pv = self.db_pivot_dists[tids]
                node_piv_lo[u] = pv.min(axis=0)
                node_piv_hi[u] = pv.max(axis=0)
            else:
                node_piv_lo[u] = node_piv_lo[lo:hi].min(axis=0)
                node_piv_hi[u] = node_piv_hi[lo:hi].max(axis=0)
        self.node_piv_lo = node_piv_lo
        self.node_piv_hi = node_piv_hi

    def index_ram_mb(self) -> float:
        pt_end = int(self.offsets[self.n_db])
        raw_bytes = pt_end * 16 + (self.n_db + 1) * 8
        aux_bytes = (
            self.mbr.nbytes
            + self.endpts.nbytes
            + self.erp_mass.nbytes
            + self.traj_len.nbytes
            + self.leaf_traj_ids.nbytes
            + self.node_mbr.nbytes
            + self.node_ext.nbytes
            + self.node_start_mbr.nbytes
            + self.node_end_mbr.nbytes
            + self.node_mass_bounds.nbytes
            + self.db_pivot_dists.nbytes
            + self.node_piv_lo.nbytes
            + self.node_piv_hi.nbytes
        )
        return float(raw_bytes + aux_bytes) / (1024.0 ** 2)

    def query_single(
        self,
        q_pts: np.ndarray,
        k_top: int = 10,
        exclude_id: int = -1,
        init_cands: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, int]:
        if q_pts.ndim != 2 or q_pts.shape[1] < 2 or not 1 <= len(q_pts) <= 2000:
            raise ValueError('Expected 1 to 2,000 query vertices with XY coordinates')
        q_c = np.ascontiguousarray(q_pts[:, :2], dtype=np.float64)
        if not (q_c.min() >= -1e6 and q_c.max() <= 1e6):
            raise ValueError('Query coordinates must be finite with magnitude at most 1e6')
        if not 1 <= int(k_top) <= self.n_db - int(0 <= exclude_id < self.n_db):
            raise ValueError('k exceeds the number of eligible database entries or is nonpositive')
        cands_arr = (
            np.empty(0, dtype=np.int64)
            if init_cands is None
            else np.ascontiguousarray(init_cands, dtype=np.int64)
        )
        return _strtree_best_first_topk(
            q_c,
            int(k_top),
            int(exclude_id),
            self.metric_id,
            self.gx,
            self.gy,
            self.flat_xy,
            self.offsets,
            self.mbr,
            self.endpts,
            self.erp_mass,
            self.traj_len,
            self.leaf_traj_ids,
            self.node_is_leaf,
            self.node_child_lo,
            self.node_child_hi,
            self.node_mbr,
            self.node_ext,
            self.node_start_mbr,
            self.node_end_mbr,
            self.node_mass_bounds,
            self.node_min_len,
            self.pivot_ids,
            self.db_pivot_dists,
            self.node_piv_lo,
            self.node_piv_hi,
            cands_arr,
        )

    def query_batch_exact(
        self,
        query_ids: np.ndarray,
        k_top: int = 32,
        init_cands_batch: Optional[np.ndarray] = None,
        n_threads: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """
        Multi-core exact top-`k_top` search over `[0, n_db)` for local query indices `query_ids`,
        excluding self (`j == query_ids[i]`). Returns:
          - best_ids   : (Q, k_eff) int64 local indices in `[0, n_db)`
          - best_dists : (Q, k_eff) float32 exact distances sorted ascending
          - total_dp   : int total exact trajectory DP evaluations executed
        """
        q_ids = np.ascontiguousarray(query_ids, dtype=np.int64)
        if q_ids.ndim != 1 or np.any(q_ids < 0) or np.any(q_ids >= len(self.offsets)-1):
            raise ValueError('Query IDs must index the packed corpus')
        if int(k_top) < 1:
            raise ValueError('k must be positive')
        Q = len(q_ids)
        # A rectangular batch shares one width. An external-only batch has no excluded rows.
        k_eff = min(int(k_top), self.n_db - int(np.any(q_ids < self.n_db)))
        if init_cands_batch is not None and (np.ndim(init_cands_batch)!=2 or len(init_cands_batch)!=Q):
            raise ValueError('Expected one row of warm-start candidates per query')
        if Q == 0 or k_eff == 0:
            return (
                np.zeros((Q, 0), dtype=np.int64),
                np.zeros((Q, 0), dtype=np.float32),
                0,
            )
        cands_mat = (
            np.empty((Q, 0), dtype=np.int64)
            if init_cands_batch is None
            else np.ascontiguousarray(init_cands_batch, dtype=np.int64)
        )
        prev_threads = nb.get_num_threads()
        eff_threads = min(int(n_threads), nb.config.NUMBA_NUM_THREADS)
        nb.set_num_threads(max(1, eff_threads))
        try:
            best_ids, best_dists, dp_counts = _strtree_parallel_batch_with_dists(
                q_ids,
                k_eff,
                self.metric_id,
                self.gx,
                self.gy,
                self.flat_xy,
                self.offsets,
                self.mbr,
                self.endpts,
                self.erp_mass,
                self.traj_len,
                self.leaf_traj_ids,
                self.node_is_leaf,
                self.node_child_lo,
                self.node_child_hi,
                self.node_mbr,
                self.node_ext,
                self.node_start_mbr,
                self.node_end_mbr,
                self.node_mass_bounds,
                self.node_min_len,
                self.pivot_ids,
                self.db_pivot_dists,
                self.node_piv_lo,
                self.node_piv_hi,
                cands_mat,
            )
        finally:
            nb.set_num_threads(prev_threads)
        return best_ids, best_dists.astype(np.float32), int(np.sum(dp_counts))

    def benchmark_queries(
        self,
        query_ids: np.ndarray,
        k_top: int = 10,
        gt_top_k: Optional[np.ndarray] = None,
        n_threads_batch: int = 16,
        init_cands_batch: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Run single-query (`BATCH_SIZE=1`, `T=1`) latency distribution (`mean, p50, p95, p99`)
        plus multi-thread (`T=n_threads_batch`) QPS, and optionally verify `HR@k == 1.0`.
        Optionally warm-starts upper bound `tau_k` from `init_cands_batch` `(Q, C_warm)`.
        """
        q_ids = np.asarray(query_ids, dtype=np.int64)
        Q = len(q_ids)
        cands_mat = (
            np.empty((Q, 0), dtype=np.int64)
            if init_cands_batch is None
            else np.ascontiguousarray(init_cands_batch, dtype=np.int64)
        )
        # Warmup JIT once
        q0 = self.flat_xy[self.offsets[q_ids[0]]:self.offsets[q_ids[0] + 1]]
        _ = self.query_single(q0, k_top=k_top, exclude_id=int(q_ids[0]), init_cands=cands_mat[0])

        lat_ms = np.empty(Q, dtype=np.float64)
        dp_counts = np.empty(Q, dtype=np.int64)
        results_top = np.empty((Q, k_top), dtype=np.int64)

        for i in range(Q):
            qid = int(q_ids[i])
            qp = self.flat_xy[self.offsets[qid]:self.offsets[qid + 1]]
            t0 = time.perf_counter()
            best_i, dp_c = self.query_single(qp, k_top=k_top, exclude_id=qid, init_cands=cands_mat[i])
            lat_ms[i] = (time.perf_counter() - t0) * 1000.0
            dp_counts[i] = dp_c
            results_top[i] = best_i

        # Multi-core parallel batch QPS
        prev_threads = nb.get_num_threads()
        eff_threads = min(int(n_threads_batch), nb.config.NUMBA_NUM_THREADS)
        nb.set_num_threads(max(1, eff_threads))
        try:
            t_b0 = time.perf_counter()
            _ = _strtree_parallel_batch(
                q_ids,
                int(k_top),
                self.metric_id,
                self.gx,
                self.gy,
                self.flat_xy,
                self.offsets,
                self.mbr,
                self.endpts,
                self.erp_mass,
                self.traj_len,
                self.leaf_traj_ids,
                self.node_is_leaf,
                self.node_child_lo,
                self.node_child_hi,
                self.node_mbr,
                self.node_ext,
                self.node_start_mbr,
                self.node_end_mbr,
                self.node_mass_bounds,
                self.node_min_len,
                self.pivot_ids,
                self.db_pivot_dists,
                self.node_piv_lo,
                self.node_piv_hi,
                cands_mat,
            )
            batch_sec = time.perf_counter() - t_b0
        finally:
            nb.set_num_threads(prev_threads)

        denom_total = sum(
            max(1, (self.n_db - 1) if int(qid) < self.n_db else self.n_db)
            for qid in q_ids
        )
        pruned_frac = 1.0 - float(np.sum(dp_counts)) / max(1.0, float(denom_total))
        mean_ms = float(np.mean(lat_ms))
        batch_qps = float(Q / max(batch_sec, 1e-6))
        out: Dict[str, Any] = {
            "ms_per_query": mean_ms,
            "mean_ms": mean_ms,
            "p50_ms": float(np.percentile(lat_ms, 50.0)),
            "p95_ms": float(np.percentile(lat_ms, 95.0)),
            "p99_ms": float(np.percentile(lat_ms, 99.0)),
            "qps_t1": float(1000.0 / max(mean_ms, 1e-6)),
            f"qps_t{eff_threads}": batch_qps,
            "batch_qps": batch_qps,
            "batch_mean_ms": float(batch_sec * 1000.0 / max(1, Q)),
            "avg_dp_evals": float(np.mean(dp_counts)),
            "pruned_fraction": float(pruned_frac),
            "build_sec": float(self.build_sec),
            "index_mb": float(self.index_ram_mb()),
        }
        if gt_top_k is not None:
            hr_k = np.mean([
                len(set(results_top[i].tolist()) & set(gt_top_k[i, :k_top].tolist())) / float(k_top)
                for i in range(Q)
            ])
            out[f"HR@{k_top}"] = float(hr_k)
        return out


# =============================================================================
# Best-First Binary Min-Heap STRtree Traversal (Numba, fastmath=False)
# =============================================================================

@nb.njit(fastmath=False)
def _node_lower_bound(
    u: int,
    metric_id: int,
    gx: float,
    gy: float,
    q_pts: np.ndarray,
    q_mbr: np.ndarray,
    q_mass: float,
    q_piv: np.ndarray,
    node_mbr: np.ndarray,
    node_ext: np.ndarray,
    node_start_mbr: np.ndarray,
    node_end_mbr: np.ndarray,
    node_mass_bounds: np.ndarray,
    node_min_len: np.ndarray,
    node_piv_lo: np.ndarray,
    node_piv_hi: np.ndarray,
) -> float:
    la = q_pts.shape[0]
    if metric_id == 0:  # Hausdorff
        lb1 = _query_to_rect_max_dist(q_pts, node_mbr[u])
        lb2 = _extremal_interval_lb(q_mbr, node_mbr[u], node_ext[u])
        return (lb1 if lb1 > lb2 else lb2) * _ULP_SAFETY

    if metric_id == 1:  # DTW
        d_s = _pt_to_rect_dist(q_pts[0, 0], q_pts[0, 1], node_start_mbr[u])
        d_e = _pt_to_rect_dist(q_pts[la - 1, 0], q_pts[la - 1, 1], node_end_mbr[u])
        if la >= 2 and node_min_len[u] >= 2:
            lb_end = d_s + d_e
        else:
            lb_end = d_s if d_s > d_e else d_e
        lb_sum = _query_to_rect_sum_dist(q_pts, node_mbr[u])
        lb_ext = _extremal_interval_lb(q_mbr, node_mbr[u], node_ext[u])
        lb = lb_end if lb_end > lb_sum else lb_sum
        if lb_ext > lb:
            lb = lb_ext
        return lb * _ULP_SAFETY

    if metric_id == 2:  # Discrete Frechet
        d_s = _pt_to_rect_dist(q_pts[0, 0], q_pts[0, 1], node_start_mbr[u])
        d_e = _pt_to_rect_dist(q_pts[la - 1, 0], q_pts[la - 1, 1], node_end_mbr[u])
        lb = d_s if d_s > d_e else d_e
        lb_q = _query_to_rect_max_dist(q_pts, node_mbr[u])
        if lb_q > lb:
            lb = lb_q
        lb_ext = _extremal_interval_lb(q_mbr, node_mbr[u], node_ext[u])
        if lb_ext > lb:
            lb = lb_ext
        return lb * _ULP_SAFETY

    # metric_id == 3: ERP (subtractive ULP safety + spatial MBR gap-bounded sum)
    lb_m = _val_to_interval_dist(q_mass, node_mass_bounds[u, 0], node_mass_bounds[u, 1])
    scale_m = max(q_mass, node_mass_bounds[u, 1])
    lb = max(0.0, lb_m - 1e-12 * scale_m)
    lb_sp = _query_to_rect_erp_lb(q_pts, node_mbr[u], gx, gy)
    if lb_sp > lb:
        lb = lb_sp
    n_piv = q_piv.shape[0]
    for p in range(n_piv):
        dp = _val_to_interval_dist(q_piv[p], node_piv_lo[u, p], node_piv_hi[u, p])
        dp_safe = max(0.0, dp - 1e-12 * max(q_piv[p], node_piv_hi[u, p]))
        if dp_safe > lb:
            lb = dp_safe
    return lb * _ULP_SAFETY


@nb.njit(fastmath=False)
def _leaf_traj_lower_bound(
    j: int,
    metric_id: int,
    gx: float,
    gy: float,
    q_pts: np.ndarray,
    q_mbr: np.ndarray,
    q_mass: float,
    q_piv: np.ndarray,
    b_pts: np.ndarray,
    mbr: np.ndarray,
    endpts: np.ndarray,
    erp_mass: np.ndarray,
    db_pivot_dists: np.ndarray,
) -> float:
    la = q_pts.shape[0]
    lb_len = b_pts.shape[0]
    mj = mbr[j]

    if metric_id == 0:  # Hausdorff
        d_qm = _query_to_rect_max_dist(q_pts, mj)
        dx0 = abs(q_mbr[0] - mj[0])
        dy0 = abs(q_mbr[1] - mj[1])
        dx1 = abs(q_mbr[2] - mj[2])
        dy1 = abs(q_mbr[3] - mj[3])
        ext = max(max(dx0, dy0), max(dx1, dy1))
        return max(d_qm, ext) * _ULP_SAFETY

    dsx = q_pts[0, 0] - endpts[j, 0]
    dsy = q_pts[0, 1] - endpts[j, 1]
    d_start = math.sqrt(dsx * dsx + dsy * dsy)
    dex = q_pts[la - 1, 0] - endpts[j, 2]
    dey = q_pts[la - 1, 1] - endpts[j, 3]
    d_end = math.sqrt(dex * dex + dey * dey)

    if metric_id == 1:  # DTW
        lb_kim = (d_start + d_end) if (la >= 2 and lb_len >= 2) else max(d_start, d_end)
        lb_s1 = _query_to_rect_sum_dist(q_pts, mj)
        lb_s2 = _query_to_rect_sum_dist(b_pts, q_mbr)
        return max(lb_kim, max(lb_s1, lb_s2)) * _ULP_SAFETY

    if metric_id == 2:  # Discrete Frechet
        d_qm = _query_to_rect_max_dist(q_pts, mj)
        d_bm = _query_to_rect_max_dist(b_pts, q_mbr)
        return max(max(d_start, d_end), max(d_qm, d_bm)) * _ULP_SAFETY

    # metric_id == 3: ERP (subtractive ULP safety + symmetric spatial MBR bounds)
    lb = max(0.0, abs(q_mass - erp_mass[j]) - 1e-12 * max(q_mass, erp_mass[j]))
    lb_sp1 = _query_to_rect_erp_lb(q_pts, mj, gx, gy)
    if lb_sp1 > lb:
        lb = lb_sp1
    lb_sp2 = _query_to_rect_erp_lb(b_pts, q_mbr, gx, gy)
    if lb_sp2 > lb:
        lb = lb_sp2
    for p in range(q_piv.shape[0]):
        dp = abs(q_piv[p] - db_pivot_dists[j, p])
        dp_safe = max(0.0, dp - 1e-12 * max(q_piv[p], db_pivot_dists[j, p]))
        if dp_safe > lb:
            lb = dp_safe
    return lb * _ULP_SAFETY


@nb.njit(fastmath=False)
def _heap_push(h_keys: np.ndarray, h_vals: np.ndarray, size: int, key: float, val: int) -> int:
    i = size
    h_keys[i] = key
    h_vals[i] = val
    size += 1
    while i > 0:
        parent = (i - 1) >> 1
        if h_keys[i] < h_keys[parent]:
            tk = h_keys[i]
            h_keys[i] = h_keys[parent]
            h_keys[parent] = tk
            tv = h_vals[i]
            h_vals[i] = h_vals[parent]
            h_vals[parent] = tv
            i = parent
        else:
            break
    return size


@nb.njit(fastmath=False)
def _heap_pop(h_keys: np.ndarray, h_vals: np.ndarray, size: int) -> Tuple[float, int, int]:
    top_k = h_keys[0]
    top_v = h_vals[0]
    size -= 1
    if size > 0:
        h_keys[0] = h_keys[size]
        h_vals[0] = h_vals[size]
        i = 0
        while True:
            l = (i << 1) + 1
            r = l + 1
            smallest = i
            if l < size and h_keys[l] < h_keys[smallest]:
                smallest = l
            if r < size and h_keys[r] < h_keys[smallest]:
                smallest = r
            if smallest != i:
                tk = h_keys[i]
                h_keys[i] = h_keys[smallest]
                h_keys[smallest] = tk
                tv = h_vals[i]
                h_vals[i] = h_vals[smallest]
                h_vals[smallest] = tv
                i = smallest
            else:
                break
    return top_k, top_v, size


@nb.njit(fastmath=False)
def _strtree_best_first_topk(
    q_pts: np.ndarray,
    k_top: int,
    exclude_id: int,
    metric_id: int,
    gx: float,
    gy: float,
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    mbr: np.ndarray,
    endpts: np.ndarray,
    erp_mass: np.ndarray,
    traj_len: np.ndarray,
    leaf_traj_ids: np.ndarray,
    node_is_leaf: np.ndarray,
    node_child_lo: np.ndarray,
    node_child_hi: np.ndarray,
    node_mbr: np.ndarray,
    node_ext: np.ndarray,
    node_start_mbr: np.ndarray,
    node_end_mbr: np.ndarray,
    node_mass_bounds: np.ndarray,
    node_min_len: np.ndarray,
    pivot_ids: np.ndarray,
    db_pivot_dists: np.ndarray,
    node_piv_lo: np.ndarray,
    node_piv_hi: np.ndarray,
    init_cands: np.ndarray,
) -> Tuple[np.ndarray, int]:
    # Query summary
    la = q_pts.shape[0]
    n_db = mbr.shape[0]
    xmin, xmax = q_pts[0, 0], q_pts[0, 0]
    ymin, ymax = q_pts[0, 1], q_pts[0, 1]
    q_mass = 0.0
    for i in range(la):
        px, py = q_pts[i, 0], q_pts[i, 1]
        if px < xmin:
            xmin = px
        if px > xmax:
            xmax = px
        if py < ymin:
            ymin = py
        if py > ymax:
            ymax = py
        if metric_id == 3:
            dx = px - gx
            dy = py - gy
            q_mass += math.sqrt(dx * dx + dy * dy)
    q_mbr = np.empty(4, dtype=np.float64)
    q_mbr[0], q_mbr[1], q_mbr[2], q_mbr[3] = xmin, ymin, xmax, ymax

    n_piv = pivot_ids.shape[0]
    q_piv = np.empty(n_piv, dtype=np.float64)
    dp_calls = 0
    if metric_id == 3:
        for p in range(n_piv):
            pid = pivot_ids[p]
            piv_pts = flat_xy[offsets[pid]:offsets[pid + 1]]
            q_piv[p] = _erp_ea(q_pts, piv_pts, gx, gy, 1e308)
            dp_calls += 1

    best_d = np.full(k_top, 1e308, dtype=np.float64)
    best_i = np.full(k_top, -1, dtype=np.int64)
    tau = 1e308

    # Optional TrajMIQ ANN warm-start: tightens initial upper bound tau BEFORE tree expansion
    n_seed_in = init_cands.shape[0]
    seeded_ids = np.empty(n_seed_in, dtype=np.int64)
    n_seeded = 0
    for s_idx in range(n_seed_in):
        cid = init_cands[s_idx]
        if cid < 0 or cid >= n_db or cid == exclude_id:
            continue
        dup = False
        for t_idx in range(n_seeded):
            if seeded_ids[t_idx] == cid:
                dup = True
                break
        if dup:
            continue
        seeded_ids[n_seeded] = cid
        n_seeded += 1

        tau_seed_tol = tau * (1.0 + 1e-12) + 1e-15 if tau < 1e150 else 1e308
        b_pts = flat_xy[offsets[cid]:offsets[cid + 1]]
        lb_seed = _leaf_traj_lower_bound(
            cid, metric_id, gx, gy, q_pts, q_mbr, q_mass, q_piv,
            b_pts, mbr, endpts, erp_mass, db_pivot_dists,
        )
        if lb_seed > tau_seed_tol:
            continue
        if metric_id == 0:
            d = _hausdorff_ea(q_pts, b_pts, tau_seed_tol)
        elif metric_id == 1:
            d = _dtw_ea(q_pts, b_pts, tau_seed_tol)
        elif metric_id == 2:
            d = _frechet_ea(q_pts, b_pts, tau_seed_tol)
        else:
            d = _erp_ea(q_pts, b_pts, gx, gy, tau_seed_tol)
        dp_calls += 1

        if d < best_d[k_top - 1] or (
            d == best_d[k_top - 1] and (best_i[k_top - 1] < 0 or cid < best_i[k_top - 1])
        ):
            ins = k_top - 1
            while ins > 0 and (d < best_d[ins - 1] or (d == best_d[ins - 1] and cid < best_i[ins - 1])):
                best_d[ins] = best_d[ins - 1]
                best_i[ins] = best_i[ins - 1]
                ins -= 1
            best_d[ins] = d
            best_i[ins] = cid
            tau = best_d[k_top - 1]

    max_heap = node_is_leaf.shape[0] + 16
    h_keys = np.empty(max_heap, dtype=np.float64)
    h_vals = np.empty(max_heap, dtype=np.int64)
    h_size = _heap_push(h_keys, h_vals, 0, 0.0, 0)

    while h_size > 0:
        lb_u, u, h_size = _heap_pop(h_keys, h_vals, h_size)
        tau_tol = tau * (1.0 + 1e-12) + 1e-15 if tau < 1e150 else 1e308
        # Strict `lb_u > tau_tol` tie retention (zero false dismissals on exact distance ties!)
        if lb_u > tau_tol:
            break

        if node_is_leaf[u] == 1:
            lo = node_child_lo[u]
            hi = node_child_hi[u]
            for pos_idx in range(lo, hi):
                j = leaf_traj_ids[pos_idx]
                if j == exclude_id:
                    continue
                if n_seeded > 0:
                    was_seeded = False
                    for t_idx in range(n_seeded):
                        if seeded_ids[t_idx] == j:
                            was_seeded = True
                            break
                    if was_seeded:
                        continue
                b_pts = flat_xy[offsets[j]:offsets[j + 1]]
                lb_j = _leaf_traj_lower_bound(
                    j, metric_id, gx, gy, q_pts, q_mbr, q_mass, q_piv,
                    b_pts, mbr, endpts, erp_mass, db_pivot_dists,
                )
                if lb_j > tau_tol:
                    continue

                if metric_id == 0:
                    d = _hausdorff_ea(q_pts, b_pts, tau_tol)
                elif metric_id == 1:
                    d = _dtw_ea(q_pts, b_pts, tau_tol)
                elif metric_id == 2:
                    d = _frechet_ea(q_pts, b_pts, tau_tol)
                else:
                    d = _erp_ea(q_pts, b_pts, gx, gy, tau_tol)
                dp_calls += 1

                if d < best_d[k_top - 1] or (
                    d == best_d[k_top - 1] and (best_i[k_top - 1] < 0 or j < best_i[k_top - 1])
                ):
                    ins = k_top - 1
                    while ins > 0 and (d < best_d[ins - 1] or (d == best_d[ins - 1] and j < best_i[ins - 1])):
                        best_d[ins] = best_d[ins - 1]
                        best_i[ins] = best_i[ins - 1]
                        ins -= 1
                    best_d[ins] = d
                    best_i[ins] = j
                    tau = best_d[k_top - 1]
                    tau_tol = tau * (1.0 + 1e-12) + 1e-15 if tau < 1e150 else 1e308
        else:
            c_lo = node_child_lo[u]
            c_hi = node_child_hi[u]
            for c in range(c_lo, c_hi):
                lb_c = _node_lower_bound(
                    c, metric_id, gx, gy, q_pts, q_mbr, q_mass, q_piv,
                    node_mbr, node_ext, node_start_mbr, node_end_mbr,
                    node_mass_bounds, node_min_len, node_piv_lo, node_piv_hi,
                )
                if lb_c <= tau_tol:
                    h_size = _heap_push(h_keys, h_vals, h_size, lb_c, c)

    return best_i, dp_calls


@nb.njit(parallel=True, fastmath=False)
def _strtree_parallel_batch(
    query_ids: np.ndarray,
    k_top: int,
    metric_id: int,
    gx: float,
    gy: float,
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    mbr: np.ndarray,
    endpts: np.ndarray,
    erp_mass: np.ndarray,
    traj_len: np.ndarray,
    leaf_traj_ids: np.ndarray,
    node_is_leaf: np.ndarray,
    node_child_lo: np.ndarray,
    node_child_hi: np.ndarray,
    node_mbr: np.ndarray,
    node_ext: np.ndarray,
    node_start_mbr: np.ndarray,
    node_end_mbr: np.ndarray,
    node_mass_bounds: np.ndarray,
    node_min_len: np.ndarray,
    pivot_ids: np.ndarray,
    db_pivot_dists: np.ndarray,
    node_piv_lo: np.ndarray,
    node_piv_hi: np.ndarray,
    init_cands_batch: np.ndarray,
) -> np.ndarray:
    Q = query_ids.shape[0]
    out = np.empty((Q, k_top), dtype=np.int64)
    for i in nb.prange(Q):
        qid = query_ids[i]
        qp = flat_xy[offsets[qid]:offsets[qid + 1]]
        best_i, _ = _strtree_best_first_topk(
            qp, k_top, qid, metric_id, gx, gy, flat_xy, offsets,
            mbr, endpts, erp_mass, traj_len, leaf_traj_ids,
            node_is_leaf, node_child_lo, node_child_hi, node_mbr, node_ext,
            node_start_mbr, node_end_mbr, node_mass_bounds, node_min_len,
            pivot_ids, db_pivot_dists, node_piv_lo, node_piv_hi,
            init_cands_batch[i],
        )
        out[i] = best_i
    return out


@nb.njit(fastmath=False)
def _strtree_best_first_topk_with_dists(
    q_pts: np.ndarray,
    k_top: int,
    exclude_id: int,
    metric_id: int,
    gx: float,
    gy: float,
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    mbr: np.ndarray,
    endpts: np.ndarray,
    erp_mass: np.ndarray,
    traj_len: np.ndarray,
    leaf_traj_ids: np.ndarray,
    node_is_leaf: np.ndarray,
    node_child_lo: np.ndarray,
    node_child_hi: np.ndarray,
    node_mbr: np.ndarray,
    node_ext: np.ndarray,
    node_start_mbr: np.ndarray,
    node_end_mbr: np.ndarray,
    node_mass_bounds: np.ndarray,
    node_min_len: np.ndarray,
    pivot_ids: np.ndarray,
    db_pivot_dists: np.ndarray,
    node_piv_lo: np.ndarray,
    node_piv_hi: np.ndarray,
    init_cands: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    la = q_pts.shape[0]
    n_db = mbr.shape[0]
    xmin, xmax = q_pts[0, 0], q_pts[0, 0]
    ymin, ymax = q_pts[0, 1], q_pts[0, 1]
    q_mass = 0.0
    for i in range(la):
        px, py = q_pts[i, 0], q_pts[i, 1]
        if px < xmin:
            xmin = px
        if px > xmax:
            xmax = px
        if py < ymin:
            ymin = py
        if py > ymax:
            ymax = py
        if metric_id == 3:
            dx = px - gx
            dy = py - gy
            q_mass += math.sqrt(dx * dx + dy * dy)
    q_mbr = np.empty(4, dtype=np.float64)
    q_mbr[0], q_mbr[1], q_mbr[2], q_mbr[3] = xmin, ymin, xmax, ymax

    n_piv = pivot_ids.shape[0]
    q_piv = np.empty(n_piv, dtype=np.float64)
    dp_calls = 0
    if metric_id == 3:
        for p in range(n_piv):
            pid = pivot_ids[p]
            piv_pts = flat_xy[offsets[pid]:offsets[pid + 1]]
            q_piv[p] = _erp_ea(q_pts, piv_pts, gx, gy, 1e308)
            dp_calls += 1

    best_d = np.full(k_top, 1e308, dtype=np.float64)
    best_i = np.full(k_top, -1, dtype=np.int64)
    tau = 1e308

    n_seed_in = init_cands.shape[0]
    seeded_ids = np.empty(n_seed_in, dtype=np.int64)
    n_seeded = 0
    for s_idx in range(n_seed_in):
        cid = init_cands[s_idx]
        if cid < 0 or cid >= n_db or cid == exclude_id:
            continue
        dup = False
        for t_idx in range(n_seeded):
            if seeded_ids[t_idx] == cid:
                dup = True
                break
        if dup:
            continue
        seeded_ids[n_seeded] = cid
        n_seeded += 1

        tau_seed_tol = tau * (1.0 + 1e-12) + 1e-15 if tau < 1e150 else 1e308
        b_pts = flat_xy[offsets[cid]:offsets[cid + 1]]
        lb_seed = _leaf_traj_lower_bound(
            cid, metric_id, gx, gy, q_pts, q_mbr, q_mass, q_piv,
            b_pts, mbr, endpts, erp_mass, db_pivot_dists,
        )
        if lb_seed > tau_seed_tol:
            continue
        if metric_id == 0:
            d = _hausdorff_ea(q_pts, b_pts, tau_seed_tol)
        elif metric_id == 1:
            d = _dtw_ea(q_pts, b_pts, tau_seed_tol)
        elif metric_id == 2:
            d = _frechet_ea(q_pts, b_pts, tau_seed_tol)
        else:
            d = _erp_ea(q_pts, b_pts, gx, gy, tau_seed_tol)
        dp_calls += 1

        if d < best_d[k_top - 1] or (
            d == best_d[k_top - 1] and (best_i[k_top - 1] < 0 or cid < best_i[k_top - 1])
        ):
            ins = k_top - 1
            while ins > 0 and (d < best_d[ins - 1] or (d == best_d[ins - 1] and cid < best_i[ins - 1])):
                best_d[ins] = best_d[ins - 1]
                best_i[ins] = best_i[ins - 1]
                ins -= 1
            best_d[ins] = d
            best_i[ins] = cid
            tau = best_d[k_top - 1]

    max_heap = node_is_leaf.shape[0] + 16
    h_keys = np.empty(max_heap, dtype=np.float64)
    h_vals = np.empty(max_heap, dtype=np.int64)
    h_size = _heap_push(h_keys, h_vals, 0, 0.0, 0)

    while h_size > 0:
        lb_u, u, h_size = _heap_pop(h_keys, h_vals, h_size)
        tau_tol = tau * (1.0 + 1e-12) + 1e-15 if tau < 1e150 else 1e308
        if lb_u > tau_tol:
            break

        if node_is_leaf[u] == 1:
            lo = node_child_lo[u]
            hi = node_child_hi[u]
            for pos_idx in range(lo, hi):
                j = leaf_traj_ids[pos_idx]
                if j == exclude_id:
                    continue
                if n_seeded > 0:
                    was_seeded = False
                    for t_idx in range(n_seeded):
                        if seeded_ids[t_idx] == j:
                            was_seeded = True
                            break
                    if was_seeded:
                        continue
                b_pts = flat_xy[offsets[j]:offsets[j + 1]]
                lb_j = _leaf_traj_lower_bound(
                    j, metric_id, gx, gy, q_pts, q_mbr, q_mass, q_piv,
                    b_pts, mbr, endpts, erp_mass, db_pivot_dists,
                )
                if lb_j > tau_tol:
                    continue

                if metric_id == 0:
                    d = _hausdorff_ea(q_pts, b_pts, tau_tol)
                elif metric_id == 1:
                    d = _dtw_ea(q_pts, b_pts, tau_tol)
                elif metric_id == 2:
                    d = _frechet_ea(q_pts, b_pts, tau_tol)
                else:
                    d = _erp_ea(q_pts, b_pts, gx, gy, tau_tol)
                dp_calls += 1

                if d < best_d[k_top - 1] or (
                    d == best_d[k_top - 1] and (best_i[k_top - 1] < 0 or j < best_i[k_top - 1])
                ):
                    ins = k_top - 1
                    while ins > 0 and (d < best_d[ins - 1] or (d == best_d[ins - 1] and j < best_i[ins - 1])):
                        best_d[ins] = best_d[ins - 1]
                        best_i[ins] = best_i[ins - 1]
                        ins -= 1
                    best_d[ins] = d
                    best_i[ins] = j
                    tau = best_d[k_top - 1]
                    tau_tol = tau * (1.0 + 1e-12) + 1e-15 if tau < 1e150 else 1e308
        else:
            c_lo = node_child_lo[u]
            c_hi = node_child_hi[u]
            for c in range(c_lo, c_hi):
                lb_c = _node_lower_bound(
                    c, metric_id, gx, gy, q_pts, q_mbr, q_mass, q_piv,
                    node_mbr, node_ext, node_start_mbr, node_end_mbr,
                    node_mass_bounds, node_min_len, node_piv_lo, node_piv_hi,
                )
                if lb_c <= tau_tol:
                    h_size = _heap_push(h_keys, h_vals, h_size, lb_c, c)

    return best_i, best_d, dp_calls


@nb.njit(parallel=True, fastmath=False)
def _strtree_parallel_batch_with_dists(
    query_ids: np.ndarray,
    k_top: int,
    metric_id: int,
    gx: float,
    gy: float,
    flat_xy: np.ndarray,
    offsets: np.ndarray,
    mbr: np.ndarray,
    endpts: np.ndarray,
    erp_mass: np.ndarray,
    traj_len: np.ndarray,
    leaf_traj_ids: np.ndarray,
    node_is_leaf: np.ndarray,
    node_child_lo: np.ndarray,
    node_child_hi: np.ndarray,
    node_mbr: np.ndarray,
    node_ext: np.ndarray,
    node_start_mbr: np.ndarray,
    node_end_mbr: np.ndarray,
    node_mass_bounds: np.ndarray,
    node_min_len: np.ndarray,
    pivot_ids: np.ndarray,
    db_pivot_dists: np.ndarray,
    node_piv_lo: np.ndarray,
    node_piv_hi: np.ndarray,
    init_cands_batch: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Q = query_ids.shape[0]
    out_i = np.empty((Q, k_top), dtype=np.int64)
    out_d = np.empty((Q, k_top), dtype=np.float64)
    dp_counts = np.empty(Q, dtype=np.int64)
    for i in nb.prange(Q):
        qid = query_ids[i]
        qp = flat_xy[offsets[qid]:offsets[qid + 1]]
        bi, bd, dpc = _strtree_best_first_topk_with_dists(
            qp, k_top, qid, metric_id, gx, gy, flat_xy, offsets,
            mbr, endpts, erp_mass, traj_len, leaf_traj_ids,
            node_is_leaf, node_child_lo, node_child_hi, node_mbr, node_ext,
            node_start_mbr, node_end_mbr, node_mass_bounds, node_min_len,
            pivot_ids, db_pivot_dists, node_piv_lo, node_piv_hi,
            init_cands_batch[i],
        )
        out_i[i] = bi
        out_d[i] = bd
        dp_counts[i] = dpc
    return out_i, out_d, dp_counts
