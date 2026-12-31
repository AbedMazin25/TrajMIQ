"""
Fast Numba-jitted exact trajectory distance kernels for 2D trajectories:
  - dtw2d(a, b)              : Dynamic Time Warping
  - hausdorff2d(a, b)        : Symmetric Hausdorff (Taha-Hanbury early exit)
  - frechet2d(a, b)          : Discrete Frechet (Eiter-Mannila 1994)
  - erp2d(a, b, gx, gy)      : Edit Distance with Real Penalty (Chen & Ng, VLDB 2004)
  - query_to_db_exact(...)   : Parallel O(Q * N_db) exact distances for 1M-scale eval
                               and O(N*(M+K)) sub-quadratic active candidate scoring.

All functions accept contiguous (L, 2) float32/float64 ndarrays and return float64.
"""

import numpy as np
try:
    import numba as nb
except ImportError:  # Pure-Python fallback when numba is unavailable (e.g. local CI)
    class _NumbaFallback:
        prange = staticmethod(range)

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


@nb.njit(cache=True, fastmath=False, boundscheck=False)
def dtw2d(a, b):
    """
    DTW between two 2D trajectories using Euclidean local distance.
    a: (La, 2), b: (Lb, 2), returns scalar DTW distance.
    O(La*Lb) time, O(Lb) rolling buffer memory.
    """
    La = a.shape[0]
    Lb = b.shape[0]
    if La == 0 and Lb == 0:
        return 0.0
    if La == 0 or Lb == 0:
        return np.inf
    INF = np.inf

    prev = np.empty(Lb + 1, dtype=np.float64)
    curr = np.empty(Lb + 1, dtype=np.float64)
    for j in range(Lb + 1):
        prev[j] = INF
    prev[0] = 0.0

    for i in range(1, La + 1):
        curr[0] = INF
        ax = a[i - 1, 0]
        ay = a[i - 1, 1]
        for j in range(1, Lb + 1):
            dx = ax - b[j - 1, 0]
            dy = ay - b[j - 1, 1]
            cost = (dx * dx + dy * dy) ** 0.5
            m = prev[j - 1]
            if prev[j] < m:
                m = prev[j]
            if curr[j - 1] < m:
                m = curr[j - 1]
            curr[j] = cost + m
        for j in range(Lb + 1):
            prev[j] = curr[j]
    return prev[Lb]


@nb.njit(cache=True, fastmath=False, boundscheck=False)
def hausdorff2d(a, b):
    """
    Symmetric Hausdorff between two 2D trajectories:
      max( max_i min_j d(a_i, b_j),  max_j min_i d(a_i, b_j) )
    Uses early-termination optimization (Taha-Hanbury 2015).
    """
    La = a.shape[0]
    Lb = b.shape[0]
    if La == 0 and Lb == 0:
        return 0.0
    if La == 0 or Lb == 0:
        return np.inf

    h_ab = 0.0
    for i in range(La):
        ax = a[i, 0]; ay = a[i, 1]
        m = np.inf
        for j in range(Lb):
            dx = ax - b[j, 0]
            dy = ay - b[j, 1]
            d2 = dx * dx + dy * dy
            if d2 < m:
                m = d2
            if m < h_ab:
                break
        if m > h_ab:
            h_ab = m

    h_ba = 0.0
    for j in range(Lb):
        bx = b[j, 0]; by = b[j, 1]
        m = np.inf
        for i in range(La):
            dx = a[i, 0] - bx
            dy = a[i, 1] - by
            d2 = dx * dx + dy * dy
            if d2 < m:
                m = d2
            if m < h_ba:
                break
        if m > h_ba:
            h_ba = m

    h = h_ab if h_ab > h_ba else h_ba
    return h ** 0.5


@nb.njit(cache=True, fastmath=False, boundscheck=False)
def frechet2d(a, b):
    """
    Exact Discrete Frechet distance (Eiter & Mannila 1994) between 2D curves.
    Recurrence:
      c(i, j) = max( ||a_i - b_j||_2, min(c(i-1, j-1), c(i-1, j), c(i, j-1)) )
    O(La*Lb) time, O(Lb) rolling buffer memory.
    """
    La = a.shape[0]
    Lb = b.shape[0]
    if La == 0 and Lb == 0:
        return 0.0
    if La == 0 or Lb == 0:
        return np.inf

    prev = np.empty(Lb, dtype=np.float64)
    curr = np.empty(Lb, dtype=np.float64)

    ax0 = a[0, 0]
    ay0 = a[0, 1]
    for j in range(Lb):
        dx = ax0 - b[j, 0]
        dy = ay0 - b[j, 1]
        d = (dx * dx + dy * dy) ** 0.5
        if j == 0:
            prev[0] = d
        else:
            prev[j] = prev[j - 1] if prev[j - 1] > d else d

    for i in range(1, La):
        ax = a[i, 0]
        ay = a[i, 1]
        dx0 = ax - b[0, 0]
        dy0 = ay - b[0, 1]
        d0 = (dx0 * dx0 + dy0 * dy0) ** 0.5
        curr[0] = prev[0] if prev[0] > d0 else d0

        for j in range(1, Lb):
            dx = ax - b[j, 0]
            dy = ay - b[j, 1]
            d = (dx * dx + dy * dy) ** 0.5
            m = prev[j - 1]
            if prev[j] < m:
                m = prev[j]
            if curr[j - 1] < m:
                m = curr[j - 1]
            curr[j] = d if d > m else m

        for j in range(Lb):
            prev[j] = curr[j]

    return prev[Lb - 1]


@nb.njit(cache=True, fastmath=False, boundscheck=False)
def erp2d(a, b, gx, gy):
    """
    Exact Edit Distance with Real Penalty (Chen & Ng, VLDB 2004).
    Gap reference point g = (gx, gy) is computed strictly on the training split
    centroid so ERP is a true metric (exact triangle inequality) with zero test leakage.
    O(La*Lb) time, O(La + Lb) memory.
    """
    La = a.shape[0]
    Lb = b.shape[0]
    if La == 0 and Lb == 0:
        return 0.0
    if La == 0:
        s_b = 0.0
        for j in range(Lb):
            dx = b[j, 0] - gx
            dy = b[j, 1] - gy
            s_b += (dx * dx + dy * dy) ** 0.5
        return s_b
    if Lb == 0:
        s_a = 0.0
        for i in range(La):
            dx = a[i, 0] - gx
            dy = a[i, 1] - gy
            s_a += (dx * dx + dy * dy) ** 0.5
        return s_a

    ga = np.empty(La, dtype=np.float64)
    for i in range(La):
        dx = a[i, 0] - gx
        dy = a[i, 1] - gy
        ga[i] = (dx * dx + dy * dy) ** 0.5

    gb = np.empty(Lb, dtype=np.float64)
    for j in range(Lb):
        dx = b[j, 0] - gx
        dy = b[j, 1] - gy
        gb[j] = (dx * dx + dy * dy) ** 0.5

    prev = np.empty(Lb + 1, dtype=np.float64)
    curr = np.empty(Lb + 1, dtype=np.float64)
    prev[0] = 0.0
    for j in range(1, Lb + 1):
        prev[j] = prev[j - 1] + gb[j - 1]

    for i in range(1, La + 1):
        curr[0] = prev[0] + ga[i - 1]
        ax = a[i - 1, 0]
        ay = a[i - 1, 1]
        gai = ga[i - 1]
        for j in range(1, Lb + 1):
            dx = ax - b[j - 1, 0]
            dy = ay - b[j - 1, 1]
            match_cost = prev[j - 1] + (dx * dx + dy * dy) ** 0.5
            del_a = prev[j] + gai
            del_b = curr[j - 1] + gb[j - 1]
            m = match_cost
            if del_a < m:
                m = del_a
            if del_b < m:
                m = del_b
            curr[j] = m
        for j in range(Lb + 1):
            prev[j] = curr[j]

    return prev[Lb]


@nb.njit(cache=True, fastmath=False, boundscheck=False)
def metric2d_dispatch(a, b, metric_id, gx, gy):
    """
    metric_id: 0 = hausdorff, 1 = dtw, 2 = frechet, 3 = erp
    """
    if metric_id == 0:
        return hausdorff2d(a, b)
    elif metric_id == 1:
        return dtw2d(a, b)
    elif metric_id == 2:
        return frechet2d(a, b)
    elif metric_id == 3:
        return erp2d(a, b, gx, gy)
    else:
        return np.nan


@nb.njit(parallel=True, fastmath=False, boundscheck=False)
def compute_indexed_pairs(flat_xy, offsets, pair_i, pair_j, metric_id, gx, gy):
    """
    Compute exact trajectory distances for an arbitrary list of (pair_i[k], pair_j[k])
    in parallel across all Numba threads (used by O(N*(M+K)) active Stage-2 and
    1M-scale query-to-database evaluation without materializing N x N).
    """
    K = pair_i.shape[0]
    out = np.empty(K, dtype=np.float32)
    for k in nb.prange(K):
        i = pair_i[k]
        j = pair_j[k]
        if i == j:
            out[k] = 0.0
        else:
            a = flat_xy[offsets[i]:offsets[i + 1]]
            b = flat_xy[offsets[j]:offsets[j + 1]]
            out[k] = np.float32(metric2d_dispatch(a, b, metric_id, gx, gy))
    return out


@nb.njit(parallel=True, fastmath=False, boundscheck=False)
def compute_indexed_pairs_rev(flat_xy, offsets, pair_i, pair_j, rev_j, metric_id, gx, gy):
    """
    Compute exact trajectory distances for (T_{pair_i[k]}, T_{pair_j[k]}^{rev_j[k]}).
    Note: when pair_i[k] == pair_j[k] and rev_j[k] is True, d(T_i, T_i^rev) is NOT 0
    for directed measures (DTW, Frechet, ERP) and is evaluated explicitly.
    """
    K = pair_i.shape[0]
    out = np.empty(K, dtype=np.float32)
    for k in nb.prange(K):
        i = pair_i[k]
        j = pair_j[k]
        is_rev = bool(rev_j[k])
        if i == j and not is_rev:
            out[k] = 0.0
        else:
            a = flat_xy[offsets[i]:offsets[i + 1]]
            b_src = flat_xy[offsets[j]:offsets[j + 1]]
            if is_rev:
                Lb = b_src.shape[0]
                b = np.empty((Lb, 2), dtype=np.float64)
                for idx in range(Lb):
                    b[idx, 0] = b_src[Lb - 1 - idx, 0]
                    b[idx, 1] = b_src[Lb - 1 - idx, 1]
                out[k] = np.float32(metric2d_dispatch(a, b, metric_id, gx, gy))
            else:
                out[k] = np.float32(metric2d_dispatch(a, b_src, metric_id, gx, gy))
    return out


@nb.njit(parallel=True, fastmath=False, boundscheck=False)
def compute_query_to_db(flat_xy, offsets, query_idx, db_idx, metric_id, gx, gy):
    """
    Exact (Q, N_db) distance matrix from query_idx to db_idx in parallel.
    """
    Q = query_idx.shape[0]
    N_db = db_idx.shape[0]
    out = np.empty((Q, N_db), dtype=np.float32)
    for q in nb.prange(Q):
        qi = query_idx[q]
        a = flat_xy[offsets[qi]:offsets[qi + 1]]
        for d in range(N_db):
            dj = db_idx[d]
            if qi == dj:
                out[q, d] = 0.0
            else:
                b = flat_xy[offsets[dj]:offsets[dj + 1]]
                out[q, d] = np.float32(metric2d_dispatch(a, b, metric_id, gx, gy))
    return out


def pack_trajs_xy(trajs):
    """
    Pack a list of trajectories into (flat_xy: (total_pts, 2) float64, offsets: (N+1,) int64)
    for zero-GIL Numba parallel indexing.
    """
    n = len(trajs)
    offsets = np.zeros(n + 1, dtype=np.int64)
    for i, t in enumerate(trajs):
        offsets[i + 1] = offsets[i] + len(t)
    flat_xy = np.empty((offsets[-1], 2), dtype=np.float64)
    for i, t in enumerate(trajs):
        s, e = offsets[i], offsets[i + 1]
        if e > s:
            arr = np.asarray(t, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            flat_xy[s:e, 0] = arr[:, 0]
            flat_xy[s:e, 1] = arr[:, 1]
    return flat_xy, offsets


def compute_train_centroid(trajs, train_end):
    """
    Compute spatial centroid (gx, gy) strictly over trajectories [0, train_end)
    for leak-free ERP gap penalty.
    """
    sx = 0.0
    sy = 0.0
    cnt = 0
    for t in trajs[:train_end]:
        arr = np.asarray(t, dtype=np.float64)
        if arr.size == 0:
            continue
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        sx += float(arr[:, 0].sum())
        sy += float(arr[:, 1].sum())
        cnt += arr.shape[0]
    return sx / max(cnt, 1), sy / max(cnt, 1)


def warmup():
    """Trigger Numba compilation once."""
    x = np.random.rand(5, 2)
    y = np.random.rand(5, 2)
    dtw2d(x, y)
    hausdorff2d(x, y)
    frechet2d(x, y)
    erp2d(x, y, 0.5, 0.5)
