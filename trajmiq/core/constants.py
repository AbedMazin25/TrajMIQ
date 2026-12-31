"""
Canonical constants, metric IDs, structural parity masks, and tensor channel contracts
for TrajMIQ v2.6 (PVLDB Vol. 20).

All modules (`head.py`, `preprocess.py`, `backbone.py`, `stage1.py`, `stage2.py`,
`eval.py`, `benchmark.py`, `_distance_kernels.py`) import `METRIC_NAME_TO_ID`
and channel dimensions from this single source of truth.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Canonical metric ordering matching `trajmiq/experiments/_distance_kernels.py:metric2d_dispatch`
METRIC_NAMES: Tuple[str, ...] = ("hausdorff", "dtw", "frechet", "erp")
METRIC_NAME_TO_ID: Dict[str, int] = {
    "hausdorff": 0,
    "dtw": 1,
    "frechet": 2,
    "erp": 3,
}
METRIC_ID_TO_NAME: Dict[int, str] = {v: k for k, v in METRIC_NAME_TO_ID.items()}

# Head block layout: 16 blocks, width-parametric D = 16 * d_sub
NUM_HEAD_BLOCKS: int = 16
VALID_EMBED_DIMS: Tuple[int, ...] = (64, 128, 256, 512)

# Spatial clipping & sequence compaction defaults
R_CLIP_DEFAULT: float = 5.0
L_MAX_DEFAULT: int = 256
LEVY_EPS_DEFAULT: float = 0.05

# Per-point auxiliary channel layout (ch3):
#   [0] s_bar          : normalized arc-length coordinate in [0, 1]
#   [1] log1p_m        : log(1 + trapezoidal arc-length vertex mass m_i)
#   [2] m_frac         : m_i / max_j(m_j) in (0, 1]
#   [3] kappa_loc      : bounded Menger curvature asinh(4*Area / max(a*b*c, 1e-8))
#   [4] cum_m_bar      : cumulative multiplicity ratio in (0, 1]
#   --- CoordOnly active channels end at index 5; channels [5..8] zeroed in CoordOnly ---
#   [5] t_norm         : relative timestamp in [0, 1]
#   [6] log1p_tdur_pt  : broadcast log1p(T_dur / T_0)
#   [7] dt_speed       : asinh((ds / dt) / v_0)
#   [8] erp_gap_dist   : asinh(||p_iso - g_iso||_2 / R_clip)
POINT_AUX_COORD_DIM: int = 5
POINT_AUX_DIM: int = 9

# Per-point kinematic channel layout (kin):
#   [0] cos_th         : unit tangent cos(theta)
#   [1] sin_th         : unit tangent sin(theta)
#   [2] cos_dth        : turning angle cos(Delta theta)
#   [3] sin_dth        : turning angle sin(Delta theta)
#   --- CoordOnly active channels end at index 4; channel [4] zeroed in CoordOnly ---
#   [4] accel_dt       : temporal speed difference asinh(Delta v / v_0)
POINT_KIN_COORD_DIM: int = 4
POINT_KIN_DIM: int = 5

# Set-Attention input dimension:
#   [asinh(p_iso / R_clip) (2), NonWrappingDyadicFourier(p_tilde, n_octaves=6) (24),
#    m_frac (1), kappa_loc (1)] = 28
SET_FOURIER_OCTAVES: int = 6
SET_INPUT_DIM: int = 2 + 4 * SET_FOURIER_OCTAVES + 2  # 28

# Trajectory-level global scalar vector (scalars):
#   [0..3]   exact pre-compaction raw_mbr_iso = [min_x, max_x, min_y, max_y] (NO 1/min_x!)
#   [4]      log1p(L_raw)
#   [5]      log1p(L_arc)
#   [6]      radial_sum / L_0  (sum_j ||p_iso_j||_2 / L_0 on uncompacted trajectory)
#   [7..8]   mean_x, mean_y    (uncompacted isotropic mean)
#   [9..10]  std_x, std_y      (uncompacted isotropic std)
#   [11..12] span_x, span_y    (max_x - min_x, max_y - min_y)
#   [13..14] start_x, start_y  (asinh(p_iso_0 / R_clip))
#   [15..16] end_x, end_y      (asinh(p_iso_{L-1} / R_clip))
#   [17]     chord_len         (log1p(||p_iso_{L-1} - p_iso_0||_2))
#   [18]     tortuosity        (log1p(L_arc / max(chord, 1e-4)))
#   --- CoordOnly active scalars end at index 19; channels [19..23] zeroed in CoordOnly ---
#   [19]     log1p(T_dur)
#   [20]     T_dur / T_0
#   [21]     erp_gap_sum / L_0 (sum_j ||p_iso_j - g_iso||_2 / L_0)
#   [22]     start_gap_dist    (log1p(||p_iso_0 - g_iso||_2))
#   [23]     end_gap_dist      (log1p(||p_iso_{L-1} - g_iso||_2))
TRAJ_SCALAR_COORD_DIM: int = 19
TRAJ_SCALAR_DIM: int = 24

# Pre-compaction extensive scalars stored directly for Block B14 (Theorem 1(iv)):
#   [0] L_raw / L_0
#   [1] L_arc / L_arc_0
#   [2] radial_sum / L_0
#   [3] erp_gap_sum / L_0
#   [4] mean_p_iso_x
#   [5] mean_p_iso_y
RAW_B14_DIM: int = 6

# Exact algebraic orientation-reversal parity per Head block (Proposition 1):
#   +1 EVEN       : {B0, B1, B2, B3, B4, B5, B8, B10}
#   -1 ODD        : {B9, B11, B12, B13}
#   SEQUENTIAL    : {B6, B7, B15}
#   EXTENSIVE     : {B14}
EVEN_BLOCKS: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 10)
ODD_BLOCKS: Tuple[int, ...] = (9, 11, 12, 13)
SEQUENTIAL_BLOCKS: Tuple[int, ...] = (6, 7, 15)
EXTENSIVE_BLOCKS: Tuple[int, ...] = (14,)

# Non-learned binary block masks M_{mu, b} in {0, 1} for MeasureGateBank:
# Hausdorff zeroes all odd, sequential, and extensive blocks identically ->
# ||Phi_haus(T) - Phi_haus(T^rev)||_2 == 0 identically.
STRUCTURAL_BLOCK_MASKS: Dict[str, Tuple[int, ...]] = {
    "hausdorff": (1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0),
    "dtw":       (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "frechet":   (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "erp":       (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
}

# TrajMIQ v3 Z_2 x R_{>0} Symmetry-Graded Product-Subspace Lattice:
# Every block transforms in a pure grade of path-reversal parity Z_2 in {+1, -1}
# and trajectory-mass extensivity R_{>0} in {0 (intensive), ext (extensive)}:
#   (+1, 0)   Even Intensive  : {B0, B1, B2, B3, B4, B5, B6, B7, B8, B10} (10 blocks)
#   (-1, 0)   Odd Intensive   : {B9, B11, B12, B13, B15}                  ( 5 blocks)
#   (+1, ext) Even Extensive  : {B14}                                     ( 1 block)
EVEN_BLOCKS_V3: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)
ODD_BLOCKS_V3: Tuple[int, ...] = (9, 11, 12, 13, 15)
EXTENSIVE_BLOCKS_V3: Tuple[int, ...] = (14,)

STRUCTURAL_BLOCK_MASKS_V3: Dict[str, Tuple[int, ...]] = {
    "hausdorff": (1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0),
    "dtw":       (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "frechet":   (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1),
    "erp":       (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
}
