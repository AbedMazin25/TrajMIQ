"""
Pytest Contract Suite for TrajMIQ v2.6 (PVLDB Vol. 20).

Executes the full 11-gate mathematical, leakage, numerical-stability,
admissible BnB, and shared 4-metric PQ16 verification suite.
"""

from __future__ import annotations

import torch

from trajmiq.core.verify_gates import verify_all_gates


def test_trajmiq_v26_all_gates() -> None:
    verify_all_gates(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
