"""Stored Phase 5 conformal parameters for signal (b). Reads band parameters only (no labels, no predictions)."""
import numpy as np
from shift_audit.apply import load_store, extend_last


def load_halfwidth(family, obs_index, T, alpha=0.1, method="mc_pw", row=0):
    """Canonical partition row only (row 0 = calibration-set row; other rows resample a pool containing test).
    Returns (11, T): ten seeds plus the seed mean, extended past tau = 5 by repeating the last element."""
    Z = load_store(family, method, alpha, predictor="fno_p")
    q = np.asarray(Z["q"])[row, :, obs_index, :]
    q = np.asarray(extend_last(q, T), dtype=np.float64)
    return np.concatenate([q, q.mean(0, keepdims=True)], 0)
