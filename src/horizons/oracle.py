"""Oracle horizon from reference errors (evaluation comparator only; never a signal)."""
import numpy as np


def first_exceed_index(err, eps):
    """err (n, T) absolute error. Index of the first t with err > eps, T if never."""
    ex = err > eps
    return np.where(ex.any(1), ex.argmax(1), err.shape[1]).astype(np.int64)


def oracle_horizon(idx, times):
    """Last time before the first exceedance. Censored (never exceeds): last time of the window.
    Exceedance at index 0: -1.0 (no trusted time). Returns (horizon, censored)."""
    times = np.asarray(times, dtype=np.float64); T = len(times)
    prev = times[np.clip(idx - 1, 0, T - 1)]
    h = np.where(idx >= T, times[-1], np.where(idx > 0, prev, -1.0))
    return h, idx >= T
