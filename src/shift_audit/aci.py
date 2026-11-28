"""Adaptive conformal inference along time (Gibbs and Candes), design item P7.

Both modes use the evaluated data's own earlier-time labels ("oracle feedback"): they are NOT label-free.
"""
import numpy as np


def aci_bound(alpha1, gamma, T):
    """Bound on |time-averaged miss rate - alpha|: (max(alpha1, 1 - alpha1) + gamma) / (gamma T)."""
    return (max(alpha1, 1.0 - alpha1) + gamma) / (gamma * T)


def _radius(sorted_scores, alpha_t):
    """k-th smallest calibration score, k = ceil((n + 1)(1 - alpha_t)); inf if k > n, 0 if k < 1."""
    n = sorted_scores.size
    a = np.atleast_1d(np.asarray(alpha_t, dtype=np.float64))
    k = np.ceil((n + 1) * (1.0 - a) - 1e-9).astype(np.int64)
    out = np.where(k > n, np.inf, 0.0).astype(np.float64)
    ok = (k >= 1) & (k <= n)
    out[ok] = sorted_scores[k[ok] - 1]
    return out


def aci_run(y, yhat, cal_scores, alpha, gamma, mode):
    """y, yhat: (n, T) on consecutive steps. cal_scores: calibration absolute residuals (any shape).
    mode 'cross': one alpha_t for all trajectories, err_t = share missing at step t.
    mode 'traj': one alpha_t per trajectory, err_t = its own miss.
    Returns dict: alpha_path (A, T), radius (A, T), covered (n, T) with A = 1 or n."""
    if mode not in ("cross", "traj"):
        raise ValueError(mode)
    s = np.sort(np.asarray(cal_scores, dtype=np.float64).ravel())
    n, T = y.shape
    res = np.abs(y - yhat)
    a = np.full(1 if mode == "cross" else n, float(alpha))
    alpha_path = np.empty((a.size, T))
    radius = np.empty((a.size, T))
    covered = np.empty((n, T), dtype=bool)
    for t in range(T):
        r = _radius(s, a)
        cov = res[:, t] <= r
        alpha_path[:, t] = a
        radius[:, t] = r
        covered[:, t] = cov
        err = (1.0 - cov.mean()) if mode == "cross" else (~cov).astype(np.float64)
        a = a + gamma * (alpha - err)
    return {"alpha_path": alpha_path, "radius": radius, "covered": covered, "mode": mode, "gamma": gamma}
