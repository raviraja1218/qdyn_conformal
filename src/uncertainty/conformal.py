"""Conformal bands for one observable (design item G6). Arrays are (n, T), T = 101.

Methods: sc_pw, mc_pw, sc_sim, mc_sim, cqr_pw, cqr_sim.
  pw  = pointwise: calibration scores pooled over (trajectory, time) pairs
        (mc_pw: pooled within each Mondrian time bin).
  sim = simultaneous: one score per trajectory (max over time), so the
        finite-sample guarantee holds per trajectory.
Rank rule: threshold = k-th smallest score, k = ceil((n+1)(1-alpha)); +inf if k > n.
fit_band returns parameters; apply_band is the only way a band is built from them.
"""
import numpy as np

METHODS = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
SIGMA_FLOOR = 1e-8  # Amendment 3: RMS below 1e-8 is numerical zero


def rank_k(n, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    return int(np.ceil((n + 1) * (1 - alpha) - 1e-9))


def conformal_quantile(scores, alpha):
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = s.size
    k = rank_k(n, alpha)
    if k > n:
        return np.inf
    return float(np.partition(s, k - 1)[k - 1])


def time_bins(times, width=1.0, n_bins=5):
    """Mondrian time bins [0,1),...,[4,5]; the last bin includes tau = 5."""
    b = np.floor(np.asarray(times) / width + 1e-9).astype(int)
    return np.minimum(b, n_bins - 1)


def sigma_from_val(y_val, yhat_val):
    """Per-time mean absolute residual on `val` (scale for mc_sim)."""
    return np.maximum(np.mean(np.abs(y_val - yhat_val), axis=0), SIGMA_FLOOR)


def _cqr_scores(y, qlo, qhi):
    return np.maximum(qlo - y, y - qhi)


def fit_band(method, alpha, y, yhat=None, qlo=None, qhi=None, sigma=None, bins=None):
    """Calibrate on (n, T) arrays. Returns a parameter dict of numpy arrays/strings."""
    if method not in METHODS:
        raise ValueError(method)
    n, T = y.shape
    p = {"method": np.str_(method), "alpha": np.float64(alpha), "n_cal": np.int64(n),
         "k": np.int64(rank_k(n if method.endswith("sim") else n * T, alpha))}
    if method.startswith("cqr"):
        sc = _cqr_scores(y, qlo, qhi)
        p["kind"] = np.str_("cqr")
        p["sigma"] = np.ones(T)
    else:
        sc = np.abs(y - yhat)
        p["kind"] = np.str_("abs")
        p["sigma"] = np.ones(T)
    if method == "mc_sim":
        if sigma is None:
            raise ValueError("mc_sim needs sigma (per-time scale from val)")
        sigma = np.maximum(np.asarray(sigma, dtype=np.float64), SIGMA_FLOOR)
        sc = sc / sigma
        p["kind"] = np.str_("scaled")
        p["sigma"] = sigma
    if method.endswith("sim"):
        q = conformal_quantile(sc.max(axis=1), alpha)
        p["q"] = np.full(T, q)
    elif method == "mc_pw":
        if bins is None:
            raise ValueError("mc_pw needs time bins")
        bins = np.asarray(bins)
        p["q"] = np.empty(T)
        for b in np.unique(bins):
            p["q"][bins == b] = conformal_quantile(sc[:, bins == b], alpha)
        p["bins"] = bins
    else:  # sc_pw, cqr_pw
        p["q"] = np.full(T, conformal_quantile(sc, alpha))
    return p


def apply_band(p, yhat=None, qlo=None, qhi=None):
    """Band (lo, hi), each (n, T), from stored parameters and a point prediction
    (abs/scaled kinds) or quantile heads (cqr kind)."""
    kind = str(p["kind"])
    q = np.asarray(p["q"])
    if kind == "cqr":
        return qlo - q, qhi + q
    half = q * np.asarray(p["sigma"]) if kind == "scaled" else q
    return yhat - half, yhat + half


def save_params(path, p):
    np.savez(path, **p)


def load_params(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}
