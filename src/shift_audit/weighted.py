"""Density-ratio weights and weighted split conformal (design item P6).

Label-free by construction: only covariates enter. The weights are a regularised extrapolation when the
covariate supports are disjoint, which is the case for S2 and S3, so every use reports effective sample size
and the share of infinite bands.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def param_features(family, params):
    """Covariates of the parameter shift (S3). params = J, hx, hz, delta per trajectory."""
    p = np.asarray(params, dtype=np.float64)
    if family == "tfim":
        cols = [p[:, 1]]
    elif family == "lfim":
        cols = [p[:, 1], np.abs(p[:, 2])]
    elif family == "xxz":
        cols = [p[:, 3], np.abs(p[:, 2])]
    else:
        raise ValueError(family)
    X = np.stack(cols, 1)
    if not np.isfinite(X).all():
        raise ValueError("non-finite covariate")
    return X


def size_features(N):
    """Covariate of the size shift (S2)."""
    return np.asarray(N, dtype=np.float64).reshape(-1, 1)


def _fit_logistic(X, t, C):
    n, d = X.shape
    Xb = np.hstack([X, np.ones((n, 1))])

    def fun(w):
        z = Xb @ w
        loss = np.sum(np.logaddexp(0.0, z) - t * z) + 0.5 / C * np.dot(w[:-1], w[:-1])
        g = Xb.T @ (expit(z) - t)
        g[:-1] += w[:-1] / C
        return loss, g

    res = minimize(fun, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 1000})
    return res.x


def density_ratio_weights(x_cal, x_new, C=1.0, clip=30.0):
    """w(x) = p_new(x) / p_cal(x) from a regularised logistic classifier (new = 1, calibration = 0) on
    standardised features. Returns (w_cal, w_new)."""
    x_cal = np.asarray(x_cal, dtype=np.float64)
    x_new = np.asarray(x_new, dtype=np.float64)
    n0, n1 = len(x_cal), len(x_new)
    pooled = np.vstack([x_cal, x_new])
    mu = pooled.mean(axis=0)
    sd = pooled.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X = (pooled - mu) / sd
    t = np.r_[np.zeros(n0), np.ones(n1)]
    w = _fit_logistic(X, t, C)
    z = np.clip(np.hstack([X, np.ones((n0 + n1, 1))]) @ w, -clip, clip)
    wt = np.exp(z) * (n0 / n1)
    return wt[:n0], wt[n0:]


def weighted_quantile(scores, w_cal, w_new, alpha, tol=1e-9):
    """Weighted split-conformal radius for each new point (Tibshirani et al.).
    scores (n,), w_cal (n,), w_new (m,) -> (m,); inf where the weighted mass cannot reach 1 - alpha.
    With all weights equal to one this is the k-th smallest score, k = ceil((n + 1)(1 - alpha))."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    w = np.asarray(w_cal, dtype=np.float64).ravel()
    order = np.argsort(s, kind="stable")
    s, w = s[order], w[order]
    cw = np.cumsum(w)
    target = (1.0 - alpha) * (cw[-1] + np.atleast_1d(np.asarray(w_new, dtype=np.float64))) - tol
    idx = np.searchsorted(cw, target, side="left")
    out = np.full(idx.shape, np.inf)
    ok = idx < s.size
    out[ok] = s[idx[ok]]
    return out


def weighted_quantile_pooled(scores, w_cal, w_new, alpha):
    """scores (n, T) pooled over (trajectory, time) pairs; each pair carries its trajectory's weight."""
    s = np.asarray(scores, dtype=np.float64)
    w = np.repeat(np.asarray(w_cal, dtype=np.float64)[:, None], s.shape[1], axis=1)
    return weighted_quantile(s.ravel(), w.ravel(), w_new, alpha)


def effective_sample_size(w):
    w = np.asarray(w, dtype=np.float64)
    return float(w.sum() ** 2 / np.sum(w ** 2))
