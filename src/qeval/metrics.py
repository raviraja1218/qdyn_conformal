"""Metrics, split conformal and CRC-horizon utilities (Amendment 3 definitions)."""
import numpy as np
from scipy.stats import beta


ZERO_RMS = 1e-8   # numerical zero for RMS(y); simulator noise on exactly-zero observables is ~1e-13


def pooled_relerr(yhat, y):
    """sqrt(sum (yhat-y)^2) / sqrt(sum y^2) over all trajectories and times; nan (unestimable) if RMS(y) < ZERO_RMS."""
    if np.sqrt((y ** 2).mean()) < ZERO_RMS:
        return float("nan")
    return float(np.sqrt(((yhat - y) ** 2).sum()) / np.sqrt((y ** 2).sum()))


def rmse(yhat, y):
    return float(np.sqrt(((yhat - y) ** 2).mean()))


def persistence(y):
    """y: (n, T) for one observable -> prediction holding the initial value."""
    return np.repeat(y[:, :1], y.shape[1], axis=1)


def clopper_pearson(k, n, conf=0.95):
    a = 1 - conf
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def conformal_k(n, alpha):
    return int(np.ceil((n + 1) * (1 - alpha)))


def conformal_quantile(scores, alpha):
    """Conservative split-conformal order statistic; inf if k > n (never substitute the largest finite score)."""
    n = len(scores); k = conformal_k(n, alpha)
    return float("inf") if k > n else float(np.sort(scores)[k - 1])


def crc_select(loss, alpha, B=1.0):
    """loss (n, G): per-trajectory loss in [0, B], nondecreasing along the ascending lambda grid.
    Returns the index of the largest lambda with (sum loss + B)/(n+1) <= alpha, or None (unestimable)."""
    n = loss.shape[0]; bound = (loss.sum(0) + B) / (n + 1)
    ok = np.where(bound <= alpha)[0]
    return int(ok.max()) if len(ok) else None


def horizon_signal(sigma):
    """Label-free signal: running maximum over time of the ensemble std, (n, T)."""
    return np.maximum.accumulate(sigma, axis=1)


def certified_horizon(cm, times, lam):
    """Last time at which the running-max signal is still <= lam; -1 if none."""
    idx = (cm <= lam).sum(1)
    return np.where(idx > 0, times[np.clip(idx - 1, 0, None)], -1.0)


def failure_time(err, times, eps):
    """First time the absolute error exceeds eps; inf if it never does within the window."""
    bad = err > eps
    return np.where(bad.any(1), times[bad.argmax(1)], np.inf)


def horizon_loss(cm, times, t_fail, grid):
    """1 if the certified horizon reaches (or passes) the true failure time. Nondecreasing in lambda."""
    return np.stack([(certified_horizon(cm, times, l) >= t_fail).astype(float) for l in grid], 1)
