"""Coverage, width and interval-score metrics (design items G1, G9)."""
import numpy as np
from scipy.stats import beta


def inside(y, lo, hi):
    return (y >= lo) & (y <= hi)


def coverage_pointwise(y, lo, hi):
    """Fraction of (trajectory, time) cells inside the interval."""
    return float(np.mean(inside(y, lo, hi)))


def covered_trajectories(y, lo, hi):
    """Boolean per trajectory: whole curve inside the band (simultaneous coverage unit)."""
    return np.all(inside(y, lo, hi), axis=1)


def coverage_simultaneous(y, lo, hi):
    return float(np.mean(covered_trajectories(y, lo, hi)))


def mean_width(lo, hi):
    return float(np.mean(hi - lo))


def interval_score(y, lo, hi, alpha):
    """Winkler score, lower is better."""
    return float(np.mean((hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)))


def clopper_pearson(k, n, conf=0.95):
    a = 1 - conf
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def binomial_band(nominal, n, z=1.96):
    """95% binomial interval of the nominal level for n test trajectories."""
    h = z * np.sqrt(nominal * (1 - nominal) / n)
    return nominal - h, nominal + h


def crossed_fraction(lo, hi):
    """Fraction of cells with lower > upper (invalid interval, e.g. crossed quantile heads)."""
    return float(np.mean(lo > hi))


def mean_width_valid(lo, hi):
    """Mean width over non-crossed cells only (nan if every cell is crossed)."""
    ok = lo <= hi
    return float(np.mean((hi - lo)[ok])) if ok.any() else float("nan")


def rearrange(lo, hi):
    """Sorted (monotone-rearranged) version of crossed heads: (min, max). Sensitivity only."""
    return np.minimum(lo, hi), np.maximum(lo, hi)
