"""Heuristic (uncalibrated) intervals (design item G5). No rescaling is ever applied."""
from statistics import NormalDist

import numpy as np


def z_value(alpha):
    return NormalDist().inv_cdf(1 - alpha / 2)


def gaussian_interval(mean, std, alpha):
    """mean +/- z * std (MC-dropout primary, GP, ensemble)."""
    z = z_value(alpha)
    return mean - z * std, mean + z * std


def ensemble_draws(preds, n_members=5, B=20, rng=None):
    """preds: (S, n, T) saved FNO-P seeds. Draw n_members of S without replacement,
    B times. Returns (mean, std), each (B, n, T), std with ddof=1 over the members;
    build the interval with gaussian_interval(mean, std, alpha)."""
    S = preds.shape[0]
    means, stds = [], []
    for _ in range(B):
        idx = rng.choice(S, size=n_members, replace=False)
        sub = preds[idx]
        means.append(sub.mean(axis=0))
        stds.append(sub.std(axis=0, ddof=1))
    return np.stack(means), np.stack(stds)


def quantile_interval(q, levels, alpha):
    """q: (n, T, L) quantile heads at `levels`. Returns [q_{alpha/2}, q_{1-alpha/2}]."""
    levels = np.asarray(levels)

    def pick(lv):
        i = np.where(np.isclose(levels, lv))[0]
        if i.size != 1:
            raise ValueError(f"level {lv} not stored; stored levels {levels.tolist()}")
        return q[:, :, i[0]]

    return pick(alpha / 2), pick(1 - alpha / 2)
