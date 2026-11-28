"""Conformal risk control of the trust-horizon stopping rule (Amendment 1 section 6). Arrays in, arrays out.
cm: running-max signal (n, T). Stop at the first index with s >= lambda (index = number of entries < lambda),
or at T-1 if the signal never reaches lambda. Loss = 1 if the error exceeded epsilon at some index <= stop."""
import numpy as np
from qeval.metrics import crc_select


def make_grid(cm, n_q=801):
    g = np.unique(np.quantile(cm.ravel(), np.linspace(0, 1, n_q)))
    return np.unique(np.concatenate([[0.0], g, [np.inf]]))


def count_below_grid(cm, grid):
    return (cm[:, :, None] < grid[None, None, :]).sum(1)          # (n, G)


def count_below(cm, lam):
    return (cm < lam).sum(1)                                       # (n,)


def loss_from_counts(fail_idx, cnt, T):
    stop = np.minimum(cnt, T - 1)
    f = fail_idx if cnt.ndim == 1 else fail_idx[:, None]
    return (f <= stop).astype(float)


def loss_old_convention(fail_idx, cnt, T):
    """Convention of qeval.metrics.horizon_loss: the failure must be at or before the certified horizon (index cnt-1)."""
    last = np.where(cnt >= T, T - 1, cnt - 1)
    f = fail_idx if cnt.ndim == 1 else fail_idx[:, None]
    return (f <= last).astype(float)


def certified_horizon(cnt, times, T):
    times = np.asarray(times, dtype=np.float64)
    return np.where(cnt >= T, times[-1], np.where(cnt > 0, times[np.clip(cnt - 1, 0, T - 1)], -1.0))


def select(loss, alpha):
    return crc_select(loss, alpha, B=1.0)
