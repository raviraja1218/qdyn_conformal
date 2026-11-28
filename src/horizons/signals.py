"""Label-free trust signals (Amendment 1 section 6, Amendment 7 section 3). Arrays in, arrays out.
points: (S, n, T, 4) point predictions of the S FNO-P seeds. Row S of every (S+1, ...) output is the ensemble mean."""
import numpy as np

OBS = ("m_z", "m_x", "c_zz", "e")


def running_max(s):
    return np.maximum.accumulate(s, axis=-1)


def with_ensemble_row(points):
    return np.concatenate([points, points.mean(0, keepdims=True)], 0)


def ensemble_spread(points, j):
    """(a) std over seeds of the horizon observable j, (n, T). Shared by all surrogate rows."""
    return points[..., j].std(axis=0, ddof=1)


def energy_drift(points, e0):
    """(c) |e_hat(t) - e0| of each surrogate row, (S+1, n, T). e0 (n,) is the initial-state energy density."""
    pe = with_ensemble_row(points)[..., OBS.index("e")]
    return np.abs(pe - np.asarray(e0)[None, :, None])


def halfwidth(q_rows, n):
    """(b) time-varying Mondrian half-width, q_rows (S+1, T) -> (S+1, n, T). Identical for every trajectory."""
    q = np.asarray(q_rows, dtype=np.float64)
    return np.broadcast_to(q[:, None, :], (q.shape[0], n, q.shape[1])).copy()


def build_signals(points, e0, q_rows, j):
    n = points.shape[1]
    return {"spread": ensemble_spread(points, j), "drift": energy_drift(points, e0), "halfwidth": halfwidth(q_rows, n)}
