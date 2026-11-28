"""Bins, grouped coverage and the cluster bootstrap over Hamiltonian cells (design items P9, P10, P12)."""
import numpy as np


def phase_bin(family, params):
    """Amendment 5 section 5 bins: TFIM |hx-1|, XXZ |delta-1| (edges 0.1, 0.25), LFIM by hx (edges 0.35, 0.5).
    params = J, hx, hz, delta."""
    p = np.asarray(params, dtype=np.float64)
    hx, de = p[:, 1], p[:, 3]
    if family == "tfim":
        d, edges = np.abs(hx - 1.0), [0.1, 0.25]
    elif family == "xxz":
        d, edges = np.abs(de - 1.0), [0.1, 0.25]
    elif family == "lfim":
        d, edges = hx, [0.35, 0.5]
    else:
        raise ValueError(family)
    if not np.isfinite(d).all():
        raise ValueError(f"{family}: phase-bin variable not finite")
    return np.digitize(d, edges)


def coverage_by_group(values, groups, n_groups):
    """values (n,) per-trajectory coverage (0/1 or fraction); returns (mean per group, count per group)."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    cov = np.full(n_groups, np.nan)
    cnt = np.zeros(n_groups, dtype=np.int64)
    for i in range(n_groups):
        m = g == i
        cnt[i] = int(m.sum())
        if cnt[i]:
            cov[i] = v[m].mean()
    return cov, cnt


def coverage_by_time_bin(inside, tbins, n_bins):
    """inside (n, T) bool; tbins (T,) bin index per time point; mean over trajectories and times per bin."""
    inside = np.asarray(inside, dtype=np.float64)
    tb = np.asarray(tbins)
    return np.array([inside[:, tb == b].mean() if (tb == b).any() else np.nan for b in range(n_bins)])


def cell_bootstrap(cells, num, den, stat, n_boot=2000, seed=20261126):
    """Cluster bootstrap over Hamiltonian cells.
    num, den (n, q): per-trajectory numerators and denominators of q ratios; stat maps ratios (B, q) -> (B,).
    p-values use the (1 + count) / (B + 1) convention of Phase 4 (two-sided = 2 x the smaller tail)."""
    cells = np.asarray(cells).astype(str)
    uniq, inv = np.unique(cells, return_inverse=True)
    nc = uniq.size
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    if num.ndim == 1:
        num, den = num[:, None], den[:, None]
    S = np.zeros((nc, num.shape[1]))
    D = np.zeros_like(S)
    np.add.at(S, inv, num)
    np.add.at(D, inv, den)
    est = float(np.asarray(stat((S.sum(0) / D.sum(0))[None, :]))[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, size=(n_boot, nc))
    b = np.asarray(stat(S[idx].sum(1) / D[idx].sum(1)), dtype=np.float64)
    le = (1 + np.sum(b <= 0)) / (n_boot + 1)
    ge = (1 + np.sum(b >= 0)) / (n_boot + 1)
    return {"estimate": est, "ci_lo": float(np.percentile(b, 2.5)), "ci_hi": float(np.percentile(b, 97.5)),
            "p_two": float(min(1.0, 2 * min(le, ge))), "p_less": float(ge), "p_greater": float(le),
            "n_cells": int(nc), "boot": b}


def holm(pvals):
    """Holm step-down adjusted p-values, in the input order."""
    p = np.asarray(pvals, dtype=np.float64)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj
