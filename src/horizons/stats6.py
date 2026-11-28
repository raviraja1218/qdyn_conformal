"""Array-only statistics for step 6.4 (AUROC, binned cluster bootstrap, cluster mean bootstrap)."""
import numpy as np
from scipy.stats import rankdata

NB = 512


def auroc_exact(x, y):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel().astype(bool); p = int(y.sum()); n = len(y) - p
    if p == 0 or n == 0:
        return np.nan
    return float((rankdata(x)[y].sum() - p * (p + 1) / 2) / (p * n))


def binned(x, y, ci, nc, nb_target=NB):
    edges = np.unique(np.quantile(x.ravel(), np.linspace(0, 1, nb_target + 1)[1:-1]))
    b = np.searchsorted(edges, x, side="right"); nb = len(edges) + 1
    idx = ci[:, None] * nb + b
    pos = np.bincount(idx[y].ravel(), minlength=nc * nb).reshape(nc, nb).astype(float)
    neg = np.bincount(idx[~y].ravel(), minlength=nc * nb).reshape(nc, nb).astype(float)
    return pos, neg


def auc_from_counts(W, pos, neg):
    pt, nt = W @ pos, W @ neg
    P_, N_ = pt.sum(1), nt.sum(1)
    cum = np.cumsum(nt, 1) - nt
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pt * (cum + 0.5 * nt)).sum(1) / (P_ * N_)


def cluster_mean_boot(vals, ci, nc, W):
    s = np.bincount(ci, weights=vals, minlength=nc); c = np.bincount(ci, minlength=nc).astype(float)
    return (W @ s) / (W @ c)


def pval(b):
    b = np.asarray(b); b = b[~np.isnan(b)]; m = len(b)
    return float(min(1.0, 2 * min((np.sum(b <= 0) + 1) / (m + 1), (np.sum(b >= 0) + 1) / (m + 1))))


def ci95(b):
    b = np.asarray(b); b = b[~np.isnan(b)]
    return (np.nan, np.nan) if len(b) < 10 else tuple(np.quantile(b, [0.025, 0.975]))
