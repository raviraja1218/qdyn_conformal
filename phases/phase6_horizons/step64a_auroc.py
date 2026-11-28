"""Step 6.4a: pointwise exceedance store, AUROC (exact point + binned cluster bootstrap), K4."""
import json, numpy as np, pandas as pd
from scipy.stats import rankdata
from horizons import p6data as P

cfg = json.load(open("configs/phase6.json")); TB = "results/phase6/tables/"
EPS, B, SEED = cfg["epsilon"], cfg["bootstrap"]["resamples"], cfg["bootstrap"]["seed"]
VIEWS, FAMS, NB = cfg["eval_views"], list(P.FAMILIES), 512
SIGS = ["spread", "halfwidth", "drift"]
cnts = pd.read_csv(TB + "tcal_failing_counts.csv")
status = {f: ("validated" if cnts[(cnts.family == f) & (cnts.obs == cfg["horizon_observable"][f]) & (cnts.role == "primary")].meets_min_rule.all() else "exploratory") for f in FAMS}
VALID = [f for f in FAMS if status[f] == "validated"]
print("status", status)


def auroc_exact(x, y):
    x, y = x.ravel(), y.ravel(); p = int(y.sum()); n = len(y) - p
    if p == 0 or n == 0: return np.nan
    return float((rankdata(x)[y].sum() - p * (p + 1) / 2) / (p * n))


def binned(x, y, ci, nc):
    edges = np.unique(np.quantile(x.ravel(), np.linspace(0, 1, NB + 1)[1:-1]))
    b = np.searchsorted(edges, x, side="right"); nb = len(edges) + 1
    idx = (ci[:, None] * nb + b)
    pos = np.bincount(idx[y].ravel(), minlength=nc * nb).reshape(nc, nb).astype(float)
    neg = np.bincount(idx[~y].ravel(), minlength=nc * nb).reshape(nc, nb).astype(float)
    return pos, neg


def auc_from_counts(W, pos, neg):
    pt, nt = W @ pos, W @ neg
    P_, N_ = pt.sum(1), nt.sum(1)
    cum = np.cumsum(nt, 1) - nt
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pt * (cum + 0.5 * nt)).sum(1) / (P_ * N_)


# 1. pointwise exceedance store
for fam in FAMS:
    j = P.OBS.index(cfg["horizon_observable"][fam])
    for view in VIEWS:
        pts = np.stack([P.load_p6(fam, "fno_p", s, view)["point"] for s in cfg["model_seeds"]])
        y = P.load_labels_p6(fam, view)["obs"]
        pts = np.concatenate([pts, pts.mean(0, keepdims=True)], 0)
        np.savez(TB + f"exceed_{fam}_{view}.npz", ex=np.abs(pts[..., j] - y[None, ..., j]) > EPS)
print("exceedance store written")

rows, boot, pt, maxdiff = [], {}, {}, 0.0
for fi, fam in enumerate(FAMS):
    for vi, view in enumerate(VIEWS):
        s = np.load(TB + f"signals_{fam}_{view}.npz"); ex = np.load(TB + f"exceed_{fam}_{view}.npz")["ex"]
        lo = 101 if view == "S1" else 0
        cell = s["cell"].astype(str); uc, ci = np.unique(cell, return_inverse=True); nc = len(uc)
        n, T = ex.shape[1], ex.shape[2]
        rng = np.random.default_rng(SEED + 1000 * fi + vi)
        W = rng.multinomial(nc, np.full(nc, 1 / nc), size=B).astype(float)
        for sg in SIGS:
            pe, bs = [], []
            for r in range(11):
                x = {"spread": s["spread"], "drift": s["drift"][r],
                     "halfwidth": np.broadcast_to(s["halfwidth_q"][r][None, :], (n, T))}[sg][:, lo:]
                y = ex[r][:, lo:]
                pe.append(auroc_exact(x, y))
                if r < 10:
                    pos, neg = binned(x, y, ci, nc)
                    bs.append(auc_from_counts(W, pos, neg))
                    pp = auc_from_counts(np.ones((1, nc)), pos, neg)[0]
                    if not np.isnan(pe[-1]): maxdiff = max(maxdiff, abs(pp - pe[-1]))
            bsm = np.nanmean(np.stack(bs), 0) if not np.all(np.isnan(np.stack(bs))) else np.full(B, np.nan)
            boot[(fam, view, sg)] = bsm; pt[(fam, view, sg)] = float(np.nanmean(pe[:10])) if not np.all(np.isnan(pe[:10])) else np.nan
            ok = ~np.isnan(bsm)
            lo_, hi_ = (np.quantile(bsm[ok], [.025, .975]) if ok.sum() > 10 else (np.nan, np.nan))
            rows.append(dict(family=fam, status=status[fam], view=view, signal=sg, prereg=True, auroc=pt[(fam, view, sg)],
                             seed_min=float(np.nanmin(pe[:10])) if not np.all(np.isnan(pe[:10])) else np.nan,
                             seed_max=float(np.nanmax(pe[:10])) if not np.all(np.isnan(pe[:10])) else np.nan,
                             ens_mean_row=pe[10], ci_lo=lo_, ci_hi=hi_, boot_valid_frac=float(ok.mean()),
                             informative=bool(lo_ > 0.5 or hi_ < 0.5) if ok.sum() > 10 else False,
                             pos_rate=float(ex[:10, :, lo:].mean()), n_pairs=int(n * (T - lo)), n_cells=nc))
    print("done", fam, flush=True)

au = pd.DataFrame(rows); au.to_csv(TB + "auroc.csv", index=False)


def pval(b):
    b = b[~np.isnan(b)]; m = len(b)
    return float(min(1.0, 2 * min((np.sum(b <= 0) + 1) / (m + 1), (np.sum(b >= 0) + 1) / (m + 1))))


k4 = []
for view in VIEWS:
    per = {}
    for fam in FAMS:
        d = boot[(fam, view, "drift")] - boot[(fam, view, "spread")]
        per[fam] = (pt[(fam, view, "drift")] - pt[(fam, view, "spread")], d)
        ok = ~np.isnan(d); lo_, hi_ = np.quantile(d[ok], [.025, .975]) if ok.sum() > 10 else (np.nan, np.nan)
        k4.append(dict(scope=fam, status=status[fam], view=view, k4=per[fam][0], ci_lo=lo_, ci_hi=hi_, p_raw=pval(d), valid_frac=float(ok.mean())))
    for name, fs in (("pooled_validated", VALID), ("pooled_all3", FAMS)):
        d = np.nanmean(np.stack([per[f][1] for f in fs]), 0); est = float(np.nanmean([per[f][0] for f in fs]))
        ok = ~np.isnan(d); lo_, hi_ = np.quantile(d[ok], [.025, .975])
        k4.append(dict(scope=name, status="validated" if name == "pooled_validated" else "mixed", view=view, k4=est, ci_lo=lo_, ci_hi=hi_, p_raw=pval(d), valid_frac=float(ok.mean())))
k4 = pd.DataFrame(k4); k4.to_csv(TB + "k4_auroc.csv", index=False)

pd.set_option("display.width", 230)
print(f"\nmax |binned - exact| AUROC point difference: {maxdiff:.5f}")
print("\n=== AUROC (seed mean) ===")
print(au.pivot_table(index=["family", "signal"], columns="view", values="auroc").round(3)[VIEWS].to_string())
print("\n=== informative (95% CI excludes 0.5) ===")
print(au.pivot_table(index=["family", "signal"], columns="view", values="informative").astype(int)[VIEWS].to_string())
print("\n=== K4 = AUROC(drift) - AUROC(spread) ===")
print(k4.round(4).to_string(index=False))
