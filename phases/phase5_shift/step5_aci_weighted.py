"""Step 5.2, second part: ACI along time on S1 and weighted conformal on S2 (Amendment 6 sections 6 and 7).
ACI uses earlier-time labels (oracle feedback): it is NOT a label-free method. Weighted bands are an extrapolation
because the N supports are disjoint; ESS, infinite-band share and finite-only coverage are reported with every row."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from shift_audit import aci as ACI, p5data, weighted as W

TAB = Path("results/phase5/tables")
HZ = {"tfim": 0, "lfim": 0, "xxz": 2}
NS = 10
FAMS = ("tfim", "lfim", "xxz")
ALPHAS = (0.1, 0.05)


def cp(k, n):
    return (0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k >= n else beta.ppf(0.975, k + 1, n - k))


def unpack(res):
    if isinstance(res, dict):
        return res["alpha_path"], res["radius"], res["covered"]
    return res[0], res[1], res[2]


def run_aci():
    rows = []
    for fam in FAMS:
        o = HZ[fam]
        y = p5data.load_labels_p5(fam, "test")["obs"].astype(np.float64)[:, 101:201, o]
        lc = p5data.load_labels_p5(fam, "ccal")["obs"].astype(np.float64)[:, :101, o]
        for s in range(NS):
            yh = p5data.load_p5(fam, "fno_p", s, "test")["point"][:, 101:201, o]
            yhc = p5data.load_p5(fam, "fno_p", s, "ccal")["point"][:, :101, o]
            cal = np.abs(lc - yhc)[:, 100]
            for a in ALPHAS:
                r0 = ACI._radius(np.sort(cal), a)
                st = np.abs(y - yh) <= r0
                for g in (0.05, 0.01, 0.1):
                    for mode in ("cross", "traj"):
                        _, rad, cov = unpack(ACI.aci_run(y, yh, cal, a, g, mode))
                        cov, rad = np.asarray(cov, dtype=float), np.asarray(rad, dtype=float)
                        ct = cov.mean(axis=0) if cov.ndim == 2 else cov
                        gap = (np.abs(1 - cov.mean(axis=1) - a).max() if (mode == "traj" and cov.ndim == 2)
                               else abs(1 - ct.mean() - a))
                        fin = rad[np.isfinite(rad)]
                        bnd = ACI.aci_bound(a, g, 100)
                        rows.append(dict(family=fam, seed=s, alpha=a, gamma=g, mode=mode, uses_labels=True,
                                         cov_aci=ct.mean(), cov_static=st.mean(), cov_aci_by_fifth=";".join(f"{v:.3f}" for v in np.array_split(ct, 5) and [x.mean() for x in np.array_split(ct, 5)]),
                                         cov_static_by_fifth=";".join(f"{x.mean():.3f}" for x in np.array_split(st.mean(axis=0), 5)),
                                         share_inf=float(np.isinf(rad).mean()), mean_radius_finite=float(fin.mean()) if fin.size else np.nan,
                                         static_radius=float(r0), bound=bnd, gap=float(gap), bound_ok=bool(gap <= bnd + 1e-12)))
        print(f"[aci] {fam} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "aci_results.csv", index=False)
    s = df.groupby(["family", "alpha", "gamma", "mode"]).agg(cov_aci=("cov_aci", "mean"), cov_static=("cov_static", "mean"),
                                                             share_inf=("share_inf", "mean"), gap=("gap", "max"), bound=("bound", "first"),
                                                             bound_ok=("bound_ok", "all")).round(3)
    print(s.loc[(slice(None), 0.1), :].to_string())


def rank_radius(sc, a):
    n = len(sc)
    k = int(np.ceil((n + 1) * (1 - a) - 1e-9))
    return np.inf if k > n else np.sort(sc)[k - 1]


def run_weighted():
    rows, diag = [], []
    for fam in FAMS:
        o = HZ[fam]
        lc = p5data.load_labels_p5(fam, "ccal")
        Nc, yc = np.asarray(lc["N"]), lc["obs"].astype(np.float64)[:, :101, o]
        for set_name in ("S2", "S2N18"):
            lab = p5data.load_labels_p5(fam, set_name)
            N, y = np.asarray(lab["N"]), lab["obs"].astype(np.float64)[:, :101, o]
            groups = {"all": np.arange(len(N))} if set_name == "S2N18" else {
                "all": np.arange(len(N)), "N14": np.where(N == 14)[0], "N16": np.where(N == 16)[0]}
            pred = {s: (p5data.load_p5(fam, "fno_p", s, "ccal")["point"][:, :101, o],
                        p5data.load_p5(fam, set_name and "fno_p", s, set_name)["point"][:, :101, o]) for s in range(NS)}
            for C in (0.1, 1.0, 10.0):
                for g, idx in groups.items():
                    wc, wn = W.density_ratio_weights(W.size_features(Nc), W.size_features(N[idx]), C=C)
                    wc, wn = np.asarray(wc, float).ravel(), np.asarray(wn, float).ravel()
                    ess = float(W.effective_sample_size(wc))
                    diag.append(dict(family=fam, set=set_name, group=g, C=C, n_cal=len(wc), n_new=len(wn), ess=ess,
                                     ess_frac=ess / len(wc), w_new_mean=wn.mean(), w_new_max=wn.max(), share_clipped=float((wn >= 29.99).mean())))
                    ones_c, ones_n = np.ones_like(wc), np.ones_like(wn)
                    for a in ALPHAS:
                        acc = {}
                        for s in range(NS):
                            yhc, yhn = pred[s]
                            rc, rn = np.abs(yc - yhc), np.abs(y[idx] - yhn[idx])
                            scs = rc.max(axis=1)
                            for wname, (a_c, a_n) in (("weighted", (wc, wn)), ("unweighted", (ones_c, ones_n))):
                                rad = np.broadcast_to(np.asarray(W.weighted_quantile(scs, a_c, a_n, a), float), (len(idx),))
                                if wname == "unweighted":
                                    assert np.allclose(rad, rank_radius(scs, a), equal_nan=True) or np.all(np.isinf(rad)), "unit-weight rule mismatch"
                                ins = rn.max(axis=1) <= rad
                                fin = np.isfinite(rad)
                                acc.setdefault(("sc_sim", wname), []).append(
                                    (ins.mean(), np.nan, float(np.isinf(rad).mean()), ins[fin].mean() if fin.any() else np.nan))
                                radt = np.stack([np.broadcast_to(np.asarray(W.weighted_quantile(rc[:, t], a_c, a_n, a), float), (len(idx),))
                                                 for t in range(rc.shape[1])], axis=1)
                                cin = rn <= radt
                                acc.setdefault(("sc_pw", wname), []).append(
                                    ((rn.max(axis=1) <= radt.max(axis=1)).mean() if False else cin.all(axis=1).mean(), cin.mean(),
                                     float(np.isinf(radt).all(axis=1).mean()), cin[np.isfinite(radt).all(axis=1)].all(axis=1).mean() if np.isfinite(radt).all(axis=1).any() else np.nan))
                        for (m, wname), v in acc.items():
                            v = np.array(v, float)
                            n = len(idx)
                            k = int(round(np.nanmean(v[:, 0]) * n))
                            lo, hi = cp(k, n)
                            rows.append(dict(family=fam, set=set_name, group=g, C=C, alpha=a, method=m, weighting=wname, n=n,
                                             cov_sim=np.nanmean(v[:, 0]), cov_pw=np.nanmean(v[:, 1]) if m == "sc_pw" else np.nan,
                                             seed_sd=float(np.nanstd(v[:, 0], ddof=1)), share_inf_bands=np.nanmean(v[:, 2]),
                                             cov_sim_finite_only=np.nanmean(v[:, 3]), cp_lo=lo, cp_hi=hi, ess=ess, ess_frac=ess / len(wc)))
        print(f"[weighted] {fam} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "weighted_vs_unweighted_S2.csv", index=False)
    pd.DataFrame(diag).to_csv(TAB / "weighted_diagnostics_S2.csv", index=False)
    pd.set_option("display.width", 220, "display.max_rows", 400)
    v = df[(df.alpha == 0.1) & (df.method == "sc_sim") & (df.C == 1.0)]
    print(v.pivot_table(index=["set", "group", "weighting"], columns="family", values="cov_sim").round(3))
    print("share infinite bands (C=1, weighted):")
    print(v[v.weighting == "weighted"].pivot_table(index=["set", "group"], columns="family", values="share_inf_bands").round(3))
    print(pd.DataFrame(diag).query("C == 1.0").round(3).to_string(index=False))


if __name__ == "__main__":
    run_aci()
    run_weighted()
