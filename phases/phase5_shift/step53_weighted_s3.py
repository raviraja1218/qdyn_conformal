"""Step 5.3: weighted conformal on S3 (Amendment 6 sections 6 and 10, K3). Covariates: param_features. Calibration: ccal.
Weights are label-free. sc_pw uses the locked pooled rule. Every row reports ESS, infinite-band share and finite-only coverage."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from uncertainty import conformal as C
from shift_audit import p5data, weighted as W

TAB = Path("results/phase5/tables")
HZ = {"tfim": 0, "lfim": 0, "xxz": 2}
ALPHAS = (0.1, 0.05)
NS = 10


def cp(k, n):
    return (0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k >= n else beta.ppf(0.975, k + 1, n - k))


rows, diag, save = [], [], {}
for fam, o in HZ.items():
    cc, lc = p5data.load_covariates(fam, "ccal"), p5data.load_labels_p5(fam, "ccal")
    cs, ls = p5data.load_covariates(fam, "S3"), p5data.load_labels_p5(fam, "S3")
    yc, y = lc["obs"].astype(np.float64)[:, :101, o], ls["obs"].astype(np.float64)[:, :101, o]
    xc, xs = W.param_features(fam, cc["params"]), W.param_features(fam, cs["params"])
    reg = np.asarray(cs["s3_region"])
    groups = {"all": np.arange(len(y))}
    for r in np.unique(reg):
        groups[f"region{r}"] = np.where(reg == r)[0]
    save[f"{fam}|cell"], save[f"{fam}|region"] = np.asarray(cs["cell"]), reg
    pr = {s: (p5data.load_p5(fam, "fno_p", s, "ccal")["point"][:, :101, o], p5data.load_p5(fam, "fno_p", s, "S3")["point"][:, :101, o])
          for s in range(NS)}
    for Cc in (0.1, 1.0, 10.0):
        for g, idx in groups.items():
            wc, wn = W.density_ratio_weights(xc, xs[idx], C=Cc)
            wc, wn = np.asarray(wc, float).ravel(), np.asarray(wn, float).ravel()
            ess = float(W.effective_sample_size(wc))
            diag.append(dict(family=fam, group=g, C=Cc, n_cal=len(wc), n_new=len(wn), ess=ess, ess_frac=ess / len(wc),
                             w_new_mean=wn.mean(), w_new_max=wn.max(), share_clipped=float((wn >= 29.99).mean())))
            for a in ALPHAS:
                acc, flag = {}, {}
                for s in range(NS):
                    yhc, yhn = pr[s]
                    rc, rn = np.abs(yc - yhc), np.abs(y[idx] - yhn[idx])
                    scs = rc.max(axis=1)
                    for wname, (a_c, a_n) in (("weighted", (wc, wn)), ("unweighted", (np.ones_like(wc), np.ones_like(wn)))):
                        for m in ("sc_sim", "sc_pw"):
                            if m == "sc_sim":
                                rad = np.broadcast_to(np.asarray(W.weighted_quantile(scs, a_c, a_n, a), float), (len(idx),))
                                ref = C.conformal_quantile(scs, a)
                                ins = rn.max(axis=1) <= rad
                                pw = np.nan
                            else:
                                rad = np.broadcast_to(np.asarray(W.weighted_quantile_pooled(rc, a_c, a_n, a), float), (len(idx),))
                                ref = C.conformal_quantile(rc, a)
                                cin = rn <= rad[:, None]
                                ins, pw = cin.all(axis=1), cin.mean()
                            if wname == "unweighted":
                                flag[m] = flag.get(m, True) and bool(np.allclose(rad, ref) or (np.isinf(ref) and np.isinf(rad).all()))
                            fin = np.isfinite(rad)
                            acc.setdefault((m, wname), []).append((ins.mean(), pw, float(np.isinf(rad).mean()),
                                                                   ins[fin].mean() if fin.any() else np.nan))
                            if g == "all" and Cc == 1.0 and a == 0.1 and m == "sc_sim":
                                save.setdefault(f"{fam}|sc_sim|{wname}", []).append(ins)
                for (m, wname), v in acc.items():
                    v = np.array(v, float)
                    n = len(idx)
                    cs_, shinf = np.nanmean(v[:, 0]), np.nanmean(v[:, 2])
                    h = 1.96 * np.sqrt((1 - a) * a / n)
                    lo, hi = cp(int(round(cs_ * n)), n)
                    inside = bool((1 - a) - h <= cs_ <= (1 - a) + h)
                    rows.append(dict(family=fam, set="S3", group=g, C=Cc, alpha=a, method=m, weighting=wname, n=n,
                                     cov_sim=cs_, cov_pw=np.nanmean(v[:, 1]), seed_sd=float(np.nanstd(v[:, 0], ddof=1)),
                                     share_inf_bands=shinf, cov_sim_finite_only=np.nanmean(v[:, 3]) if np.isfinite(v[:, 3]).any() else np.nan,
                                     cp_lo=lo, cp_hi=hi, inside_band=inside, rule_c_pass=bool(inside and shinf <= 0.05),
                                     unit_weight_matches_rank_rule=flag.get(m) if wname == "unweighted" else np.nan,
                                     ess=ess, ess_frac=ess / len(wc)))
    print(f"[weighted S3] {fam} done", flush=True)
df = pd.DataFrame(rows)
df.to_csv(TAB / "weighted_vs_unweighted_S3.csv", index=False)
pd.DataFrame(diag).to_csv(TAB / "weighted_diagnostics_S3.csv", index=False)
np.savez_compressed(TAB / "weighted_S3_traj_flags.npz", **{k: (np.array(v) if isinstance(v, list) else v) for k, v in save.items()})
pd.set_option("display.width", 220, "display.max_rows", 300)
v = df[(df.alpha == 0.1) & (df.method == "sc_sim") & (df.group == "all")]
print("SC-sim S3 (all regions), alpha=0.1: weighted vs unweighted by C")
print(v.pivot_table(index=["C", "weighting"], columns="family", values="cov_sim").round(3))
print("share infinite bands (weighted):")
print(v[v.weighting == "weighted"].pivot_table(index="C", columns="family", values="share_inf_bands").round(3))
print("finite-only coverage (weighted):")
print(v[v.weighting == "weighted"].pivot_table(index="C", columns="family", values="cov_sim_finite_only").round(3))
print("rule (c) pass (inside band and <=5% infinite):")
print(v[v.weighting == "weighted"].pivot_table(index="C", columns="family", values="rule_c_pass"))
print("pooled SC-pw, S3, all, C=1: cov_pw / share_inf")
w = df[(df.alpha == 0.1) & (df.method == "sc_pw") & (df.group == "all") & (df.C == 1.0)]
print(w.pivot_table(index="weighting", columns="family", values=["cov_pw", "share_inf_bands"]).round(3))
print("by region, SC-sim, C=1, weighted vs unweighted:")
r = df[(df.alpha == 0.1) & (df.method == "sc_sim") & (df.C == 1.0) & (df.group != "all")]
print(r.pivot_table(index=["group", "weighting"], columns="family", values="cov_sim").round(3))
print("unit-weight check (all True expected):", bool(df.unit_weight_matches_rank_rule.dropna().astype(bool).all()))
print(pd.DataFrame(diag).query("C == 1.0 and group == 'all'").round(3).to_string(index=False))
