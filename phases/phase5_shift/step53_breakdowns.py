"""S3 coverage by margin, S4 coverage by initial-state descriptor, ID regression check (step 5.3)."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from shift_audit import descriptors as D

TAB = Path("results/phase5/tables")
FAMS = ("tfim", "lfim", "xxz")
OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
CM = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
HM = ("ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "quantile_head_sorted", "gp")
TRIV = {("tfim", "e"), ("lfim", "e"), ("xxz", "m_z"), ("xxz", "e")}
HZ = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}


def cp(k, n):
    return (0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k >= n else beta.ppf(0.975, k + 1, n - k))


def tert(x):
    edges = np.nanquantile(x, [1 / 3, 2 / 3])
    return np.digitize(x, edges), edges


rows_s3, rows_s4, diffs = [], [], []
for fam in FAMS:
    z = np.load(TAB / f"traj_flags_{fam}.npz")
    c4 = pd.read_csv("results/phase4/tables/conformal_canonical.csv")
    for m in CM:
        for a in ALPHAS:
            for o, on in enumerate(OBS):
                sub = c4[(c4.family == fam) & (c4.predictor == ("fno_q" if m.startswith("cqr") else "fno_p")) & (c4.method == m)
                         & (c4.alpha == a) & (c4.observable == on)]
                if len(sub):
                    diffs.append(abs(z[f"sim|ID|{m}|{a}"][o].mean() - sub.cov_sim.mean()))

    def add(rows, label, axis, g, desc, idx):
        n = len(idx)
        for m in CM + HM:
            for a in ALPHAS:
                sim, pw = z[f"sim|{label}|{m}|{a}"], z[f"pw|{label}|{m}|{a}"]
                for o, on in enumerate(OBS):
                    cs = sim[o, idx].mean()
                    lo, hi = cp(int(round(cs * n)), n)
                    rows.append(dict(family=fam, set=label, axis=axis, group=g, desc=desc, observable=on, method=m, alpha=a, n=n,
                                     grey=bool(n < 20), trivial=(fam, on) in TRIV, cov_sim=cs, cp_lo=lo, cp_hi=hi, cov_pw=pw[o, idx].mean()))

    n_id = len(z["meta|ID|ids"])
    add(rows_s3, "ID", "reference", "all", "ID test tau<=5", np.arange(n_id))
    add(rows_s4, "ID", "reference", "all", "ID test tau<=5", np.arange(n_id))
    reg = np.asarray(z["meta|S3|s3_region"])
    mg = D.s3_margin(fam, z["meta|S3|params"])
    add(rows_s3, "S3", "all", "all", "all S3", np.arange(len(mg)))
    for r in np.unique(reg):
        ir = np.where(reg == r)[0]
        add(rows_s3, "S3", "region", f"region{r}", f"margin {mg[ir].min():.4f} to {mg[ir].max():.4f}", ir)
        cd, _ = tert(mg[ir])
        for c in range(3):
            ig = ir[cd == c]
            add(rows_s3, "S3", "margin_tercile", f"region{r}_m{c}", f"margin {mg[ig].min():.4f} to {mg[ig].max():.4f}", ig)
    ids = z["meta|S4a|ids"]
    pol = D.s4_descriptors(fam, "S4a", ids)["polarization"]
    add(rows_s4, "S4a", "all", "all", "all S4a", np.arange(len(pol)))
    cd, _ = tert(pol)
    for c in range(3):
        ig = np.where(cd == c)[0]
        add(rows_s4, "S4a", "polarization_tercile", f"pol{c}", f"mean cos(theta) {pol[ig].min():.3f} to {pol[ig].max():.3f}", ig)
    ids = z["meta|S4b|ids"]
    wp = D.s4_descriptors(fam, "S4b", ids)["wall_pos"]
    add(rows_s4, "S4b", "all", "all", "all S4b", np.arange(len(wp)))
    cd = np.digitize(wp, [1 / 3, 2 / 3])
    for c in range(3):
        ig = np.where(cd == c)[0]
        add(rows_s4, "S4b", "wall_position", f"wall{c}", f"wall position {wp[ig].min():.3f} to {wp[ig].max():.3f}" if len(ig) else "empty", ig) if len(ig) else None

print("ID regression: ID flags vs Phase 4 canonical cov_sim, max abs diff over", len(diffs), "cells:", f"{np.max(diffs):.2e}")
s3, s4 = pd.DataFrame(rows_s3), pd.DataFrame(rows_s4)
s3.to_csv(TAB / "s3_by_margin.csv", index=False)
s4.to_csv(TAB / "s4_by_kind.csv", index=False)
pd.set_option("display.width", 220, "display.max_rows", 300)
for name, df in (("S3", s3), ("S4", s4)):
    h = df[(df.alpha == 0.1) & df.apply(lambda r: r.observable == HZ[r.family], axis=1)]
    print(f"\n{name}: SC-sim simultaneous coverage, horizon observable, alpha=0.1 (nominal 0.90)")
    print(h[h.method == "sc_sim"].pivot_table(index=["set", "group"], columns="family", values="cov_sim").round(3))
    print("n per group:"); print(h[h.method == "sc_sim"].pivot_table(index=["set", "group"], columns="family", values="n").round(0))
    print(f"{name}: SC-pw and ensemble pointwise coverage")
    print(h[h.method.isin(["sc_pw", "ensemble"])].pivot_table(index=["set", "group", "method"], columns="family", values="cov_pw").round(3))
