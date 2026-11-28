"""Step 5.2 addendum 01: ACI on SC-pw with the locked pooled (trajectory, time) calibration scores."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty import conformal as C
from shift_audit import aci as ACI, apply as A, p5data

TAB = Path("results/phase5/tables")
HZ = {"tfim": 0, "lfim": 0, "xxz": 2}
ALPHAS = (0.1, 0.05)
rows, chk = [], []
for fam in HZ:
    o = HZ[fam]
    z = np.load(TAB / f"shift_runs_{fam}_step52.npz")["conf|S1|all|s1"]
    y = p5data.load_labels_p5(fam, "test")["obs"].astype(np.float64)[:, 101:201, o]
    lc = p5data.load_labels_p5(fam, "ccal")["obs"].astype(np.float64)[:, :101, o]
    stores = {a: A.load_store(fam, "sc_pw", a) for a in ALPHAS}
    for s in range(10):
        yh = p5data.load_p5(fam, "fno_p", s, "test")["point"][:, 101:201, o]
        yhc = p5data.load_p5(fam, "fno_p", s, "ccal")["point"][:, :101, o]
        cal = np.abs(lc - yhc)
        for ai, a in enumerate(ALPHAS):
            r0 = C.conformal_quantile(cal, a)
            qs = float(np.asarray(A.slice_params(stores[a], 0, s, o, 201)["q"]).ravel()[100])
            st = np.abs(y - yh) <= r0
            chk.append((fam, a, s, abs(r0 - qs), abs(st.mean() - z[o, 0, ai, s, 0, 0])))
            for g in (0.05, 0.01, 0.1):
                for mode in ("cross", "traj"):
                    res = ACI.aci_run(y, yh, cal, a, g, mode)
                    cov, rad = res["covered"].astype(float), res["radius"]
                    ct = cov.mean(axis=0)
                    gap = np.abs(1 - cov.mean(axis=1) - a).max() if mode == "traj" else abs(1 - ct.mean() - a)
                    fin = rad[np.isfinite(rad)]
                    bnd = float(ACI.aci_bound(a, g, 100))
                    rows.append(dict(family=fam, seed=s, alpha=a, gamma=g, mode=mode, uses_labels=True, score_set="pooled_ccal",
                                     cov_aci=ct.mean(), cov_static=st.mean(),
                                     cov_aci_by_fifth=";".join(f"{x.mean():.3f}" for x in np.array_split(ct, 5)),
                                     cov_static_by_fifth=";".join(f"{x.mean():.3f}" for x in np.array_split(st.mean(axis=0), 5)),
                                     share_inf=float(np.isinf(rad).mean()), mean_radius_finite=float(fin.mean()) if fin.size else np.nan,
                                     static_radius=float(r0), bound=bnd, gap=float(gap), bound_ok=bool(gap <= bnd + 1e-12)))
    print(f"[aci pooled] {fam} done", flush=True)
c = pd.DataFrame(chk, columns=["family", "alpha", "seed", "abs_diff_radius_vs_stored_q", "abs_diff_cov_vs_summary_canonical"])
print("CHECK pooled ccal radius vs stored q[tau=5]: max", c.abs_diff_radius_vs_stored_q.max(),
      "| static coverage vs summary canonical cov_pw: max", c.abs_diff_cov_vs_summary_canonical.max())
df = pd.DataFrame(rows)
df.to_csv(TAB / "aci_results_pooled.csv", index=False)
s = df[df.alpha == 0.1].groupby(["family", "gamma", "mode"]).agg(
    cov_aci=("cov_aci", "mean"), cov_static=("cov_static", "mean"), share_inf=("share_inf", "mean"),
    radius_fin=("mean_radius_finite", "mean"), static_r=("static_radius", "mean"), gap=("gap", "max"),
    bound=("bound", "first"), ok=("bound_ok", "all")).round(4)
print(s.to_string())
