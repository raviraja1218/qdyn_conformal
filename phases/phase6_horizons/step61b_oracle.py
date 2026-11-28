"""Step 6.1b: oracle horizons for tcal and all evaluation views. Row s=0..9 FNO-P seeds, row 10 ensemble mean."""
import json, numpy as np, pandas as pd
from horizons import p6data as P
from horizons.oracle import first_exceed_index, oracle_horizon

cfg = json.load(open("configs/phase6.json"))
EPS, EPS_E = cfg["epsilon"], cfg["epsilon_energy"]
views = [cfg["calibration_view"]] + cfg["eval_views"]
rows = []
for fam in P.FAMILIES:
    j = P.OBS.index(cfg["horizon_observable"][fam]); je = P.OBS.index("e")
    for view in views:
        pts, y = [], None
        for s in cfg["model_seeds"]:
            d = P.load_p6(fam, "fno_p", s, view); pts.append(d["point"]); y = d["y"]
        pts = np.stack(pts + [np.mean(pts, 0)])            # (11, n, T, 4)
        lab = P.load_labels_p6(fam, view); times = lab["times"]
        err = np.abs(pts[..., j] - y[None, ..., j])        # (11, n, T)
        err_e = np.abs(pts[..., je] - y[None, ..., je])
        idx = np.stack([first_exceed_index(e, EPS) for e in err])
        idx_e = np.stack([first_exceed_index(e, EPS_E) for e in err_e])
        hz = np.stack([oracle_horizon(i, times)[0] for i in idx])
        ce = np.stack([oracle_horizon(i, times)[1] for i in idx])
        np.savez(f"results/phase6/tables/oracle_{fam}_{view}.npz", fail_idx=idx, fail_idx_e=idx_e,
                 oracle_h=hz, censored=ce, ids=lab["ids"], cell=lab["cell"], times=times,
                 eps=EPS, eps_e=EPS_E, horizon_obs=cfg["horizon_observable"][fam])
        for r in range(11):
            unc = ~ce[r]
            rows.append(dict(family=fam, view=view, row=("ens_mean" if r == 10 else f"seed{r}"),
                             n=idx.shape[1], frac_fail=float(unc.mean()),
                             frac_fail_e=float((idx_e[r] < err.shape[2]).mean()),
                             median_oracle_uncensored=(float(np.median(hz[r][unc])) if unc.any() else np.nan),
                             frac_zero_horizon=float((hz[r] < 0).mean())))
df = pd.DataFrame(rows); df.to_csv("results/phase6/tables/oracle_summary.csv", index=False)
s = df[df.row.str.startswith("seed")].groupby(["family", "view"]).agg(
    n=("n", "first"), frac_fail=("frac_fail", "mean"), frac_fail_e=("frac_fail_e", "mean"),
    med_oracle=("median_oracle_uncensored", "median"), zero_h=("frac_zero_horizon", "max")).round(3)
print(s.to_string())
print("ens_mean frac_fail:"); print(df[df.row == "ens_mean"].pivot(index="view", columns="family", values="frac_fail").round(3).to_string())
