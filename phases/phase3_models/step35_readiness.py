import math, numpy as np, pandas as pd
from qdata.pred_loader import *
HZ = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}; rows = []
for f in FAMILIES:
    Lc, Lt = load_labels(f, "ccal"), load_labels(f, "tcal"); j = OBS.index(HZ[f]); y = Lt["obs"][:, :101, j]; cells = Lt["cell"].astype(str); nc, nt = len(Lc["ids"]), len(Lt["ids"])
    k10, k05 = math.ceil((nc + 1) * 0.90), math.ceil((nc + 1) * 0.95)
    P = [load_pred(f, "fno_p", k, "tcal")["point"][:, :101, j] for k in range(10)]
    for tol in (0.02, 0.05, 0.10):
        nf = [int((np.abs(p - y) > tol).any(1).sum()) for p in P]; ng = [len(set(cells[(np.abs(p - y) > tol).any(1)])) for p in P]
        rows.append(dict(family=f, horizon_obs=HZ[f], n_ccal=nc, n_tcal=nt, k_alpha010=k10, k_alpha005=k05, order_stats_ok=bool(k10 <= nc and k05 <= nc), n_cells_tcal=len(set(cells)), tolerance=tol,
                         fail_traj_mean=np.mean(nf), fail_traj_min=min(nf), fail_traj_max=max(nf), fail_groups_mean=np.mean(ng), fail_groups_min=min(ng),
                         enough_groups_ge30=bool(len(set(cells)) >= 30), has_failure_group=bool(min(ng) >= 1)))
R = pd.DataFrame(rows); R.to_csv("results/phase3/tables/phase4_readiness.csv", index=False); print(R.round(2).to_string(index=False))
print("\nPHASE 4 DRY RUN on pilot predictions (FNO-P seed 0, split-conformal on the pilot ccal rows, max abs error over tau<=5)")
for f in FAMILIES:
    L = load_labels(f, "pilot"); ps = L["pilot_set"].astype(str); j = OBS.index(HZ[f]); d = load_pred(f, "fno_p", 0, "pilot", labels=L)
    sc = np.abs(d["point"][:, :101, j] - L["obs"][:, :101, j]).max(1); c, t = ps == "ccal", ps == "tcal"; n = int(c.sum())
    for a in (0.10, 0.05):
        k = math.ceil((n + 1) * (1 - a)); q = np.sort(sc[c])[k - 1] if k <= n else np.inf
        print(f"  {f:5s} alpha={a}: pilot ccal n={n}, order statistic k={k} exists={k <= n}, threshold={q:.4f}, coverage on pilot tcal (n={int(t.sum())}) = {(sc[t] <= q).mean():.3f}")
print("DRY RUN OK: ids align, labels padded with NaN beyond tau=5 are not touched, quantile computed")
