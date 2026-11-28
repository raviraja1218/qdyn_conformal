"""Step 6.2: build the three preregistered label-free signals for tcal and all evaluation views."""
import json, numpy as np, pandas as pd
from horizons import p6data as P, p6params as PP, signals as S

cfg = json.load(open("configs/phase6.json"))
views = [cfg["calibration_view"]] + cfg["eval_views"]
rows = []
for fam in P.FAMILIES:
    j = P.OBS.index(cfg["horizon_observable"][fam])
    for view in views:
        pts = np.stack([P.load_p6(fam, "fno_p", s, view)["point"] for s in cfg["model_seeds"]])
        lab = P.load_labels_p6(fam, view); T = pts.shape[2]
        q = PP.load_halfwidth(fam, j, T)
        sig = S.build_signals(pts, P.e0_known(lab), q, j)
        np.savez(f"results/phase6/tables/signals_{fam}_{view}.npz", spread=sig["spread"], drift=sig["drift"],
                 halfwidth_q=q, ids=lab["ids"], cell=lab["cell"], times=lab["times"],
                 horizon_obs=cfg["horizon_observable"][fam])
        k = min(T, 101) - 1
        rows.append(dict(family=fam, view=view, n=pts.shape[1], T=T,
                         spread_max_tau5=float(S.running_max(sig["spread"])[:, k].mean()),
                         drift_max_tau5=float(S.running_max(sig["drift"][:10])[..., k].mean()),
                         halfwidth_tau5=float(q[:10, k].mean()),
                         distinct_q=int(max(len(np.unique(r[:101])) for r in q))))
df = pd.DataFrame(rows); df.to_csv("results/phase6/tables/signals_summary.csv", index=False)
print(df.round(4).to_string(index=False))
