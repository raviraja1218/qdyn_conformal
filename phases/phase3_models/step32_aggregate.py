import json, numpy as np, pandas as pd
from qmodels.p3common import FAMS, OBS
T = "results/phase3/tables/"; rows, par, ok = [], [], []
for _, r in pd.read_csv(T + "floors_persistence_val.csv").iterrows():
    rows.append(dict(family=r.family, model="persistence", observable=r.observable, mean=r.persistence_relerr, sd=np.nan, n=1, trivial=r.trivial))
for fam in FAMS:
    for name, f in (("deeponet", f"don_final_{fam}.csv"), ("gp", f"gp_final_{fam}.csv")):
        d = pd.read_csv(T + f); ok.append((f"{name} {fam}: 10 seeds, finite", len(d) == 10 and np.isfinite(d.val_mean).all()))
        for o in OBS: rows.append(dict(family=fam, model=name, observable=o, mean=d[f"val_{o}"].mean(), sd=d[f"val_{o}"].std(ddof=1), n=len(d), trivial=None))
    t = pd.read_csv(T + f"tuning_{fam}.csv"); tj = json.load(open(T + f"tuned_{fam}.json")); lc = pd.read_csv(T + f"gp_learning_curve_{fam}.csv")
    for cls, g in t.groupby("cls"): par.append(dict(family=fam, cls=cls, trials=len(g), epochs_per_trial=200, minutes=g.minutes.sum(), best_cfg=g.sort_values("val_mean").iloc[0].cfg, best_val=g.val_mean.min()))
    par.append(dict(family=fam, cls="gp", trials=len(lc), epochs_per_trial=np.nan, minutes=lc.minutes.sum(), best_cfg=str(lc.sort_values("val_mean").iloc[0][["kernel", "M"]].to_dict()), best_val=lc.val_mean.min()))
    ok.append((f"{fam}: DeepONet params within 25% of FNO", 0.75 <= tj["param_ratio_don_over_fno"] <= 1.25))
    ok.append((f"{fam}: equal trials per class (FNO 6, DeepONet 6)", (t.groupby("cls").size() == 6).all()))
pd.DataFrame(rows).to_csv(T + "baseline_accuracy_val.csv", index=False); pd.DataFrame(par).to_csv(T + "tuning_budget_parity.csv", index=False)
b = pd.DataFrame(rows); print(b.pivot_table(index=["family", "observable"], columns="model", values="mean").round(4).to_string())
print(pd.DataFrame(par)[["family", "cls", "trials", "minutes", "best_cfg", "best_val"]].to_string())
for k, v in ok: print("PASS" if v else "FAIL", k)
print("STEP 3.2 TARGETS:", "PASS" if all(v for _, v in ok) else "CHECK FAILURES ABOVE")
