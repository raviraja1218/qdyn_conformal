import numpy as np, pandas as pd, json
from qmodels.p3common import *
EP = 300; ENC = json.load(open("results/phase3/tables/design_encoding.json"))["enc"]
def experiment(fam, tr, va, use_N, ntr=None, nva=None, grid_tr=101, label_len=101, grid_ev=101, sl=(0, 101)):
    ti = np.arange(len(tr["N"])) if ntr is None else np.where(np.isin(tr["N"], ntr))[0]
    vi = np.arange(len(va["N"])) if nva is None else np.where(np.isin(va["N"], nva))[0]
    trs, vas = take(tr, ti), take(va, vi); st = make_stats(trs, use_N, ENC)
    X = cond_std(trs, st); Y = (trs["Y"][:, :label_len] / st["scale"]).astype(np.float32)
    seed = seed_for(fam, 98, 90); m = build("fno", X.shape[1] + 1, seed, w=32, m=12, layers=4)
    fit(m, X, Y, np.arange(grid_tr) * 0.05, label_len, EP, seed)
    p = predict(m, cond_std(vas, st), np.arange(grid_ev) * 0.05) * st["scale"]
    return float(np.nanmean(pooled_rel(p[:, sl[0]:sl[1]], vas["Y"][:, sl[0]:sl[1]])))
rows = []
for fam in FAMS:
    tr, va = load_open(fam, "train"), load_open(fam, "val")
    for uN in (True, False):
        rows.append(dict(family=fam, test="size_inner", option=f"useN={uN}", err=experiment(fam, tr, va, uN, ntr=[8, 10], nva=[12])))
        rows.append(dict(family=fam, test="id_val", option=f"useN={uN}", err=experiment(fam, tr, va, uN)))
    rows.append(dict(family=fam, test="time_inner", option="A_fullgrid_mask", err=experiment(fam, tr, va, True, grid_tr=101, label_len=71, grid_ev=101, sl=(71, 101))))
    rows.append(dict(family=fam, test="time_inner", option="B_train_short_grid", err=experiment(fam, tr, va, True, grid_tr=71, label_len=71, grid_ev=101, sl=(71, 101))))
    print(fam, "done", flush=True)
df = pd.DataFrame(rows); df.to_csv("results/phase3/tables/design_inner_shift.csv", index=False)
g = df.groupby(["test", "option"]).err.mean().unstack(0); print(g.to_string())
sz, idv = g["size_inner"].dropna(), g["id_val"].dropna()
best = sz.idxmin(); other = [o for o in sz.index if o != best][0]
useN = (best == "useN=True") if idv[best] <= 1.10 * idv.min() else (other == "useN=True")
tim = g["time_inner"].dropna(); scheme = "A" if tim["A_fullgrid_mask"] <= tim["B_train_short_grid"] else "B"
json.dump(dict(use_N=bool(useN), time_scheme=scheme), open("results/phase3/tables/design_choice.json", "w"))
print("F3 use_N =", useN, "| F4 time scheme =", scheme)
