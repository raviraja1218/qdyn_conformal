import sys, json, numpy as np, pandas as pd, torch
from qmodels.p3fno import *
torch.set_num_threads(2); fam = sys.argv[1]; EP = 200
cfg = json.load(open(f"results/phase3/tables/tuned_{fam}.json"))["fno"]; w, m = cfg["w"], cfg["m"]
tr, va = load_open(fam, "train"), load_open(fam, "val"); st = make_stats(tr, True, "chain"); rows = []
for i, p in enumerate((0.05, 0.1, 0.2)):
    _, r = train_variant(fam, "fno_d", w, m, p, EP, 91 + i, tr, va, st)
    rows.append(dict(family=fam, p=p, w=w, m=m, val_mc=r["val_mean"], val_det=r["extra"]["val_det"], params=r["params"], minutes=r["minutes"],
                     **{f"val_{o}": r["val_obs"][j] for j, o in enumerate(OBS)})); print(rows[-1], flush=True)
best = min(rows, key=lambda r: r["val_mc"]); pd.DataFrame(rows).to_csv(f"results/phase3/tables/dropout_{fam}.csv", index=False)
json.dump(dict(p=best["p"], val_mc=best["val_mc"], w=w, m=m, epochs=EP), open(f"results/phase3/tables/dropout_{fam}.json", "w"), indent=1)
print("DROPOUT", fam, "chosen p =", best["p"], f"val {best['val_mc']:.4f}")
