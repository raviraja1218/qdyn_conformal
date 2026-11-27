import sys, json, os, numpy as np, pandas as pd, torch
from qmodels.p3baselines import *
torch.set_num_threads(2)
fam = sys.argv[1]; EP = 600
cfg = {k: v for k, v in json.load(open(f"results/phase3/tables/tuned_{fam}.json"))["don"].items() if k in ("depth", "width", "K")}
tr, va = load_open(fam, "train"), load_open(fam, "val"); st = make_stats(tr, True, "chain")
ck = f"data/predictions/checkpoints/{fam}/don"; os.makedirs(ck, exist_ok=True)
out = f"results/phase3/tables/don_final_{fam}.csv"; rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
for k in range(10):
    path = f"{ck}/seed{k}.pt"
    if os.path.exists(path) and any(r["seed"] == k for r in rows): continue
    m, r = train_eval(fam, "don", cfg, EP, k, tr, va, st)
    torch.save(dict(state=m.state_dict(), cfg=cfg, kind="don", seed=k, epochs=EP, mu=st["mu"], sd=st["sd"], scale=st["scale"], enc="chain", use_N=True), path)
    rows.append(dict(family=fam, seed=k, params=r["params"], minutes=r["minutes"], peak_mb=r["peak_mb"], final_loss=r["final_loss"], val_mean=r["val_mean"],
                     sha256=sha(path), **{f"val_{o}": r["val_obs"][i] for i, o in enumerate(OBS)}))
    pd.DataFrame(rows).to_csv(out, index=False); print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in rows[-1].items() if a != "sha256"}, flush=True)
print("DON FINAL DONE", fam, len(rows))
