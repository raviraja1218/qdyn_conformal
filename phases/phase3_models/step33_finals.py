import sys, json, os, numpy as np, pandas as pd, torch
from qmodels.p3fno import *
torch.set_num_threads(2); fam = sys.argv[1]; EP = 600
cfg = json.load(open(f"results/phase3/tables/tuned_{fam}.json"))["fno"]; w, m = cfg["w"], cfg["m"]
pdrop = json.load(open(f"results/phase3/tables/dropout_{fam}.json"))["p"]
tr, va = load_open(fam, "train"), load_open(fam, "val"); st = make_stats(tr, True, "chain")
out = f"results/phase3/tables/fno_final_{fam}.csv"; rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
for variant in ("fno_p", "fno_d", "fno_q"):
    ck = f"data/predictions/checkpoints/{fam}/{variant}"; os.makedirs(ck, exist_ok=True)
    for k in range(10):
        path = f"{ck}/seed{k}.pt"
        if os.path.exists(path) and any(r["variant"] == variant and r["seed"] == k for r in rows): continue
        model, r = train_variant(fam, variant, w, m, pdrop, EP, k, tr, va, st)
        torch.save(dict(state=model.state_dict(), kind=variant, seed=k, epochs=EP, w=w, m=m, p=(pdrop if variant == "fno_d" else 0.0),
                        quantiles=(list(QLEV) if variant == "fno_q" else None), mu=st["mu"], sd=st["sd"], scale=st["scale"], enc="chain", use_N=True), path)
        np.save(f"{ck}/hist{k}.npy", r["hist"])
        rows.append(dict(family=fam, variant=variant, seed=k, p=(pdrop if variant == "fno_d" else 0.0), w=w, m=m, epochs=EP, params=r["params"],
                         minutes=r["minutes"], peak_mb=r["peak_mb"], final_loss=r["final_loss"], val_mean=r["val_mean"], sha256=sha(path),
                         **{f"val_{o}": r["val_obs"][j] for j, o in enumerate(OBS)}, **r["extra"]))
        pd.DataFrame(rows).to_csv(out, index=False)
        print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in rows[-1].items() if a != "sha256"}, flush=True)
print("FNO FINAL DONE", fam, len(rows))
