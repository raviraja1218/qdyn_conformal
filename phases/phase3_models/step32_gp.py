import sys, os, json, time, numpy as np, pandas as pd, torch
from qmodels.p3baselines import *
fams = sys.argv[1:]; torch.set_num_threads(2)
for fam in fams:
    tr, va = load_open(fam, "train"), load_open(fam, "val"); st = make_stats(tr, True, "motif")
    Xall, Yall, Xva = gp_inputs(tr, st), gp_targets(tr, st), gp_inputs(va, st); Yva = va["Y"][:, :101]; nva = Yva.shape[0]
    hs = np.random.default_rng(seed_for(fam, MODEL_ID["gp"], 80)).choice(Xall.shape[0], 2000, replace=False); ht = torch.tensor(hs, device=DEV)
    hyps = {}
    for kind in ("rbf", "matern52"):
        hyps[kind] = []
        for j in range(4):
            y = Yall[ht, j]; hyps[kind].append(gp_mll_fit(Xall[ht], y - y.mean(), kind))
        print(fam, kind, "ML-II done; nll/n", [round(h["nll"], 3) for h in hyps[kind]], flush=True)
    rows = []
    for kind in ("rbf", "matern52"):
        for M in (4000, 8000, 12000):
            t0 = time.time()
            try:
                e, _, _ = gp_run(Xall, Yall, Xva, Yva, st, hyps, kind, M, seed_for(fam, MODEL_ID["gp"], 0), nva)
                rows.append(dict(family=fam, kernel=kind, M=M, val_mean=float(np.nanmean(e)), **{f"val_{o}": float(e[i]) for i, o in enumerate(OBS)}, minutes=(time.time() - t0) / 60, status="ok"))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); rows.append(dict(family=fam, kernel=kind, M=M, val_mean=np.nan, minutes=(time.time() - t0) / 60, status="OOM"))
            print(rows[-1], flush=True); torch.cuda.empty_cache()
    lc = pd.DataFrame(rows); lc.to_csv(f"results/phase3/tables/gp_learning_curve_{fam}.csv", index=False)
    b = lc.dropna(subset=["val_mean"]).sort_values("val_mean").iloc[0]; kind, M = b["kernel"], int(b["M"]); print("GP best", fam, kind, M, flush=True)
    ck = f"data/predictions/checkpoints/{fam}/gp"; os.makedirs(ck, exist_ok=True); fin = []
    for k in range(10):
        t0 = time.time(); e, idx, mu = gp_run(Xall, Yall, Xva, Yva, st, hyps, kind, M, seed_for(fam, MODEL_ID["gp"], k), nva)
        path = f"{ck}/seed{k}.npz"
        np.savez(path, idx=idx.astype(np.int32), kind=kind, M=M, mu=mu, ls=np.stack([h["ls"].cpu().numpy() for h in hyps[kind]]),
                 sf2=np.array([h["sf2"] for h in hyps[kind]]), sn2=np.array([h["sn2"] for h in hyps[kind]]), st_mu=st["mu"], st_sd=st["sd"], st_scale=st["scale"])
        fin.append(dict(family=fam, seed=k, kernel=kind, M=M, val_mean=float(np.nanmean(e)), **{f"val_{o}": float(e[i]) for i, o in enumerate(OBS)},
                        minutes=(time.time() - t0) / 60, sha256=sha(path)))
        pd.DataFrame(fin).to_csv(f"results/phase3/tables/gp_final_{fam}.csv", index=False); print({a: (round(v, 4) if isinstance(v, float) else v) for a, v in fin[-1].items() if a != "sha256"}, flush=True)
print("GP DONE", fams)
