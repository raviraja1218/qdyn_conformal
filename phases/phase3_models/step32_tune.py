import sys, json, itertools, numpy as np, pandas as pd, torch
from qmodels.p3baselines import *
torch.set_num_threads(2)
fam = sys.argv[1]; EP = 200
tr, va = load_open(fam, "train"), load_open(fam, "val"); st = make_stats(tr, True, "chain"); rows = []
for i, (w, m) in enumerate(itertools.product((32, 48, 64), (12, 16))):          # FNO: full 6-point grid
    cfg = dict(w=w, m=m); _, r = train_eval(fam, "fno_p", cfg, EP, 91 + i, tr, va, st)
    rows.append(dict(family=fam, cls="fno_p", trial=i, cfg=json.dumps(cfg), **r)); print(rows[-1], flush=True)
bf = min([r for r in rows if r["cls"] == "fno_p"], key=lambda r: r["val_mean"]); PF = bf["params"]
grid = [dict(depth=d, width=w, K=K) for d in (2, 3, 4) for w in (96, 128, 192, 256, 384, 512) for K in (32, 64, 128)]
cnt = [n_params(ChainDeepONet(None, K=g["K"], width=g["width"], depth=g["depth"])) for g in grid]
win = [i for i, c in enumerate(cnt) if 0.75 * PF <= c <= 1.25 * PF]
if len(win) < 6: win = list(np.argsort([abs(c - PF) for c in cnt])[:6])         # fallback: closest in size
rng = np.random.default_rng(np.random.SeedSequence(20261126, spawn_key=(3, FAMS[fam], MODEL_ID["don"], 90)))
pick = rng.choice(win, size=min(6, len(win)), replace=False); print(f"FNO best params {PF}; DeepONet window candidates {len(win)}", flush=True)
for j, gi in enumerate(pick):
    cfg = grid[gi]; _, r = train_eval(fam, "don", cfg, EP, 91 + j, tr, va, st)
    rows.append(dict(family=fam, cls="don", trial=j, cfg=json.dumps(cfg), **r)); print(rows[-1], flush=True)
bd = min([r for r in rows if r["cls"] == "don"], key=lambda r: r["val_mean"])
pd.DataFrame(rows).to_csv(f"results/phase3/tables/tuning_{fam}.csv", index=False)
json.dump(dict(fno=dict(**json.loads(bf["cfg"]), params=bf["params"], val_mean=bf["val_mean"]),
               don=dict(**json.loads(bd["cfg"]), params=bd["params"], val_mean=bd["val_mean"]),
               param_ratio_don_over_fno=bd["params"] / PF, epochs_per_trial=EP), open(f"results/phase3/tables/tuned_{fam}.json", "w"), indent=1)
print("TUNED", fam, "FNO", bf["cfg"], f"val {bf['val_mean']:.4f}", "| DON", bd["cfg"], f"val {bd['val_mean']:.4f}", "| param ratio", round(bd["params"] / PF, 2))
