import numpy as np, pandas as pd
from qmodels.p3common import *
rows = []
_w = load_open('tfim','train'); _s = make_stats(_w, True); _X = cond_std(_w, _s); _Y = (_w['Y'][:, :101]/_s['scale']).astype(np.float32)
for _k, _kw in (('fno', dict(w=64, m=16)), ('don', dict(K=128, width=256, depth=3))):
    fit(build(_k, _X.shape[1]+1, 1, **_kw), _X, _Y, np.arange(201)*0.05, 101, 3, 1)   # global warm-up, not timed
for fam in FAMS:
    tr = load_open(fam, "train"); st = make_stats(tr, True); X = cond_std(tr, st)
    Y = (tr["Y"][:, :101] / st["scale"]).astype(np.float32); tg = np.arange(201) * 0.05   # F4 option A grid
    for kind, kw in (("fno", dict(w=64, m=16)), ("don", dict(K=128, width=256, depth=3))):
        m = build(kind, X.shape[1] + 1, 1, **kw)
        fit(m, X, Y, tg, 101, 2, 1); r = fit(m, X, Y, tg, 101, 5, 1)
        rows.append(dict(family=fam, model=kind, params=n_params(m), sec_per_epoch=r["seconds"] / 5, peak_gpu_mb=r["peak_mb"]))
df = pd.DataFrame(rows); print(df.to_string()); df.to_csv("results/phase3/tables/timing_table.csv", index=False)
for M in (8000, 12000):
    try:
        torch.cuda.reset_peak_memory_stats(); K = torch.randn(M, 4, device=DEV, dtype=torch.float64)
        K = K @ K.T + M * torch.eye(M, device=DEV, dtype=torch.float64); torch.linalg.cholesky(K)
        print(f"GP M={M}: OK, peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB"); del K
    except RuntimeError as e: print(f"GP M={M}: FAILED ({str(e)[:60]})")
    torch.cuda.empty_cache()
f = df[df.model == "fno"].sec_per_epoch.median(); d = df[df.model == "don"].sec_per_epoch.median()
tot = ((90 * 300 + 30 * 200 + 18 * 150) * f + (30 * 300 + 30 * 200) * d) / 3600
print(f"Projected training hours (largest FNO, median s/epoch per class): {tot:.1f}  (limit 16)")
