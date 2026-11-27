import numpy as np, pandas as pd, json
from qmodels.p3common import *
rows, ok_all, det = [], True, {}
for fam in FAMS:
    tr = load_open(fam, "train"); st = make_stats(tr, True)
    sub = take(tr, np.arange(100)); X = cond_std(sub, st); Y = (sub["Y"][:, :101] / st["scale"]).astype(np.float32)
    tg = tr["times"][:101]; cin = X.shape[1] + 1
    seed = seed_for(fam, 99, 90)
    m = build("fno", cin, seed, w=32, m=12, layers=4)
    r = fit(m, X, Y, tg, 101, 500, seed, bs=25, lr=3e-3)
    e = pooled_rel(predict(m, X, tg) * st["scale"], sub["Y"][:, :101])
    ok = bool(np.nanmax(e) < 0.02); ok_all &= ok
    rows.append(dict(family=fam, **{f"relerr_{o}": e[i] for i, o in enumerate(OBS)}, final_loss=r["hist"][-1], seconds=r["seconds"], passed=ok))
    ps = []
    for _ in range(2):
        mm = build("fno", cin, seed, w=32, m=12, layers=4); fit(mm, X, Y, tg, 101, 40, seed, bs=25)
        ps.append(predict(mm, X, tg))
    det[fam] = float(np.abs(ps[0] - ps[1]).max() / (np.abs(ps[0]).max() + 1e-12))
df = pd.DataFrame(rows); print(df.to_string()); df.to_csv("results/phase3/tables/sanity_run.csv", index=False)
print("determinism (max rel diff, limit 1e-4):", det, "PASS" if max(det.values()) <= 1e-4 else "FAIL")
print("SANITY (<2% on every observable, every family):", "PASS" if ok_all else "FAIL -> run data checklist before changing any model")
json.dump(dict(sanity=ok_all, determinism=det), open("results/phase3/logs/sanity_summary.json", "w"))
