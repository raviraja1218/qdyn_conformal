import numpy as np, pandas as pd, json
from qmodels.p3common import *
ENC = json.load(open("results/phase3/tables/design_encoding.json"))["enc"]; rows, det, ok_all = [], {}, True
for fam in FAMS:
    tr = load_open(fam, "train"); st = make_stats(tr, True, ENC); sub = take(tr, np.arange(100))
    X = cond_std(sub, st); Y = (sub["Y"][:, :101] / st["scale"]).astype(np.float32); tg = tr["times"][:101]; seed = seed_for(fam, 99, 90)
    m = build("fno", X.shape[1] + 1, seed, w=32, m=12, layers=4); r = fit(m, X, Y, tg, 101, 2000, seed, bs=25, lr=3e-3)
    e = pooled_rel(predict(m, X, tg) * st["scale"], sub["Y"][:, :101]); ok = bool(np.nanmax(e) < 0.02); ok_all &= ok
    rows.append(dict(family=fam, enc=ENC, **{f"relerr_{o}": e[i] for i, o in enumerate(OBS)}, seconds=r["seconds"], passed=ok))
    ps = []
    for _ in range(2):
        mm = build("fno", X.shape[1] + 1, seed, w=32, m=12, layers=4); fit(mm, X, Y, tg, 101, 40, seed, bs=25); ps.append(predict(mm, X, tg))
    det[fam] = float(np.abs(ps[0] - ps[1]).max() / (np.abs(ps[0]).max() + 1e-12))
df = pd.DataFrame(rows); print(df.to_string()); df.to_csv("results/phase3/tables/sanity_final.csv", index=False)
print("determinism:", det, "PASS" if max(det.values()) <= 1e-4 else "FAIL"); print("SANITY FINAL (2000 epochs, <2%):", "PASS" if ok_all else "FAIL")
json.dump(dict(sanity=ok_all, determinism=det, enc=ENC), open("results/phase3/logs/sanity_final.json", "w"))
