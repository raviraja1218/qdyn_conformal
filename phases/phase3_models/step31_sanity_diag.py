import numpy as np, pandas as pd, json
from qmodels.p3common import *
from qdata.loader import load_set

def kinds(fam, name):
    ts = load_set(fam, name)
    for k in dir(ts):
        if k.startswith("_"): continue
        try: v = getattr(ts, k)
        except Exception: continue
        if isinstance(v, np.ndarray) and v.dtype.kind in "US" and v.ndim == 1 and {"plus", "neel"} & set(map(str, np.unique(v))):
            return k, v.astype(str)
    return None, None

def run(fam, tr, st, sub, epochs, tag):
    X = cond_std(sub, st); Y = (sub["Y"][:, :101] / st["scale"]).astype(np.float32); tg = tr["times"][:101]
    seed = seed_for(fam, 99, 90); m = build("fno", X.shape[1] + 1, seed, w=32, m=12, layers=4)
    r = fit(m, X, Y, tg, 101, epochs, seed, bs=25, lr=3e-3)
    p = predict(m, X, tg) * st["scale"]; return r, p

rows = []
for fam in FAMS:
    tr = load_open(fam, "train"); st = make_stats(tr, True); y = tr["Y"]
    print(f"\n===== {fam} =====")
    # CHECKLIST 1-3, 6: window, observable order, scaling, finiteness (no training)
    print("1 window/grid: shape", y.shape, "tau", tr["times"][[0, -1]], "-> labels = first 101 points")
    zero = (np.abs(y).max(1) < 1e-8).mean(0); const = (y.std(1) < 1e-8).mean(0)
    print("2 order check, fraction identically zero per channel [m_z,m_x,c_zz,e]:", np.round(zero, 3))
    print("  fraction constant in time per channel:", np.round(const, 3), "(e must be 1.0; xxz m_z must be 1.0)")
    print("3 scale per channel:", np.round(st["scale"], 4), "| max |y|/scale in subset:", np.round(np.abs(y[:100]).max((0, 1)) / st["scale"], 2))
    print("6 finite:", bool(np.isfinite(y).all()))
    sub = take(tr, np.arange(100)); kk, kv = kinds(fam, "train"); kv = kv[:100] if kv is not None else None
    # CHECKLIST 4 + 7: strata, training curve (reproduce the 500-epoch failure, then 2000 epochs)
    for ep in (500, 2000):
        r, p = run(fam, tr, st, sub, ep, ep); ys = sub["Y"][:, :101]; e = pooled_rel(p, ys)
        h = np.array(r["hist"]); slope = h[-1] / h[int(0.8 * len(h))]
        print(f"7 epochs={ep}: relerr {np.round(e, 4)}  final_loss {h[-1]:.2e}  loss(end)/loss(80%)={slope:.2f}  finite={bool(np.isfinite(p).all())}")
        d = ((p - ys) ** 2).sum(1)           # (100,4) per-trajectory squared error
        top5 = np.sort(d, 0)[-5:].sum(0) / d.sum(0)
        print(f"  share of squared error from worst 5 of 100 trajectories: {np.round(top5, 2)}")
        if kv is not None:
            for k in np.unique(kv):
                mk = kv == k; print(f"  kind={k:6s} n={mk.sum():3d} relerr {np.round(pooled_rel(p[mk], ys[mk]), 4)}")
        rows.append(dict(family=fam, epochs=ep, **{f"relerr_{o}": e[i] for i, o in enumerate(OBS)}, final_loss=h[-1], passed=bool(np.nanmax(e) < 0.02)))
df = pd.DataFrame(rows); print("\n", df.to_string()); df.to_csv("results/phase3/tables/sanity_diag.csv", index=False)
print("SANITY @2000 epochs:", "PASS" if df[df.epochs == 2000].passed.all() else "FAIL")
