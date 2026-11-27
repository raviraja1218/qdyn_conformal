import numpy as np, pandas as pd
from qmodels.p3common import *
from qmodels.p3common import _arrays
from qdata.loader import load_set

def angles(ts, n, verbose):
    a = _arrays(ts)
    if verbose: print("  arrays:", {k: (v.shape, str(v.dtype)) for k, v in a.items()})
    for k, v in a.items():
        if v.ndim == 3 and v.shape[0] == n and v.dtype.kind == "f" and v.shape[2] != 4:
            if v.shape[2] == 2: return v[..., 0], v[..., 1]
            if v.shape[1] == 2: return v[:, 0, :], v[:, 1, :]
    th = [k for k in a if "theta" in k.lower()]; ph = [k for k in a if "phi" in k.lower()]
    if th and ph: return a[th[0]], a[ph[0]]
    raise SystemExit("could not find per-site angles; paste the 'arrays' line above")

def motif(th, ph, N):
    b = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1)
    out = np.zeros((len(N), 3 + 9 + 27))
    for i, L in enumerate(N):
        B = b[i, :L]
        out[i, :3] = B.mean(0)
        out[i, 3:12] = np.einsum("ia,ib->ab", B[:-1], B[1:]).ravel() / (L - 1)
        out[i, 12:] = np.einsum("ia,ib,ic->abc", B[:-2], B[1:-1], B[2:]).ravel() / (L - 2)
    return out

rows = []
for fam in FAMS:
    ts = load_set(fam, "train"); tr = adapt(ts); n = len(tr["N"]); st = make_stats(tr, True)
    th, ph = angles(ts, n, fam == "tfim"); M = motif(th, ph, tr["N"])
    # collisions of the current 6 features (+N): groups with identical key but different motif features
    key = np.round(np.c_[tr["inf"], tr["N"]], 9); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel(); bad = 0
    for g in np.where(cnt > 1)[0]:
        idx = np.where(inv == g)[0]
        if np.abs(M[idx] - M[idx[0]]).max() > 1e-6: bad += len(idx)
    print(f"\n== {fam}: trajectories sharing identical 6-feature key but with different initial states: {bad}/{n} ({bad/n:.1%})")
    cond = np.concatenate([tr["pf"], M, (tr["N"] / 18.0)[:, None]], 1)
    mu, sd = cond.mean(0), cond.std(0) + 1e-6; Xall = ((cond - mu) / sd).astype(np.float32)
    sub = np.arange(100); X = Xall[sub]; ys = tr["Y"][sub, :101]; Y = (ys / st["scale"]).astype(np.float32); tg = tr["times"][:101]
    seed = seed_for(fam, 99, 90)
    for ep in (500, 2000):
        m = build("fno", X.shape[1] + 1, seed, w=32, m=12, layers=4)
        r = fit(m, X, Y, tg, 101, ep, seed, bs=25, lr=3e-3); e = pooled_rel(predict(m, X, tg) * st["scale"], ys)
        print(f"   motif features, epochs={ep}: relerr {np.round(e, 4)} passed={bool(np.nanmax(e) < 0.02)}")
        rows.append(dict(family=fam, features="motif39", epochs=ep, collisions=bad / n, **{f"relerr_{o}": e[i] for i, o in enumerate(OBS)}, passed=bool(np.nanmax(e) < 0.02)))
df = pd.DataFrame(rows); print("\n", df.to_string()); df.to_csv("results/phase3/tables/sanity_motif.csv", index=False)
