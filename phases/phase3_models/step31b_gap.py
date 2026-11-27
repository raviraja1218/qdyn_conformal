import numpy as np, pandas as pd, time
from qmodels.p3common import *
EP = 1000
VAR = [("A_motif_w32", "motif", dict(kind="fno", w=32, m=12)),
       ("B_motif_w64", "motif", dict(kind="fno", w=64, m=16)),
       ("C_chain_w32", "chain", dict(kind="chain", w=32, m=12))]
rows = []
for fam in FAMS:
    tr, va = load_open(fam, "train"), load_open(fam, "val"); tg = tr["times"][:101]; trs = take(tr, np.arange(720))
    for name, enc, cfg in VAR:
        st = make_stats(tr, True, enc); X = cond_std(tr, st); Y = (tr["Y"][:, :101] / st["scale"]).astype(np.float32)
        seed = seed_for(fam, 96, 90); cin = X.shape[1] + 1
        if cfg["kind"] == "chain": set_seed(seed); m = ChainFNO(cin, w=cfg["w"], m=cfg["m"]).to(DEV)
        else: m = build("fno", cin, seed, w=cfg["w"], m=cfg["m"], layers=4)
        r = fit(m, X, Y, tg, 101, EP, seed); row = dict(family=fam, variant=name, params=n_params(m), minutes=r["seconds"] / 60, final_loss=r["hist"][-1])
        for nm, d in (("train", trs), ("val", va)):
            p = predict(m, cond_std(d, st), tg) * st["scale"]; e = pooled_rel(p, d["Y"][:, :101]); zb = d["kind"] == "zbits"
            row.update({f"{nm}_mean": np.nanmean(e), f"{nm}_zbits": np.nanmean(pooled_rel(p[zb], d["Y"][zb, :101]))})
            row.update({f"{nm}_{o}": e[i] for i, o in enumerate(OBS)})
        rows.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        pd.DataFrame(rows).to_csv("results/phase3/tables/design_gap.csv", index=False)
df = pd.DataFrame(rows); print(df[["family", "variant", "params", "minutes", "train_mean", "val_mean", "val_zbits"]].to_string())
print(df.groupby("variant").val_mean.mean())
