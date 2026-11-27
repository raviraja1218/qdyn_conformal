import glob, hashlib, json, subprocess, numpy as np, pandas as pd
from qmodels.p3common import FAMS, OBS
T = "results/phase3/tables/"; ok = []
fno = pd.concat([pd.read_csv(T + f"fno_final_{f}.csv") for f in FAMS], ignore_index=True)
don = pd.concat([pd.read_csv(T + f"don_final_{f}.csv") for f in FAMS], ignore_index=True)
gp = pd.concat([pd.read_csv(T + f"gp_final_{f}.csv") for f in FAMS], ignore_index=True)
runs = pd.concat([fno.rename(columns={"variant": "model"})[["family", "model", "seed", "params", "epochs", "minutes", "peak_mb", "final_loss", "val_mean", "sha256"]],
                  don.assign(model="deeponet", epochs=600)[["family", "model", "seed", "params", "epochs", "minutes", "peak_mb", "final_loss", "val_mean", "sha256"]],
                  gp.assign(model="gp", params=np.nan, epochs=np.nan, peak_mb=np.nan, final_loss=np.nan)[["family", "model", "seed", "params", "epochs", "minutes", "peak_mb", "final_loss", "val_mean", "sha256"]]], ignore_index=True)
runs.to_csv(T + "training_runs.csv", index=False)
ok.append(("90 FNO runs (3 variants x 3 families x 10 seeds)", len(fno) == 90 and fno.groupby(["family", "variant"]).seed.nunique().eq(10).all()))
ok.append(("no NaN/Inf in FNO val error and final loss", bool(np.isfinite(fno[["val_mean", "final_loss"]].values).all())))
ok.append((f"every FNO below 1M parameters (max {int(fno.params.max())})", fno.params.max() < 1_000_000))
ok.append(("checkpoint hashes recorded", fno.sha256.notna().all()))
for (f, v), g in fno.groupby(["family", "variant"]):
    bad = g[g.val_mean > 3 * g.val_mean.median()]
    if len(bad): print("FLAG (kept, seed outcome):", f, v, "seeds", bad.seed.tolist(), "val", bad.val_mean.round(4).tolist())
fl = pd.read_csv(T + "floors_persistence_val.csv"); rows = []
for fam in FAMS:
    for o in OBS:
        g = lambda d, c: d[d.family == fam][f"val_{o}"]
        fp = g(fno[fno.variant == "fno_p"], 0); pr = fl[(fl.family == fam) & (fl.observable == o)].iloc[0]
        rows.append(dict(family=fam, observable=o, fno_p_mean=fp.mean(), fno_p_sd=fp.std(ddof=1), fno_p_worst=fp.max(),
                         fno_d_mc=g(fno[fno.variant == "fno_d"], 0).mean(), fno_q_median=g(fno[fno.variant == "fno_q"], 0).mean(),
                         deeponet=g(don, 0).mean(), gp=g(gp, 0).mean(), persistence=pr.persistence_relerr, trivial=pr.trivial, fno_p_below_5pct=bool(fp.mean() < 0.05)))
vr = pd.DataFrame(rows); vr.to_csv(T + "val_readiness.csv", index=False)
print(vr.round(4).to_string(index=False))
cfgsha = hashlib.sha256(open("configs/phase3.json", "rb").read()).hexdigest()
files = sorted(glob.glob("data/predictions/checkpoints/*/*/seed*.pt") + glob.glob("data/predictions/checkpoints/*/*/seed*.npz"))
man = pd.DataFrame([dict(file=f, sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()) for f in files]); man["config_sha256"] = cfgsha
man["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(); man.to_csv(T + "freeze_manifest.csv", index=False)
ok.append((f"freeze manifest has 150 checkpoints (FNO 90 + DeepONet 30 + GP 30), found {len(man)}", len(man) == 150))
for k, v in ok: print("PASS" if v else "FAIL", k)
print("STEP 3.3 TARGETS:", "PASS" if all(v for _, v in ok) else "CHECK FAILURES ABOVE")
