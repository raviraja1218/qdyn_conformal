import glob, os, time, sys
QUICK = os.environ.get("ED_QUICK") == "1"
import numpy as np, pandas as pd
from simulation import load_config
from simulation.datagen import generate_set
cfg = load_config(); TOL = cfg["tolerances"]["sim_agreement"]
rows = []
for fam in ("tfim", "lfim", "xxz"):
    for s in (("test", "S3") if QUICK else ("test", "S3", "S2N18")):
        fs = sorted(glob.glob(f"data/raw_trajectories/{fam}/{s}/batch_*.npz"))
        if not fs:
            rows.append(dict(family=fam, set=s, index=-1, N=-1, max_abs_diff_raw=np.nan, max_abs_diff_labels=np.nan, status="NO_RAW_FILES")); continue
        ids, idx, obs, N = [], [], [], []
        for f in fs:
            z = np.load(f, allow_pickle=True); ids += list(z["traj_id"]); idx += list(z["index"]); obs.append(z["obs"]); N += list(z["N"])
        idx, obs, N, ids = np.array(idx), np.concatenate(obs), np.array(N), np.array(ids)
        try:
            L = np.load(f"data/predictions/{fam}/labels_{s}.npz"); lid = {k: i for i, k in enumerate(L["ids"])}; Lo = L["obs"]
        except Exception:
            lid, Lo = {}, None
        for p in sorted({0, len(idx) // 2, len(idx) - 1, int(np.argmax(N))}):
            t0 = time.time(); g = generate_set("full", fam, s, [int(idx[p])], cfg)["obs"][0]
            if g.shape != obs[p].shape:
                rows.append(dict(family=fam, set=s, index=int(idx[p]), N=int(N[p]), max_abs_diff_raw=np.nan, max_abs_diff_labels=np.nan, status="SHAPE_DIFF")); continue
            d = float(np.abs(g - obs[p]).max())
            dl = float(np.abs(g[: Lo.shape[1]] - Lo[lid[ids[p]]]).max()) if (Lo is not None and ids[p] in lid) else np.nan
            rows.append(dict(family=fam, set=s, index=int(idx[p]), N=int(N[p]), max_abs_diff_raw=d, max_abs_diff_labels=dl,
                             status="PASS" if d <= TOL else "FAIL", seconds=round(time.time() - t0, 1)))
            print(rows[-1], flush=True)
R = pd.DataFrame(rows); R.to_csv("/tmp/ed_spotcheck_quick.csv" if QUICK else "results/phase7/tables/ed_spotcheck.csv", index=False)
print(f"\ntolerance (sim_agreement) = {TOL}; trajectories checked = {len(R)}; status counts:"); print(R.status.value_counts().to_string())
sys.exit(0 if (R.status == "PASS").all() else 1)
