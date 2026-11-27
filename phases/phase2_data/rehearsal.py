import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from qdata.loader import load_set, FAMS, OBS
from qmodels.fno import build_inputs, fit_ensemble, predict_ensemble
from qeval import metrics as M

dev = "cuda" if torch.cuda.is_available() else "cpu"
FOCUS = {"tfim": 0, "lfim": 0, "xxz": 2}            # Amendment 3 A4: horizon observable
EPS, RISK, ALPHAS = 0.05, 0.10, (0.10, 0.05)
FIT, CAL, TCAL, EV = slice(0, 600), slice(600, 800), slice(800, 1000), slice(1000, 1200)
TAB, FIG = ROOT / "results/phase2/tables", ROOT / "results/phase2/figures"
acc, conf, hor, ok_all = [], [], [], True
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for fi, fam in enumerate(FAMS):
    t0 = time.time(); ts = load_set(fam, "train")          # open set only; sealed sets cannot be read here
    n = 1200; times = ts.times; obs = ts.obs[:n]
    x = np.concatenate([ts.x_param, ts.x_init, ts.N[:, None] / 18.0], 1)[:n]
    mu, sd = x[FIT].mean(0), np.maximum(x[FIT].std(0), 1e-6)
    ymu, ysd = obs[FIT].mean((0, 1)), np.maximum(obs[FIT].std((0, 1)), 1e-3)
    X = build_inputs(x, times, mu, sd); Y = ((obs - ymu) / ysd).astype(np.float32)
    models = fit_ensemble(X[FIT], Y[FIT], device=dev)
    P = predict_ensemble(models, X, dev) * ysd + ymu            # (M, n, T, 4), original units
    mean, sig = P.mean(0), P.std(0, ddof=1)
    ok_all &= bool(np.isfinite(mean).all() and np.isfinite(sig).all())
    print(f"[{fam}] trained {len(models)} members in {time.time() - t0:.0f}s on {FIT.stop} trajectories", flush=True)

    # ---- Amendment 3 accuracy metrics on the evaluation slice
    kind = ts.kind[:n][EV]
    for o, name in enumerate(OBS):
        y, yh = obs[EV][:, :, o], mean[EV][:, :, o]
        rp = M.pooled_relerr(M.persistence(y), y)
        row = dict(family=fam, obs=name, relerr=M.pooled_relerr(yh, y), rmse=M.rmse(yh, y), persist_relerr=rp,
                   trivial=bool(rp < 0.05), frac_const=float((np.ptp(y, 1) < 1e-9).mean()))
        for k in ("zbits", "plus", "neel"):
            m = kind == k; row[f"relerr_{k}"] = M.pooled_relerr(yh[m], y[m]) if m.any() else np.nan
        acc.append(row)

    # ---- split conformal, simultaneous over observables and time
    delta = 0.1 * ysd
    for adaptive in (True, False):
        den = (sig + delta) if adaptive else ysd
        s = (np.abs(mean - obs) / den).max((1, 2))
        for a in ALPHAS:
            q = M.conformal_quantile(s[CAL], a); k = int((s[EV] <= q).sum()); lo, hi = M.clopper_pearson(k, 200)
            rad = float(np.mean(q * (den[EV][:, :, FOCUS[fam]] if adaptive else ysd[FOCUS[fam]]))) if np.isfinite(q) else np.inf
            conf.append(dict(family=fam, score="adaptive" if adaptive else "global", alpha=a, k_needed=M.conformal_k(200, a),
                             coverage=k / 200, cp_lo=lo, cp_hi=hi, in_cp=bool(lo <= 1 - a <= hi), radius_focus=rad))

    # ---- label-free CRC trust horizon
    f = FOCUS[fam]; T_true = M.failure_time(np.abs(mean[:, :, f] - obs[:, :, f]), times, EPS)
    cm = M.horizon_signal(sig[:, :, f])
    grid = np.unique(np.r_[0.0, np.quantile(cm[TCAL], np.linspace(0, 1, 300)), np.inf])
    nfail = int(np.isfinite(T_true[TCAL]).sum())
    g = M.crc_select(M.horizon_loss(cm[TCAL], times, T_true[TCAL], grid), RISK)
    if g is None:
        hor.append(dict(family=fam, obs=OBS[f], n_fail_tcal=nfail, status="unestimable")); continue
    h = M.certified_horizon(cm[EV], times, grid[g]); viol = int((h >= T_true[EV]).sum()); lo, hi = M.clopper_pearson(viol, 200)
    Tcap = np.minimum(T_true[EV], times.max())
    hor.append(dict(family=fam, obs=OBS[f], n_fail_tcal=nfail, n_tcal=200, lam=float(grid[g]), status="ok",
                    violation_rate=viol / 200, cp_lo=lo, cp_hi=hi, target=RISK, mean_horizon=float(np.maximum(h, 0).mean()),
                    mean_true_fail_or_cap=float(Tcap.mean()), frac_eval_failing=float(np.isfinite(T_true[EV]).mean())))
    ax = axes[fi]; ax.scatter(np.where(np.isfinite(T_true[EV]), T_true[EV], 5.3), np.maximum(h, 0), s=8)
    ax.plot([0, 5.3], [0, 5.3], "k--", lw=0.8); ax.set_title(f"{fam}: {OBS[f]} (below the line = safe)")
    ax.set_xlabel("true failure time (5.3 = never fails)"); ax.set_ylabel("certified horizon")

A, C, H = pd.DataFrame(acc), pd.DataFrame(conf), pd.DataFrame(hor)
A.to_csv(TAB / "rehearsal_accuracy.csv", index=False); C.to_csv(TAB / "rehearsal_conformal.csv", index=False); H.to_csv(TAB / "rehearsal_horizon.csv", index=False)
fig.tight_layout(); fig.savefig(FIG / "rehearsal_horizon.png", dpi=150)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n== accuracy (Amendment 3 pooled RelErr; trivial = persistence RelErr < 5%) ==\n", A.round(4).to_string(index=False))
print("\n== split conformal ==\n", C.round(4).to_string(index=False))
print("\n== CRC horizon (risk target 0.10) ==\n", H.round(4).to_string(index=False))
done = bool(ok_all and len(H) == 3 and (H.status == "ok").all())
print(f"\nPIPELINE: {'COMPLETE' if done else 'INCOMPLETE'}   (informational: results come from a throwaway model; no threshold is judged here)")
sys.exit(0 if done else 1)
