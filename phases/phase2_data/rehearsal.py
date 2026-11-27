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
NREP, NCAL, SLACK = 500, 240, 0.015
TAB, FIG = ROOT / "results/phase2/tables", ROOT / "results/phase2/figures"
acc, conf, hor, val, ok_all = [], [], [], [], True
fig, axes = plt.subplots(1, 3, figsize=(13, 4))

for fi, fam in enumerate(FAMS):
    t0 = time.time(); ts = load_set(fam, "train")          # open set only; sealed sets cannot be read here
    n = len(ts.ids); times = ts.times; obs = ts.obs
    x = np.concatenate([ts.x_param, ts.x_init, ts.N[:, None] / 18.0], 1)
    mu, sd = x[FIT].mean(0), np.maximum(x[FIT].std(0), 1e-6)       # model fitted on the first 600 trajectories only
    ymu, ysd = obs[FIT].mean((0, 1)), np.maximum(obs[FIT].std((0, 1)), 1e-3)
    X = build_inputs(x, times, mu, sd); Y = ((obs - ymu) / ysd).astype(np.float32)
    models = fit_ensemble(X[FIT], Y[FIT], device=dev)
    P = predict_ensemble(models, X, dev) * ysd + ymu            # (M, n, T, 4), original units
    mean, sig = P.mean(0), P.std(0, ddof=1)
    ok_all &= bool(np.isfinite(mean).all() and np.isfinite(sig).all())
    print(f"[{fam}] trained {len(models)} members in {time.time() - t0:.0f}s on {FIT.stop} trajectories; held-out pool {n - 600}", flush=True)

    # ---- Amendment 3 accuracy metrics on the evaluation slice
    kind = ts.kind[EV]
    for o, name in enumerate(OBS):
        y, yh = obs[EV][:, :, o], mean[EV][:, :, o]
        rp = M.pooled_relerr(M.persistence(y), y)
        row = dict(family=fam, obs=name, relerr=M.pooled_relerr(yh, y), rmse=M.rmse(yh, y), persist_relerr=rp,
                   trivial=bool(rp < 0.05), frac_const=float((np.ptp(y, 1) < 1e-9).mean()))
        for k in ("zbits", "plus", "neel"):
            m = kind == k
            row[f"relerr_{k}"] = M.pooled_relerr(yh[m], y[m]) if m.any() else np.nan
            row[f"rmse_{k}"] = M.rmse(yh[m], y[m]) if m.any() else np.nan
        acc.append(row)

    # ---- split conformal, simultaneous over observables and time (single split)
    delta = 0.1 * ysd; S = {}
    for adaptive in (True, False):
        den = (sig + delta) if adaptive else ysd
        s = (np.abs(mean - obs) / den).max((1, 2)); S["adaptive" if adaptive else "global"] = s
        for a in ALPHAS:
            q = M.conformal_quantile(s[CAL], a); k = int((s[EV] <= q).sum()); lo, hi = M.clopper_pearson(k, 200)
            rad = float(np.mean(q * (den[EV][:, :, FOCUS[fam]] if adaptive else ysd[FOCUS[fam]]))) if np.isfinite(q) else np.inf
            conf.append(dict(family=fam, score="adaptive" if adaptive else "global", alpha=a, k_needed=M.conformal_k(200, a),
                             coverage=k / 200, cp_lo=lo, cp_hi=hi, in_cp=bool(lo <= 1 - a <= hi), radius_focus=rad))

    # ---- label-free CRC trust horizon
    f = FOCUS[fam]; T_true = M.failure_time(np.abs(mean[:, :, f] - obs[:, :, f]), times, EPS)
    cm = M.horizon_signal(sig[:, :, f])
    grid = np.unique(np.r_[0.0, np.quantile(cm[600:], np.linspace(0, 1, 300)), np.inf])      # signal only, no labels
    Hm = np.stack([M.certified_horizon(cm, times, l) for l in grid], 1)                       # (n, G)
    Lm = (Hm >= T_true[:, None]).astype(float)                                                # loss, nondecreasing in lambda
    nfail = int(np.isfinite(T_true[TCAL]).sum()); g = M.crc_select(Lm[TCAL], RISK)
    if g is None:
        hor.append(dict(family=fam, obs=OBS[f], n_fail_tcal=nfail, status="unestimable")); ok_all = False; continue
    viol = int(Lm[EV, g].sum()); lo, hi = M.clopper_pearson(viol, 200); Tcap = np.minimum(T_true[EV], times.max())
    hor.append(dict(family=fam, obs=OBS[f], n_fail_tcal=nfail, n_tcal=200, lam=float(grid[g]), status="ok",
                    violation_rate=viol / 200, cp_lo=lo, cp_hi=hi, target=RISK, mean_horizon=float(np.maximum(Hm[EV, g], 0).mean()),
                    mean_true_fail_or_cap=float(Tcap.mean()), frac_eval_failing=float(np.isfinite(T_true[EV]).mean())))
    ax = axes[fi]; ax.scatter(np.where(np.isfinite(T_true[EV]), T_true[EV], 5.3), np.maximum(Hm[EV, g], 0), s=8)
    ax.plot([0, 5.3], [0, 5.3], "k--", lw=0.8); ax.set_title(f"{fam}: {OBS[f]} (below the line = safe)")
    ax.set_xlabel("true failure time (5.3 = never fails)"); ax.set_ylabel("certified horizon")

    # ---- validity over repeated random splits of the held-out pool (calibration size 240 = final design)
    rng = np.random.default_rng(20261127 + fi); pool = np.arange(600, n)
    cov = {(k, a): [] for k in S for a in ALPHAS}; vio, mh, none = [], [], 0
    for _ in range(NREP):
        p = rng.permutation(pool); c, e = p[:NCAL], p[NCAL:]
        for k in S:
            for a in ALPHAS:
                cov[(k, a)].append(float((S[k][e] <= M.conformal_quantile(S[k][c], a)).mean()))
        gg = M.crc_select(Lm[c], RISK)
        if gg is None:
            none += 1; continue
        vio.append(float(Lm[e, gg].mean())); mh.append(float(np.maximum(Hm[e, gg], 0).mean()))
    for (k, a), v in cov.items():
        ok = bool(np.mean(v) >= 1 - a - SLACK); ok_all &= ok
        val.append(dict(family=fam, analysis=f"conformal {k}", level=f"alpha={a}", mean=np.mean(v), p05=np.quantile(v, .05), p95=np.quantile(v, .95),
                        target=1 - a, gate=f"mean >= target - {SLACK}", ok=ok))
    ok = bool(none == 0 and np.mean(vio) <= RISK + SLACK); ok_all &= ok
    val.append(dict(family=fam, analysis="CRC horizon violation", level=f"risk={RISK}", mean=np.mean(vio), p05=np.quantile(vio, .05), p95=np.quantile(vio, .95),
                    target=RISK, gate=f"mean <= target + {SLACK}, no unestimable splits ({none})", ok=ok))
    val.append(dict(family=fam, analysis="CRC mean certified horizon", level="", mean=np.mean(mh), p05=np.quantile(mh, .05), p95=np.quantile(mh, .95),
                    target=np.nan, gate="informational", ok=True))

A, C, H, V = pd.DataFrame(acc), pd.DataFrame(conf), pd.DataFrame(hor), pd.DataFrame(val)
for nm, d in (("accuracy", A), ("conformal", C), ("horizon", H), ("validity", V)):
    d.to_csv(TAB / f"rehearsal_{nm}.csv", index=False)
fig.tight_layout(); fig.savefig(FIG / "rehearsal_horizon.png", dpi=150)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\n== accuracy (Amendment 3 pooled RelErr, NaN = unestimable stratum; trivial = persistence RelErr < 5%) ==\n", A.round(4).to_string(index=False))
print("\n== split conformal, single split (cal 200, eval 200) ==\n", C.round(4).to_string(index=False))
print("\n== CRC horizon, single split (risk target 0.10) ==\n", H.round(4).to_string(index=False))
print(f"\n== validity over {NREP} random splits (calibration {NCAL}, evaluation {n - 600 - NCAL}) ==\n", V.round(4).to_string(index=False))
done = bool(ok_all and len(H) == 3 and (H.status == "ok").all())
print(f"\nPIPELINE: {'COMPLETE' if done else 'INCOMPLETE'}   (results come from a throwaway model; only the pipeline and its validity are judged here)")
sys.exit(0 if done else 1)
