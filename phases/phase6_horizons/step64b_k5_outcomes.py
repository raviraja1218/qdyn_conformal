"""Step 6.4b: realized risk with intervals, K5, K4 placebo, outcome tables."""
import json, numpy as np, pandas as pd
from scipy.stats import binom
from horizons import stats6 as ST

cfg = json.load(open("configs/phase6.json")); TB = "results/phase6/tables/"
SEED, B = cfg["bootstrap"]["seed"], cfg["bootstrap"]["resamples"]
FAMS, VIEWS, ALPH = ["tfim", "lfim", "xxz"], cfg["eval_views"], [cfg["alphas"]["primary"], cfg["alphas"]["secondary"]]
SIGS = ["spread", "halfwidth", "drift"]; ALLS = SIGS + ["fixed_horizon"]
cnts = pd.read_csv(TB + "tcal_failing_counts.csv")
status = {f: ("validated" if cnts[(cnts.family == f) & (cnts.obs == cfg["horizon_observable"][f]) & (cnts.role == "primary")].meets_min_rule.all() else "exploratory") for f in FAMS}
VALID = [f for f in FAMS if status[f] == "validated"]
UNITS = [("ID", "ID", ["test_id"])] + [("set", v, [v]) for v in VIEWS if v != "test_id"] + \
        [("axis", "S1", ["S1"]), ("axis", "S2", ["S2", "S2N18"]), ("axis", "S3", ["S3"]), ("axis", "S4", ["S4a", "S4b"])]
AXES = ["S1", "S2", "S3", "S4"]
AXSETS = {"S1": ["S1"], "S2": ["S2", "S2N18"], "S3": ["S3"], "S4": ["S4a", "S4b"]}

rows_r, rows_k, kb, kp = [], [], {}, {}
for fi, fam in enumerate(FAMS):
    z = np.load(TB + f"crc_{fam}.npz")
    cells = {v: np.load(TB + f"signals_{fam}_{v}.npz")["cell"].astype(str) for v in VIEWS}
    for ui, (kind, name, views) in enumerate(UNITS):
        cell = np.concatenate([cells[v] for v in views]); uc, ci = np.unique(cell, return_inverse=True); nc = len(uc)
        rng = np.random.default_rng(SEED + 7000 + 100 * fi + ui)
        W = rng.multinomial(nc, np.full(nc, 1 / nc), size=B).astype(float)
        for a in ALPH:
            L = {}
            for sg in ALLS:
                L[sg] = np.concatenate([z[f"{sg}__a{a}__{v}__loss"][:10].mean(0) for v in views]); assert np.isfinite(L[sg]).all()
                b = ST.cluster_mean_boot(L[sg], ci, nc, W); lo, hi = ST.ci95(b)
                rows_r.append(dict(family=fam, status=status[fam], kind=kind, unit=name, alpha=a, signal=sg, prereg=sg in SIGS,
                                   risk=float(L[sg].mean()), ci_lo=lo, ci_hi=hi, gap=float(L[sg].mean() - a), n_traj=len(cell), n_cells=nc))
            d = L["spread"] - L["drift"]; b = ST.cluster_mean_boot(d, ci, nc, W); lo, hi = ST.ci95(b)
            kb[(fam, kind, name, a)] = b; kp[(fam, kind, name, a)] = float(d.mean())
            rows_k.append(dict(test="K5", scope=fam, status=status[fam], kind=kind, unit=name, alpha=a, stat=float(d.mean()), ci_lo=lo, ci_hi=hi, p_raw=ST.pval(b), n_cells=nc))
for kind, name, views in UNITS:
    for a in ALPH:
        for sc, fs in (("pooled_validated", VALID), ("pooled_all3", FAMS)):
            d = np.nanmean(np.stack([kb[(f, kind, name, a)] for f in fs]), 0); lo, hi = ST.ci95(d)
            rows_k.append(dict(test="K5", scope=sc, status="validated" if sc == "pooled_validated" else "mixed", kind=kind, unit=name, alpha=a,
                               stat=float(np.mean([kp[(f, kind, name, a)] for f in fs])), ci_lo=lo, ci_hi=hi, p_raw=ST.pval(d), n_cells=np.nan))
rr = pd.DataFrame(rows_r); rr.to_csv(TB + "realized_risk_shift.csv", index=False)
k5 = pd.DataFrame(rows_k); k5.to_csv(TB + "k5_horizon.csv", index=False)

# K4 placebo
rows_p = []
lo_b, hi_b = binom.ppf(0.025, 200, 0.05) / 200, binom.ppf(0.975, 200, 0.05) / 200
for fi, fam in enumerate(FAMS):
    for vi, view in enumerate(VIEWS):
        s = np.load(TB + f"signals_{fam}_{view}.npz"); ex = np.load(TB + f"exceed_{fam}_{view}.npz")["ex"]
        lo = 101 if view == "S1" else 0
        y = ex[0][:, lo:]; sp, dr = s["spread"][:, lo:], s["drift"][0][:, lo:]
        uc, ci = np.unique(s["cell"].astype(str), return_inverse=True); nc = len(uc)
        rng = np.random.default_rng(SEED + 9000 + 100 * fi + vi)
        W = rng.multinomial(nc, np.full(nc, 1 / nc), size=1000).astype(float); fp = valid = 0
        for _ in range(200):
            sw = (rng.random(nc) < 0.5)[ci][:, None]
            x1, x2 = np.where(sw, dr, sp), np.where(sw, sp, dr)
            d = ST.auc_from_counts(W, *ST.binned(x1, y, ci, nc)) - ST.auc_from_counts(W, *ST.binned(x2, y, ci, nc))
            lo_, hi_ = ST.ci95(d)
            if np.isnan(lo_): continue
            valid += 1; fp += int(lo_ > 0 or hi_ < 0)
        rows_p.append(dict(family=fam, status=status[fam], view=view, draws=valid, false_positive_rate=fp / max(valid, 1),
                           band_lo=lo_b, band_hi=hi_b, inside_band=bool(lo_b <= fp / max(valid, 1) <= hi_b)))
    print("placebo done", fam, flush=True)
pl = pd.DataFrame(rows_p); pl.to_csv(TB + "placebo_test_horizon.csv", index=False)

# outcome tables
rp = pd.read_csv(TB + "crc_repartition.csv"); k4 = pd.read_csv(TB + "k4_auroc.csv")
out = []
for a in ALPH:
    hw = 1.96 * np.sqrt(a * (1 - a) / 720)
    a_ok = True
    for f in VALID:
        for sg in SIGS:
            r = rp[(rp.family == f) & (rp.signal == sg) & (rp.alpha == a)].risk_mean.iloc[0]
            ok = bool(r <= a + hw); a_ok &= ok
            out.append(dict(alpha=a, component="(a) ID repartition mean risk", detail=f"{f}/{sg}", value=float(r), limit=a + hw, passes=ok))
    b_all = []
    for ax in AXES:
        r = k5[(k5.scope == "pooled_validated") & (k5.kind == "axis") & (k5.unit == ax) & (k5.alpha == a)].iloc[0]
        ok = bool(r.stat > 0); b_all.append(ok)
        out.append(dict(alpha=a, component="(b) K5 pooled validated", detail=ax, value=float(r.stat), limit=0.0, passes=ok, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_raw=r.p_raw))
    c_all = []
    for ax in AXES:
        sub = rr[(rr.kind == "set") & (rr.unit.isin(AXSETS[ax])) & (rr.alpha == a) & (rr.family.isin(VALID)) & (rr.signal.isin(SIGS))]
        col = bool((sub.ci_lo > a).all()); c_all.append(col)
        out.append(dict(alpha=a, component="(c) collapse (all signals, families, sets)", detail=ax, value=float(sub.ci_lo.min()), limit=a, passes=col))
    cat = "supported" if (a_ok and all(b_all) and not any(c_all)) else ("falsified" if (not any(b_all) or all(c_all)) else "partially supported")
    out.append(dict(alpha=a, component="CATEGORY", detail="R3 risk control", value=np.nan, limit=np.nan, passes=np.nan, category=cat))
h3 = pd.DataFrame(out); h3.to_csv(TB + "h3_risk_outcome.csv", index=False)

o4 = []
for scope in ["pooled_validated", "lfim", "xxz", "tfim", "pooled_all3"]:
    for v in VIEWS:
        r = k4[(k4.scope == scope) & (k4.view == v)].iloc[0]
        o4.append(dict(scope=scope, status=r.status, view=v, k4=r.k4, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_raw=r.p_raw,
                       reading="drift better" if r.ci_lo > 0 else ("spread better" if r.ci_hi < 0 else "no clear difference")))
r = k4[(k4.scope == "pooled_validated") & (k4.view == "test_id")].iloc[0]
cat4 = "supported" if (r.k4 > 0 and r.ci_lo > 0) else ("falsified" if r.k4 <= 0 else "inconclusive")
o4.append(dict(scope="CATEGORY", status="exploratory", view="test_id", k4=r.k4, ci_lo=r.ci_lo, ci_hi=r.ci_hi, p_raw=r.p_raw, reading=cat4))
pd.DataFrame(o4).to_csv(TB + "h4_auroc_outcome.csv", index=False)
pd.concat([k4.assign(test="K4", alpha=np.nan).rename(columns={"k4": "stat", "view": "unit"}), k5]).to_csv(TB + "k4_k5_horizon.csv", index=False)

pd.set_option("display.width", 230)
print("\n=== K5 = gap(spread) - gap(drift); positive supports H3 ===")
x = k5[(k5.kind.isin(["ID", "axis"])) & (k5.scope.isin(["pooled_validated", "lfim", "xxz", "tfim"]))]
print(x.pivot_table(index=["alpha", "scope"], columns="unit", values="stat").round(3)[["ID", "S1", "S2", "S3", "S4"]].to_string())
print("\npooled validated K5 with CI and raw p:"); print(k5[(k5.scope == "pooled_validated") & (k5.kind.isin(["ID", "axis"]))][["alpha", "unit", "stat", "ci_lo", "ci_hi", "p_raw"]].round(4).to_string(index=False))
print("\n=== realized risk (seed mean) with CI, alpha primary, validated, prereg signals, per axis ===")
y = rr[(rr.kind.isin(["ID", "axis"])) & (rr.alpha == ALPH[0]) & (rr.family.isin(VALID))]
print(y.pivot_table(index=["family", "signal"], columns="unit", values="risk").round(3)[["ID", "S1", "S2", "S3", "S4"]].to_string())
print("\n=== placebo K4: false-positive rate by family/view (band %.3f-%.3f) ===" % (lo_b, hi_b))
print(pl.pivot_table(index="family", columns="view", values="false_positive_rate").round(3)[VIEWS].to_string())
print("inside band:", int(pl.inside_band.sum()), "of", len(pl), "| overall rate:", round(float(pl.false_positive_rate.mean()), 4))
print("\n=== outcome R3 ==="); print(h3.round(4).to_string(index=False))
print("\n=== outcome R4 ==="); print(pd.DataFrame(o4).round(4).to_string(index=False))
