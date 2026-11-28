import warnings, numpy as np, pandas as pd
from qmodels.p3common import FAMS, OBS
warnings.simplefilter("ignore", RuntimeWarning)
T = "results/phase3/tables/"; D = "data/predictions"; VARS = ("fno_p", "fno_d", "fno_q", "don", "gp"); NS = 10; NB = 2000
SRC = ("test", "S2", "S2N18", "S3", "S4a", "S4b"); KINDS = ("zbits", "plus", "neel"); WIN = {"<=5": slice(0, 101), "5-10": slice(101, 201)}
MAIN = ("test", "S2_N14", "S2_N16", "S2_N18", "S3", "S4a", "S4b"); G201 = np.linspace(0, 10, 201)
def lab(f, s): z = np.load(f"{D}/{f}/labels_{s}.npz"); return {k: z[k] for k in z.files}
def pt(v, z):
    if v == "fno_q": E, W = z["q"][:, :, 2, :], (z["q_win"][:, :, 2, :] if "q_win" in z.files else None)
    elif v == "fno_p": E, W = z["pred"], (z["pred_win"] if "pred_win" in z.files else None)
    elif v == "fno_d": E, W = z["mean"], (z["mean_win"] if "mean_win" in z.files else None)
    else: return (z["pred"] if v == "don" else z["mean"]).astype(np.float64)
    assert W is not None, "FNO window pass missing (Amendment 4d)"
    return np.concatenate([W.astype(np.float64), E[:, 101:].astype(np.float64)], 1)
def relerr(Sd, Sy, n): rms = np.sqrt(Sy / n); return np.where(rms < 1e-8, np.nan, np.sqrt(Sd / np.maximum(Sy, 1e-300)))

def groups(L):
    one = lambda s: np.ones(len(L[s]["ids"]), bool); G = [("test", "test", one("test"))]; desc = {}
    for n in np.unique(L["test"]["N"]): G.append((f"testN{int(n)}", "test", L["test"]["N"] == n))
    for n in (14, 16):
        m = L["S2"]["N"] == n; assert m.any(), f"S2 has no N={n}"; G.append((f"S2_N{n}", "S2", m))
    G += [("S2_N18", "S2N18", one("S2N18")), ("S3", "S3", one("S3")), ("S4a", "S4a", one("S4a")), ("S4b", "S4b", one("S4b"))]
    for r in np.unique(L["S3"]["s3_region"]): G.append((f"S3_region{int(r)}", "S3", L["S3"]["s3_region"] == r))
    p = L["train"]["params"]; lo, hi = np.nanmin(p, 0), np.nanmax(p, 0); q = L["S3"]["params"]
    mg = np.nan_to_num(np.maximum(np.maximum(lo - q, q - hi), 0.0), nan=0.0).max(1)
    e = np.unique(np.quantile(mg, np.linspace(0, 1, 6))); b = np.clip(np.digitize(mg, e[1:-1]), 0, max(len(e) - 2, 0))
    for i in range(max(len(e) - 1, 1)):
        m = b == i
        if m.any(): G.append((f"S3_margin_b{i}", "S3", m)); desc[f"S3_margin_b{i}"] = f"margin {mg[m].min():.4f} to {mg[m].max():.4f} (from observed train range)"
    return G, desc

def eval_all(Pd, G, L):
    out = {}
    for name, src, m in G:
        Y, P, kd = L[src]["obs"], Pd[src], L[src]["kind"]
        for w, sl in WIN.items():
            for kind in (None,) + KINDS:
                mm = m if kind is None else (m & (kd == kind))
                if mm.sum() == 0: continue
                d = P[mm][:, sl] - Y[mm][:, sl]; y = Y[mm][:, sl]; Sd, Sy, n = (d ** 2).sum((0, 1)), (y ** 2).sum((0, 1)), d.shape[0] * d.shape[1]
                out[(name, w, kind)] = (relerr(Sd, Sy, n), np.sqrt(Sd / n), int(mm.sum()))
    return out

def const_frac(G, L):
    out = {}
    for name, src, m in G:
        for w, sl in WIN.items():
            for kind in (None,) + KINDS:
                mm = m if kind is None else (m & (L[src]["kind"] == kind))
                if mm.sum(): out[(name, w, kind)] = (np.ptp(L[src]["obs"][mm][:, sl], axis=1) < 1e-9).mean(0)
    return out

def time_err(Pd, G, L):
    o = {}
    for name, src, m in G:
        if name not in MAIN: continue
        d2 = ((Pd[src][m] - L[src]["obs"][m]) ** 2).sum(0)[::10]; y2 = (L[src]["obs"][m] ** 2).sum(0)[::10]
        o[name] = np.where(np.sqrt(y2 / m.sum()) < 1e-8, np.nan, np.sqrt(d2 / np.maximum(y2, 1e-300)))
    return o

fl = pd.read_csv(T + "floors_persistence_val.csv"); rs, rk, ra, rb, rp, rt, chk = [], [], [], [], [], [], []
for fam in FAMS:
    L = {s: lab(fam, s) for s in ("train", "val") + SRC}; G, DESC = groups(L)
    Yv = L["val"]["obs"]; pv = relerr(((Yv[:, :1] - Yv) ** 2).sum((0, 1)), (Yv ** 2).sum((0, 1)), Yv.shape[0] * Yv.shape[1])
    ref = fl[fl.family == fam].set_index("observable").persistence_relerr.reindex(OBS).values; chk.append(np.nanmax(np.abs(pv - ref)))
    ee = L["train"]["obs"][..., 3]; pad = 0.1 * (ee.max() - ee.min() + 1e-12); LO = np.array([-1, -1, -1, ee.min() - pad]); HI = np.array([1, 1, 1, ee.max() + pad])
    Eper = eval_all({s: np.repeat(L[s]["obs"][:, :1], L[s]["obs"].shape[1], 1) for s in SRC}, G, L); CF = const_frac(G, L)
    Yt = L["test"]["obs"]; u, inv = np.unique(L["test"]["cell"], return_inverse=True); nc = len(u); cy = np.zeros((nc, 4))
    for j in range(4): cy[:, j] = np.bincount(inv, weights=(Yt[:, :101, j] ** 2).sum(1), minlength=nc)
    for v in VARS:
        per, tper, pbs, cds = [], [], [], []; acc = {s: 0.0 for s in SRC}
        for k in range(NS):
            Pk = {}
            for s in SRC:
                z = np.load(f"{D}/{fam}/{v}/seed{k}_{s}.npz"); Pk[s] = pt(v, z); acc[s] = acc[s] + Pk[s]
            per.append(eval_all(Pk, G, L)); tper.append(time_err(Pk, G, L)); pbs.append(np.array([((Pk[s] < LO) | (Pk[s] > HI)).mean((0, 1)) for s in SRC]))
            if v == "fno_p":
                d2 = ((Pk["test"] - Yt)[:, :101] ** 2).sum(1); cds.append(np.stack([np.bincount(inv, weights=d2[:, j], minlength=nc) for j in range(4)], 1))
        Eavg = eval_all({s: acc[s] / NS for s in SRC}, G, L)
        for key in per[0]:
            errs = np.array([p[key][0] for p in per]); rm = np.array([p[key][1] for p in per]); name, w, kind = key
            for j, o in enumerate(OBS):
                pr = Eper[key][0][j]
                row = dict(family=fam, variant=v, set=name, window=w, kind=("all" if kind is None else kind), observable=o, n_traj=per[0][key][2],
                           err_mean=np.nanmean(errs[:, j]), err_sd=np.nanstd(errs[:, j], ddof=1), err_worst=np.nanmax(errs[:, j]), rmse_mean=rm[:, j].mean(),
                           err_seedavg=Eavg[key][0][j], persistence=pr, trivial=bool(np.isnan(pr) or pr < 0.05), frac_const=CF[key][j], desc=DESC.get(name, ""))
                if name in MAIN: (rs if kind is None else rk).append(row)
                elif kind is None:
                    row["axis"] = "N" if name.startswith("testN") else "S3_region" if name.startswith("S3_region") else "S3_margin"; ra.append(row)
        for name in MAIN:
            arr = np.array([t[name] for t in tper])
            for ti in range(arr.shape[1]):
                for j, o in enumerate(OBS): rt.append(dict(family=fam, variant=v, axis="time", set=name, tau=G201[::10][ti], observable=o, err_mean=np.nanmean(arr[:, ti, j]), err_sd=np.nanstd(arr[:, ti, j], ddof=1)))
        pm = np.mean(pbs, 0)
        for si, s in enumerate(SRC):
            for j, o in enumerate(OBS): rp.append(dict(family=fam, variant=v, set=s, observable=o, frac_outside_bounds=pm[si, j]))
        if v == "fno_p":
            rng = np.random.default_rng(20261126); cnt = rng.multinomial(nc, np.ones(nc) / nc, size=NB).astype(float); den = cnt @ cy
            bs = np.mean([np.sqrt((cnt @ cd) / den) for cd in cds], 0)
            for j, o in enumerate(OBS):
                r = [x for x in rs if x["family"] == fam and x["variant"] == "fno_p" and x["set"] == "test" and x["window"] == "<=5" and x["observable"] == o][0]
                lo_, hi_ = np.nanpercentile(bs[:, j], [2.5, 97.5]) if np.isfinite(bs[:, j]).any() else (np.nan, np.nan)
                rb.append(dict(family=fam, observable=o, fno_p_mean=r["err_mean"], fno_p_sd=r["err_sd"], fno_p_worst=r["err_worst"], ci95_lo=lo_, ci95_hi=hi_,
                               persistence=r["persistence"], trivial=r["trivial"], below_5pct=bool(r["err_mean"] < 0.05)))
    print(fam, "metrics done", flush=True)
S = pd.DataFrame(rs); S["eval_set"] = np.where((S.set == "test") & (S.window == "5-10"), "S1", S.set)
S.to_csv(T + "accuracy_by_set.csv", index=False); pd.DataFrame(rk).to_csv(T + "accuracy_by_init_kind.csv", index=False)
pd.DataFrame(ra + rt).to_csv(T + "accuracy_shift_axes.csv", index=False); B = pd.DataFrame(rb); B.to_csv(T + "accuracy_bar_decision.csv", index=False)
pd.DataFrame(rp).to_csv(T + "physical_bounds_diag.csv", index=False)
V = S.pivot_table(index=["family", "eval_set", "window", "observable"], columns="variant", values="err_mean")
for v in VARS: V[f"{v}_over_fno_p"] = V[v] / V["fno_p"]
V.to_csv(T + "variant_comparison.csv")
mm = []
for fam in FAMS:
    Yt_ = lab(fam, "test")["obs"][:, :101]
    for v in ("fno_p", "fno_d", "fno_q"):
        es = []
        for k in range(NS):
            z = np.load(f"{D}/{fam}/{v}/seed{k}_test.npz"); E = (z["q"][:, :, 2, :] if v == "fno_q" else z["pred"] if v == "fno_p" else z["mean"])[:, :101].astype(np.float64)
            d = E - Yt_; es.append(relerr((d ** 2).sum((0, 1)), (Yt_ ** 2).sum((0, 1)), d.shape[0] * d.shape[1]))
        for j, o in enumerate(OBS): mm.append(dict(family=fam, variant=v, observable=o, err_in_window_on_201_grid=np.nanmean([e[j] for e in es])))
pd.DataFrame(mm).to_csv(T + "fno_grid_mismatch_test.csv", index=False)
pil = []
for fam in FAMS:
    z = np.load(f"{D}/{fam}/labels_pilot.npz"); Y = z["obs"]; ps = z["pilot_set"]
    for v in VARS:
        Pm = np.mean([pt(v, np.load(f"{D}/{fam}/{v}/seed{k}_pilot.npz")) for k in range(NS)], 0)
        for s in ("train", "val", "test"):
            m = ps == s; d = (Pm[m][:, :101] - Y[m][:, :101]); y = Y[m][:, :101]
            for j, o in enumerate(OBS): pil.append(dict(family=fam, variant=v, pilot_set=s, observable=o, err_seedavg=float(relerr((d[..., j] ** 2).sum(), (y[..., j] ** 2).sum(), d[..., j].size))))
pd.DataFrame(pil).to_csv(T + "pilot_sanity.csv", index=False)
print("\nPERSISTENCE CROSS-CHECK vs step 3.1 floors (max abs diff per family):", [round(float(c), 8) for c in chk])
print("\nACCURACY BAR DECISION (FNO-P, test, tau<=5)"); print(B.round(4).to_string(index=False))
print("\nMEAN ERROR tau<=5 on test, all variants (non-trivial pairs)")
tt = S[(S.set == "test") & (S.window == "<=5") & (~S.trivial)].pivot_table(index=["family", "observable"], columns="variant", values="err_mean"); print(tt.round(4).to_string())
print("\nS1 (test, tau in (5,10]) FNO-P vs DeepONet vs GP"); s1 = S[S.eval_set == "S1"].pivot_table(index=["family", "observable"], columns="variant", values="err_mean"); print(s1.round(3).to_string())
nn_ = S[S.err_mean.isna()]; print("\nrows in accuracy_by_set:", len(S), "(expect 840) | NaN cells:", len(nn_), "all trivial/degenerate:", bool(nn_.trivial.all()) if len(nn_) else True)
pilot_ok = pd.DataFrame(pil); print("pilot sanity, FNO-P tau<=5 mean over observables:", pilot_ok[pilot_ok.variant == "fno_p"].groupby(["family", "pilot_set"]).err_seedavg.mean().round(3).to_dict())
print("STEP 3.4 METRICS DONE")
