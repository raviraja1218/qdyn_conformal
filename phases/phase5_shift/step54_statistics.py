"""Step 5.4: conditional coverage, K1 shift parts, K3, R5 contrasts, placebo, R2/H3 and R5 outcome tables.
Reads only the saved trajectory flags and tables (canonical split). Amendment 6 sections 8 to 11."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

from shift_audit import conditional as K

warnings.filterwarnings("ignore", category=RuntimeWarning)
TAB = Path("results/phase5/tables")
FAMS = ("tfim", "lfim", "xxz")
FID = {"tfim": 0, "lfim": 1, "xxz": 2}
OBS = ("m_z", "m_x", "c_zz", "e")
HI = {"tfim": 0, "lfim": 0, "xxz": 2}
HN = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
CM = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
HM = ("ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "quantile_head_sorted", "gp")
TRIV = {("tfim", "e"), ("lfim", "e"), ("xxz", "m_z"), ("xxz", "e")}
A1, NOM = 0.1, 0.9
Z = {f: np.load(TAB / f"traj_flags_{f}.npz") for f in FAMS}


def cp(k, n):
    return (0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k >= n else beta.ppf(0.975, k + 1, n - k))


def combine(res):
    b = np.mean([r["boot"] for r in res], axis=0)
    B = len(b)
    le, ge = (1 + np.sum(b <= 0)) / (B + 1), (1 + np.sum(b >= 0)) / (B + 1)
    return dict(estimate=float(np.mean([r["estimate"] for r in res])), ci_lo=float(np.percentile(b, 2.5)),
                ci_hi=float(np.percentile(b, 97.5)), p_two=float(min(1.0, 2 * min(le, ge))), p_less=float(ge),
                p_greater=float(le), n_cells=int(sum(r["n_cells"] for r in res)))


def err_diff(r):
    return np.abs(r[:, 0] - NOM) - np.abs(r[:, 1] - NOM)


def k1_family(fam, labels):
    z, o = Z[fam], HI[fam]
    sc, en, cl = [], [], []
    for lb in labels:
        sc.append(z[f"pw|{lb}|sc_pw|{A1}"][o])
        en.append(z[f"pw|{lb}|ensemble|{A1}"][o])
        cl.append(np.char.add(lb + ":", np.asarray(z[f"meta|{lb}|cell"]).astype(str)))
    num = np.stack([np.concatenate(sc), np.concatenate(en)], 1)
    with np.errstate(all="ignore"):
        return K.cell_bootstrap(np.concatenate(cl), num, np.ones_like(num), err_diff)


out = []
print("=== 1. K1 estimator regression on ID (Phase 4 family rows) ===")
c4k = pd.read_csv("results/phase4/tables/k1_k2_id.csv")
for fam in FAMS:
    r = k1_family(fam, ["ID"])
    row = c4k[(c4k.comparison == "K1") & (c4k.scope == "family") & (c4k.family == fam) & (c4k.observable == HN[fam]) & (c4k.alpha == A1)]
    if len(row):
        row = row.iloc[0]
        print(f"{fam}: mine est {r['estimate']:.10f} p {r['p_two']:.4f} n_cells {r['n_cells']} | Phase 4 est {row.estimate:.10f} p {row.p_boot:.4f} n_cells {int(row.n_cells)}"
              f" | |diff| {abs(r['estimate'] - row.estimate):.2e}")

print("\n=== 2. K1 shift parts and K3 ===")
AX = {"S1": ["S1"], "S2": ["S2"], "S3": ["S3"], "S4": ["S4a", "S4b"]}
k_rows, k1_mean = [], {}
for ax, labs in list(AX.items()) + [("S4a", ["S4a"]), ("S4b", ["S4b"])]:
    res = {f: k1_family(f, labs) for f in FAMS}
    for f, r in res.items():
        k_rows.append(dict(comparison="K1", axis=ax, scope="family", family=f, **{k: v for k, v in r.items() if k != "boot"}, role="descriptive"))
    m = combine(list(res.values()))
    k1_mean[ax] = m
    k_rows.append(dict(comparison="K1", axis=ax, scope="mean_over_families", family="all", **m, role="K1 test" if ax in AX and ax != "S4a" and ax != "S4b" else "descriptive"))
Wf = np.load(TAB / "weighted_S3_traj_flags.npz")
res3, chk = {}, []
for f in FAMS:
    w, u = Wf[f"{f}|sc_sim|weighted"].mean(0), Wf[f"{f}|sc_sim|unweighted"].mean(0)
    chk.append(np.abs(u - Z[f][f"sim|S3|sc_sim|{A1}"][HI[f]]).max())
    num = np.stack([w, u], 1)
    with np.errstate(all="ignore"):
        res3[f] = K.cell_bootstrap(np.asarray(Wf[f"{f}|cell"]).astype(str), num, np.ones_like(num), err_diff)
    k_rows.append(dict(comparison="K3", axis="S3", scope="family", family=f, **{k: v for k, v in res3[f].items() if k != "boot"}, role="descriptive"))
k3 = combine(list(res3.values()))
k_rows.append(dict(comparison="K3", axis="S3", scope="mean_over_families", family="all", **k3, role="K3 test"))
wd = pd.read_csv(TAB / "weighted_vs_unweighted_S3.csv")
wd = wd[(wd.alpha == A1) & (wd.method == "sc_sim") & (wd.group == "all") & (wd.weighting == "weighted") & (wd.C == 1.0)].set_index("family")
print("consistency: unweighted flags in weighted file vs trajectory flags, max abs diff", f"{max(chk):.2e}")
print("K3 finite-only coverage beside it (C=1):", {f: round(float(wd.loc[f, "cov_sim_finite_only"]), 3) for f in FAMS},
      "| infinite share:", {f: round(float(wd.loc[f, "share_inf_bands"]), 3) for f in FAMS})
KD = pd.DataFrame(k_rows)
KD.to_csv(TAB / "k1_k3_shift.csv", index=False)
pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
print(KD[KD.scope == "mean_over_families"][["comparison", "axis", "estimate", "ci_lo", "ci_hi", "p_two", "p_less", "n_cells", "role"]].round(4).to_string(index=False))
print("(estimate < 0 means the conformal coverage error is smaller than the comparator's; K3: negative = weighting reduces coverage error)")

print("\n=== 3. R5 contrasts (ID test, tau<=5, canonical split, alpha 0.1) ===")
c_rows = []
for cid, fam in (("C1", "tfim"), ("C1", "xxz"), ("C2", "tfim"), ("C2", "lfim"), ("C2", "xxz")):
    z, o = Z[fam], HI[fam]
    if cid == "C1":
        b = K.phase_bin(fam, z["meta|ID|params"])
        m0, m2 = (b == 0).astype(float), (b == 2).astype(float)
        sim = z[f"sim|ID|sc_sim|{A1}"][o]
        num, den, n0, n2 = np.stack([sim * m0, sim * m2], 1), np.stack([m0, m2], 1), int(m0.sum()), int(m2.sum())
        desc = "SC-sim simultaneous: bin0 (near) minus bin2 (far)"
    else:
        tb = z[f"tb|ID|sc_pw|{A1}"][o]
        num = np.stack([tb[:, 4], tb[:, 0]], 1)
        den, n0, n2 = np.ones_like(num), len(tb), len(tb)
        desc = "SC-pw pointwise: late [4,5] minus early [0,1)"
    with np.errstate(all="ignore"):
        r = K.cell_bootstrap(np.asarray(z["meta|ID|cell"]).astype(str), num, den, lambda r: r[:, 0] - r[:, 1])
    ok = n0 >= 20 and n2 >= 20
    c_rows.append(dict(contrast=cid, family=fam, description=desc, n_first=n0, n_second=n2, bins_ok=ok, estimate=r["estimate"],
                       ci_lo=r["ci_lo"], ci_hi=r["ci_hi"], p_less_raw=r["p_less"], p_greater_raw=r["p_greater"], n_cells=r["n_cells"]))
CD = pd.DataFrame(c_rows)
CD["p_less_holm"] = K.holm(CD.p_less_raw.values)
CD["p_greater_holm"] = K.holm(CD.p_greater_raw.values)
CD["survives_negative"] = CD.p_less_holm <= 0.05
CD["survives_opposite"] = CD.p_greater_holm <= 0.05
band = 1.96 * np.sqrt(NOM * (1 - NOM) / 720)
marg = {f: float(Z[f][f"sim|ID|sc_sim|{A1}"][HI[f]].mean()) for f in FAMS}
marg_ok = all(abs(v - NOM) <= band for v in marg.values())
CD.to_csv(TAB / "r5_conditional_outcome.csv", index=False)
print(CD.round(4).to_string(index=False))
print("marginal ID SC-sim coverage:", {f: round(v, 3) for f, v in marg.items()}, f"| band +-{band:.4f} | marginal holds: {marg_ok}")
nneg, nopp = int(CD.survives_negative.sum()), int(CD.survives_opposite.sum())
r5 = "supported" if (nneg >= 1 and marg_ok) else ("falsified (flat)" if nneg == 0 and nopp == 0 else "not supported (opposite direction)" if nneg == 0 else "check")
print(f"R5 outcome: {r5} ({nneg} contrasts survive Holm in the hypothesised direction, {nopp} in the opposite direction)")

print("\n=== 4. Placebo: random-cell bins on exchangeable ID data, 200 draws, one-sided p <= 0.05 counts as a false positive ===")
p_rows = []
for fam in FAMS:
    z, o = Z[fam], HI[fam]
    cells = np.asarray(z["meta|ID|cell"]).astype(str)
    uc, inv = np.unique(cells, return_inverse=True)
    for kind, key in (("simultaneous (SC-sim)", f"sim|ID|sc_sim|{A1}"), ("pointwise (SC-pw)", f"pw|ID|sc_pw|{A1}")):
        y = z[key][o]
        rng = np.random.default_rng(np.random.SeedSequence(20261126, spawn_key=(5, FID[fam], 9, 0 if kind.startswith("sim") else 1)))
        ps = []
        for d in range(200):
            grp = np.empty(len(uc), int)
            for g, part in enumerate(np.array_split(rng.permutation(len(uc)), 3)):
                grp[part] = g
            gt = grp[inv]
            m0, m2 = (gt == 0).astype(float), (gt == 2).astype(float)
            with np.errstate(all="ignore"):
                r = K.cell_bootstrap(cells, np.stack([y * m0, y * m2], 1), np.stack([m0, m2], 1), lambda r: r[:, 0] - r[:, 1],
                                     seed=int(rng.integers(1, 2 ** 31 - 1)))
            ps.append(r["p_less"])
        fp = float(np.mean(np.array(ps) <= 0.05))
        h = 1.96 * np.sqrt(0.05 * 0.95 / 200)
        p_rows.append(dict(family=fam, statistic=kind, n_draws=200, n_cells=len(uc), false_positive_rate=fp, band_lo=0.05 - h, band_hi=0.05 + h,
                           passed=bool(0.05 - h <= fp <= 0.05 + h)))
PD = pd.DataFrame(p_rows)
PD.to_csv(TAB / "placebo_test.csv", index=False)
print(PD.round(4).to_string(index=False))
print("placebo overall:", "PASS" if PD.passed.all() else "FAIL", "| pooled false-positive rate", round(PD.false_positive_rate.mean(), 4))

print("\n=== 5. R2 / H3 outcome ===")
d52 = pd.read_csv(TAB / "shift_coverage_time_size.csv")
d53 = pd.read_csv(TAB / "shift_coverage_param_state.csv")
D = pd.concat([d52, d53], ignore_index=True)
c = D[(D.kind == "conformal") & (D.method == "sc_sim") & (D.alpha == A1)]
c = c[c.apply(lambda r: r.observable == HN[r.family], axis=1)]
prim = {"S1": ("all", "s1"), "S2": ("all", "w5"), "S2N18": ("all", "w5"), "S3": ("all", "w5"), "S4a": ("all", "w5"), "S4b": ("all", "w5")}
rows = []
a_hold = {}
for f in FAMS:
    s1 = c[(c.family == f) & (c.set == "S1") & (c.group == "all") & (c.window == "s1")].iloc[0]
    n16 = c[(c.family == f) & (c.set == "S2") & (c.group == "N16") & (c.window == "w5")].iloc[0]
    a_hold[f] = bool(s1.undercover_gt5pp and n16.undercover_gt5pp)
    rows.append(dict(hypothesis="R2", component="a", scope=f, quantity=f"SC-sim cov S1 {s1.cov_sim:.3f} (CP {s1.cp_lo:.3f}-{s1.cp_hi:.3f}); N16 {n16.cov_sim:.3f} (CP {n16.cp_lo:.3f}-{n16.cp_hi:.3f}); threshold < 0.850",
                     holds=a_hold[f]))
a_status = "supported" if all(a_hold.values()) else ("partial" if any(a_hold.values()) else "not supported")
b_hold = {ax: bool(k1_mean[ax]["estimate"] < 0) for ax in AX}
for ax in AX:
    rows.append(dict(hypothesis="R2", component="b", scope=ax, quantity=f"K1 {k1_mean[ax]['estimate']:+.4f} (CI {k1_mean[ax]['ci_lo']:+.4f} to {k1_mean[ax]['ci_hi']:+.4f}, raw p {k1_mean[ax]['p_two']:.4f})",
                     holds=b_hold[ax]))
b_status = "supported" if all(b_hold.values()) else ("partial" if any(b_hold.values()) else "not supported")
w3 = D[(D.set == "S3")] if False else pd.read_csv(TAB / "weighted_vs_unweighted_S3.csv")
w3 = w3[(w3.alpha == A1) & (w3.method == "sc_sim") & (w3.group == "all") & (w3.weighting == "weighted") & (w3.C == 1.0)].set_index("family")
c1 = {f: bool(w3.loc[f, "rule_c_pass"]) for f in FAMS}
w2 = pd.read_csv(TAB / "weighted_vs_unweighted_S2.csv")
w2 = w2[(w2.alpha == A1) & (w2.method == "sc_sim") & (w2.weighting == "weighted") & (w2.C == 1.0) & (w2.group == "all") & (w2.set == "S2")].set_index("family")
c2 = {f: bool((w2.loc[f, "share_inf_bands"] > 0.05) or not w2.loc[f, "inside_band"] if "inside_band" in w2.columns else (w2.loc[f, "share_inf_bands"] > 0.05)) for f in FAMS}
c3 = {f: bool(not c[(c.family == f) & (c.set == "S1") & (c.group == "all") & (c.window == "s1")].iloc[0].inside_band) for f in FAMS}
for f in FAMS:
    rows.append(dict(hypothesis="R2", component="c1_S3_restored", scope=f, quantity=f"weighted SC-sim cov {w3.loc[f, 'cov_sim']:.3f}, infinite share {w3.loc[f, 'share_inf_bands']:.3f}, inside band {bool(w3.loc[f, 'inside_band'])}", holds=c1[f]))
    rows.append(dict(hypothesis="R2", component="c2_S2_not_restored", scope=f, quantity=f"weighted S2 infinite share {w2.loc[f, 'share_inf_bands']:.3f}", holds=c2[f]))
    rows.append(dict(hypothesis="R2", component="c3_S1_not_restored", scope=f, quantity="weights identically 1; SC-sim S1 outside its band", holds=c3[f]))
c_status = "supported" if (all(c1.values()) and all(c2.values()) and all(c3.values())) else "partial" if (any(c1.values()) or all(c2.values()) or all(c3.values())) else "not supported"
cc = D[(D.kind == "conformal") & (D.method == "sc_sim") & (~D.trivial) & (~D.unestimable)]
cc = cc[((cc.set == "S1") & (cc.window == "s1") & (cc.group == "all")) | (cc.set.isin(["S2", "S2N18", "S3", "S4a", "S4b"]) & (cc.window == "w5") & (cc.group == "all"))]
falsified = bool(cc.inside_band.all())
rows.append(dict(hypothesis="R2", component="falsification", scope="all shift sets, non-trivial observables, both alpha",
                 quantity=f"{int((~cc.inside_band).sum())} of {len(cc)} SC-sim cells outside the binomial band", holds=falsified))
overall = "falsified" if falsified else ("supported" if (a_status == b_status == c_status == "supported") else "partially supported")
print(f"(a) {a_status} {a_hold}\n(b) {b_status} {b_hold}\n(c) {c_status} (S3 restored: {c1}; S2 not restored: {c2}; S1 not restored: {c3})\nR2 outcome: {overall}")
npz = {}
for f in FAMS:
    for tag in ("step52", "step53"):
        npz[(f, tag)] = np.load(TAB / f"shift_runs_{f}_{tag}.npz")
c4 = pd.read_csv("results/phase4/tables/conformal_canonical.csv")
for lab, tag in (("S1", "step52"), ("S2", "step52"), ("S2N18", "step52"), ("S3", "step53"), ("S4a", "step53"), ("S4b", "step53")):
    w = "s1" if lab == "S1" else "w5"
    cov_out, eff_out = [], []
    for f in FAMS:
        r = c[(c.family == f) & (c.set == lab) & (c.group == "all") & (c.window == w)].iloc[0]
        cov_out.append(not bool(r.inside_band))
        wn = npz[(f, tag)][f"conf|{lab}|all|{w}"][HI[f], 2, 0, :, 0, 2]
        idw = c4[(c4.family == f) & (c4.predictor == "fno_p") & (c4.method == "sc_sim") & (c4.alpha == A1) & (c4.observable == HN[f])].width_norm.values
        eff_out.append(bool(wn.min() > idw.max()))
    rows.append(dict(hypothesis="H3", component="coverage", scope=lab, quantity=f"outside band in families: {dict(zip(FAMS, cov_out))}", holds=any(cov_out)))
    rows.append(dict(hypothesis="H3", component="efficiency", scope=lab, quantity=f"shift min-seed width/RMS above ID max-seed in families: {dict(zip(FAMS, eff_out))}", holds=any(eff_out)))
    rows.append(dict(hypothesis="H3", component="accuracy", scope=lab, quantity="pending: needs locked accuracy_shift_axes.csv layout", holds=None))
OD = pd.DataFrame(rows)
OD.to_csv(TAB / "r2_h3_outcome.csv", index=False)
print(OD[OD.hypothesis == "H3"][["component", "scope", "holds"]].pivot(index="scope", columns="component", values="holds"))

print("\n=== 6. Descriptive conditional tables ===")
def cond_rows(fam, label, groups, axis, rows):
    z = Z[fam]
    for g, (idx, desc) in groups.items():
        n = len(idx)
        if n == 0:
            continue
        for m in CM + HM:
            for a in (0.1, 0.05):
                sim, pw = z[f"sim|{label}|{m}|{a}"], z[f"pw|{label}|{m}|{a}"]
                for o, on in enumerate(OBS):
                    cs = sim[o, idx].mean()
                    lo, hi = cp(int(round(cs * n)), n)
                    rows.append(dict(family=fam, set=label, axis=axis, group=g, desc=desc, observable=on, method=m, alpha=a, n=n, grey=bool(n < 20),
                                     trivial=(fam, on) in TRIV, cov_sim=cs, cp_lo=lo, cp_hi=hi, cov_pw=pw[o, idx].mean()))
sz, ph, tm = [], [], []
for fam in FAMS:
    z = Z[fam]
    for lab in ("ID", "S2", "S2N18"):
        N = np.asarray(z[f"meta|{lab}|N"])
        cond_rows(fam, lab, {f"N{v}": (np.where(N == v)[0], f"N = {v}") for v in np.unique(N)}, "size", sz)
    for lab in ("ID", "S2", "S2N18", "S3", "S4a", "S4b"):
        b = K.phase_bin(fam, z[f"meta|{lab}|params"])
        cond_rows(fam, lab, {f"phase{v}": (np.where(b == v)[0], f"phase bin {v}") for v in range(3)}, "phase", ph)
    for lab, bins in (("ID", range(5)), ("S1", range(5, 10))):
        for m in CM + HM:
            for a in (0.1, 0.05):
                tb = z[f"tb|{lab}|{m}|{a}"]
                for o, on in enumerate(OBS):
                    for bi in bins:
                        tm.append(dict(family=fam, set=lab, observable=on, method=m, alpha=a, time_bin=bi, tau_range=f"({bi if bi >= 5 else bi}, {bi + 1}]" if bi >= 5 else f"[{bi}, {bi + 1})" if bi < 4 else "[4, 5]",
                                       n=int(tb.shape[1]), trivial=(fam, on) in TRIV, cov_pw=float(np.nanmean(tb[o, :, bi]))))
pd.DataFrame(sz).to_csv(TAB / "conditional_size.csv", index=False)
pd.DataFrame(ph).to_csv(TAB / "conditional_phase.csv", index=False)
pd.DataFrame(tm).to_csv(TAB / "conditional_time.csv", index=False)
pd.read_csv(TAB / "s3_by_margin.csv").to_csv(TAB / "conditional_param.csv", index=False)
print("written: conditional_size.csv, conditional_phase.csv, conditional_time.csv, conditional_param.csv, k1_k3_shift.csv, placebo_test.csv, r5_conditional_outcome.csv, r2_h3_outcome.csv")
T = pd.DataFrame(tm)
T = T[(T.alpha == A1) & (T.method == "sc_pw") & T.apply(lambda r: r.observable == HN[r.family], axis=1)]
print("\nSC-pw pointwise coverage by time bin (ID bins 0-4, S1 bins 5-9), horizon observable, alpha 0.1:")
print(T.pivot_table(index=["set", "time_bin"], columns="family", values="cov_pw").round(3))
P = pd.DataFrame(ph)
P = P[(P.alpha == A1) & (P.method == "sc_sim") & P.apply(lambda r: r.observable == HN[r.family], axis=1)]
print("\nSC-sim simultaneous coverage by phase bin (0 near critical, 2 far), horizon observable, alpha 0.1:")
print(P.pivot_table(index=["set", "group"], columns="family", values="cov_sim").round(3))
print("n:"); print(P.pivot_table(index=["set", "group"], columns="family", values="n").round(0))
