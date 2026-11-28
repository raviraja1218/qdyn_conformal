"""Step 4.4: coverage statistics and the R1 / H2 outcome (Amendment 5, sections 7 to 9).

Everything is computed from saved files: heuristic interval files (4.2), conformal parameter files (4.3) rebuilt
into bands with apply_band, the 4.2/4.3 tables, and the `test` labels (tau <= 5). Nothing is retrained or tuned.
Writes to results/phase4/tables: coverage_by_method, coverage_vs_tau, coverage_by_init_kind, coverage_by_phase_bin,
repartition_distribution, width_comparison, interval_score, k1_k2_id, r1_h2_outcome (+ logs/step44_checks.txt).
Run from the repo root:  PYTHONPATH=src python phases/phase4_uncertainty/step44_statistics.py
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step43_conformal import atag, phase_bin  # noqa: E402  (definitions only; main() is guarded)
from uncertainty import conformal as C, heuristics as H, metrics as M  # noqa: E402
from uncertainty.p4data import FAMILIES, FNO_Q_LEVELS, load_labels5, load_p4  # noqa: E402
from uncertainty.partition import FAMILY_ID, MASTER_SEED  # noqa: E402

OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
SEEDS = tuple(range(10))
TRIVIAL = {("tfim", "e"), ("lfim", "e"), ("xxz", "e"), ("xxz", "m_z")}
HORIZON = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
CONF_M = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim", "mp_pw")
HEUR_M = ("ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "quantile_head_sorted", "gp")
N_TEST, B = 720, 2000
ROOT_I, TAB, LOGD = Path("data/predictions/intervals"), Path("results/phase4/tables"), Path("results/phase4/logs")
TB = C.time_bins(np.linspace(0, 5, 101))
W = np.bincount(TB) / 101.0
LOG = []


def say(s):
    print(s)
    LOG.append(s)


def trip(y, lo, hi):
    """Per trajectory: pointwise coverage in the 5 time bins, simultaneous indicator, mean width over valid cells."""
    ins = (y >= lo) & (y <= hi)
    pw = np.stack([ins[:, TB == b].mean(1) for b in range(5)], 1)
    ok = lo <= hi
    nok = ok.sum(1)
    wd = np.where(nok > 0, np.where(ok, hi - lo, 0).sum(1) / np.maximum(nok, 1), np.nan)
    return pw.astype(np.float32), ins.all(1), wd.astype(np.float32)


def context(fam):
    te = load_labels5(fam, "test")
    P = [load_p4(fam, "fno_p", s, "test") for s in SEEDS]
    Qh = [load_p4(fam, "fno_q", s, "test")["q"] for s in SEEDS]
    return dict(y=P[0]["y"], P=[p["point"] for p in P], Q=Qh, cell=te["cell"], kind=te["kind"], pb=phase_bin(fam, te["params"]))


def conf_arrays(fam, ctx):
    out = {}
    for m in CONF_M:
        lab = "fno_q" if m.startswith("cqr") else "fno_p"
        for a in ALPHAS:
            z = np.load(ROOT_I / fam / f"conformal_{lab}_{m}_{atag(a)}.npz")
            for o in range(4):
                tr = []
                for s in SEEDS:
                    ht = ctx["P"][s][:, :, o]
                    if m == "mp_pw":
                        half = z["q"][0, s, o][ctx["pb"]][:, None]
                        lo, hi = ht - half, ht + half
                    else:
                        p = {"method": m, "kind": str(z["kind"]), "q": z["q"][0, s, o],
                             "sigma": z["sigma"][s, o] if m == "mc_sim" else np.ones(101)}
                        if m.startswith("cqr"):
                            ql, qh = H.quantile_interval(ctx["Q"][s][:, :, :, o], FNO_Q_LEVELS, a)
                            lo, hi = C.apply_band(p, qlo=ql, qhi=qh)
                        else:
                            lo, hi = C.apply_band(p, yhat=ht)
                    tr.append(trip(ctx["y"][:, :, o], lo, hi))
                out[("conformal", m, a, o)] = tuple(np.stack([t[i] for t in tr]) for i in range(3))
    return out


def heur_arrays(fam, ctx):
    out = {}
    for m in HEUR_M:
        src = "quantile_head" if m.endswith("sorted") else m
        for a in ALPHAS:
            z = np.load(ROOT_I / fam / f"heuristic_{src}_{atag(a)}.npz")
            LO, HI = z["lo"].astype(np.float64), z["hi"].astype(np.float64)
            for o in range(4):
                tr = []
                for r in range(LO.shape[0]):
                    lo, hi = LO[r, :, :, o], HI[r, :, :, o]
                    if m.endswith("sorted"):
                        lo, hi = M.rearrange(lo, hi)
                    tr.append(trip(ctx["y"][:, :, o], lo, hi))
                out[("heuristic", m, a, o)] = tuple(np.stack([t[i] for t in tr]) for i in range(3))
    return out


def overall(pw):
    return (pw * W).sum(-1)  # (runs, n) pointwise coverage per trajectory


def main():
    t0 = time.time()
    TAB.mkdir(parents=True, exist_ok=True)
    LOGD.mkdir(parents=True, exist_ok=True)
    ok = True
    canon = pd.read_csv(TAB / "conformal_canonical.csv")
    summ = pd.read_csv(TAB / "conformal_repartition_summary.csv")
    runs = pd.read_csv(TAB / "conformal_repartition_runs.csv.gz")
    hcov = pd.read_csv(TAB / "heuristic_coverage.csv")
    hruns = pd.read_csv(TAB / "heuristic_coverage_runs.csv")
    A, CTX = {}, {}
    for fam in FAMILIES:
        CTX[fam] = context(fam)
        A[fam] = {**conf_arrays(fam, CTX[fam]), **heur_arrays(fam, CTX[fam])}
        say(f"[{fam}] rebuilt {len(A[fam])} (source, method, alpha, observable) arrays from saved files")

    # ---- consistency with the 4.2 / 4.3 tables (every number regenerates from the saved files)
    md = 0.0
    cc = canon[canon.predictor.isin(["fno_p", "fno_q"]) & canon.method.isin(CONF_M)]
    for r in cc.itertuples():
        pw, sim, _ = A[r.family][("conformal", r.method, r.alpha, OBS.index(r.observable))]
        md = max(md, abs(overall(pw[r.seed:r.seed + 1]).mean() - r.cov_pw), abs(sim[r.seed].mean() - r.cov_sim))
    for r in hruns.itertuples():
        pw, sim, _ = A[r.family][("heuristic", r.method, r.alpha, OBS.index(r.observable))]
        md = max(md, abs(overall(pw[r.run:r.run + 1]).mean() - r.cov_pw), abs(sim[r.run].mean() - r.cov_sim))
    say(f"max |difference| between rebuilt coverage and the 4.2/4.3 tables: {md:.2e}")
    ok &= md < 1e-6

    # ---- coverage_by_method (+ tau, init kind, phase bin)
    rows, tau_rows, kind_rows, ph_rows = [], [], [], []
    for fam in FAMILIES:
        rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(4, FAMILY_ID[fam], 3, 1)))
        idx = rng.integers(0, N_TEST, (B, N_TEST))
        y = CTX[fam]["y"]
        for (src, m, a, o), (pw, sim, wd) in A[fam].items():
            ob = OBS[o]
            rms = float(np.sqrt(np.mean(y[:, :, o] ** 2)))
            pwt = overall(pw)  # (runs, n)
            cpw, csim = pwt.mean(1), sim.mean(1)
            mt = pwt.mean(0)
            bt = mt[idx].mean(1)
            k = int(round(sim.sum(1).mean()))
            cp = M.clopper_pearson(k, N_TEST)
            wn = np.nanmean(wd, axis=1) / rms if rms > 1e-8 else np.full(len(cpw), np.nan)
            rows.append(dict(source=src, family=fam, observable=ob, trivial=(fam, ob) in TRIVIAL, method=m, alpha=a, n_runs=len(cpw),
                             cov_pw=cpw.mean(), cov_pw_min=cpw.min(), cov_pw_max=cpw.max(),
                             cov_pw_ci_lo=float(np.percentile(bt, 2.5)), cov_pw_ci_hi=float(np.percentile(bt, 97.5)),
                             cov_sim=csim.mean(), cov_sim_min=csim.min(), cov_sim_max=csim.max(), cp_lo=cp[0], cp_hi=cp[1],
                             width_norm=float(np.nanmean(wn))))
            for b in range(5):
                tau_rows.append((src, m, fam, ob, a, b, float(pw[:, :, b].mean())))
            for kd in sorted(set(CTX[fam]["kind"].tolist())):
                mk = CTX[fam]["kind"] == kd
                kind_rows.append((src, m, fam, ob, a, kd, int(mk.sum()), float(pwt[:, mk].mean()), float(sim[:, mk].mean())))
            if src == "conformal":
                for pbn in range(3):
                    mk = CTX[fam]["pb"] == pbn
                    if mk.any():
                        ph_rows.append((m, fam, ob, a, pbn, int(mk.sum()), float(pwt[:, mk].mean()), float(sim[:, mk].mean())))
    BM = pd.DataFrame(rows)
    sc = canon[canon.predictor.isin(["fno_p", "fno_q"])].groupby(["family", "observable", "method", "alpha"]).score.mean().reset_index().rename(columns={"score": "score"})
    hs = hcov[["family", "observable", "method", "alpha", "score", "crossed"]]
    BM = BM.merge(pd.concat([sc, hs], ignore_index=True), on=["family", "observable", "method", "alpha"], how="left")
    rep = summ[summ.predictor.isin(["fno_p", "fno_q"])].groupby(["family", "observable", "method", "alpha"])[["cov_pw", "cov_sim"]].mean().reset_index()
    rep = rep.rename(columns={"cov_pw": "repart_cov_pw", "cov_sim": "repart_cov_sim"})
    BM = BM.merge(rep, on=["family", "observable", "method", "alpha"], how="left")
    BM.to_csv(TAB / "coverage_by_method.csv", index=False)
    pd.DataFrame(tau_rows, columns=["source", "method", "family", "observable", "alpha", "time_bin", "cov_pw"]).to_csv(TAB / "coverage_vs_tau.csv", index=False)
    pd.DataFrame(kind_rows, columns=["source", "method", "family", "observable", "alpha", "init_kind", "n_traj", "cov_pw", "cov_sim"]).to_csv(TAB / "coverage_by_init_kind.csv", index=False)
    pd.DataFrame(ph_rows, columns=["method", "family", "observable", "alpha", "phase_bin", "n_traj", "cov_pw", "cov_sim"]).to_csv(TAB / "coverage_by_phase_bin.csv", index=False)

    # ---- width comparison and interval score
    base = BM[(BM.source == "conformal") & (BM.method == "sc_pw")][["family", "observable", "alpha", "width_norm"]].rename(columns={"width_norm": "w_sc_pw"})
    WC = BM[["source", "family", "observable", "trivial", "method", "alpha", "cov_pw", "cov_sim", "width_norm"]].merge(base, on=["family", "observable", "alpha"])
    WC["width_ratio_to_sc_pw"] = WC.width_norm / WC.w_sc_pw
    WC.drop(columns="w_sc_pw").to_csv(TAB / "width_comparison.csv", index=False)
    BM.pivot_table(index=["family", "observable", "alpha"], columns="method", values="score").reset_index().to_csv(TAB / "interval_score.csv", index=False)

    # ---- re-partition distribution vs theory
    R = runs[runs.method.isin(["sc_sim", "mc_sim", "cqr_sim"]) & runs.predictor.isin(["fno_p", "fno_q"])]
    drows = []
    for (fam, ob, m, a), g in R.groupby(["family", "observable", "method", "alpha"]):
        k = C.rank_k(240, a)
        bd = beta_dist(k, 241 - k)
        lo_b, hi_b = M.binomial_band(1 - a, N_TEST)
        v = g.cov_sim.values
        qs = np.percentile(v, [5, 25, 50, 75, 95])
        drows.append((fam, ob, (fam, ob) in TRIVIAL, m, a, len(v), v.mean(), v.std(), *qs, float(np.mean((v >= lo_b) & (v <= hi_b))),
                      bd.mean(), bd.std(), *bd.ppf([0.05, 0.25, 0.5, 0.75, 0.95])))
    pd.DataFrame(drows, columns=["family", "observable", "trivial", "method", "alpha", "n", "mean", "sd", "q05", "q25", "q50", "q75", "q95",
                                 "share_inside_binomial_band", "beta_mean", "beta_sd", "beta_q05", "beta_q25", "beta_q50", "beta_q75", "beta_q95"]
                 ).to_csv(TAB / "repartition_distribution.csv", index=False)

    # ---- K1 / K2 (ID parts): cluster bootstrap over Hamiltonian cells, canonical split
    est1, est2, boots1, boots2, krows = {}, {}, {}, {}, []
    for fam in FAMILIES:
        rng = np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(4, FAMILY_ID[fam], 3, 0)))
        cells, ci = np.unique(CTX[fam]["cell"], return_inverse=True)
        nc = len(cells)
        ns = np.bincount(ci).astype(float)
        idx = rng.integers(0, nc, (B, nc))

        def cb(vec):
            sums = np.bincount(ci, weights=vec, minlength=nc)
            return sums[idx].sum(1) / ns[idx].sum(1)

        for a in ALPHAS:
            for o in range(4):
                ob = OBS[o]
                pw_sc = overall(A[fam][("conformal", "sc_pw", a, o)][0]).mean(0)
                pw_en = overall(A[fam][("heuristic", "ensemble", a, o)][0]).mean(0)
                rms = float(np.sqrt(np.mean(CTX[fam]["y"][:, :, o] ** 2)))
                w_sc = np.nanmean(A[fam][("conformal", "sc_pw", a, o)][2], axis=0) / rms
                w_cq = np.nanmean(A[fam][("conformal", "cqr_pw", a, o)][2], axis=0) / rms
                s1 = abs(pw_sc.mean() - (1 - a)) - abs(pw_en.mean() - (1 - a))
                b1 = np.abs(cb(pw_sc) - (1 - a)) - np.abs(cb(pw_en) - (1 - a))
                s2 = w_sc.mean() - w_cq.mean()
                b2 = cb(w_sc) - cb(w_cq)
                for nm, s, b in (("K1", s1, b1), ("K2", s2, b2)):
                    p = min(1.0, 2 * min((1 + np.sum(b <= 0)) / (B + 1), (1 + np.sum(b >= 0)) / (B + 1)))
                    krows.append((nm, "family", fam, ob, a, nc, s, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), p,
                                  "descriptive" if not (ob == HORIZON[fam] and (fam, ob) not in TRIVIAL) else "family value"))
                    if ob == HORIZON[fam]:
                        (est1 if nm == "K1" else est2)[(fam, a)] = s
                        (boots1 if nm == "K1" else boots2)[(fam, a)] = b
    for nm, est, bt in (("K1", est1, boots1), ("K2", est2, boots2)):
        for a in ALPHAS:
            s = float(np.mean([est[(f, a)] for f in FAMILIES]))
            b = np.mean([bt[(f, a)] for f in FAMILIES], axis=0)
            p = min(1.0, 2 * min((1 + np.sum(b <= 0)) / (B + 1), (1 + np.sum(b >= 0)) / (B + 1)))
            krows.append((nm, "pooled_over_families", "all", "horizon", a, "", s, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), p,
                          "PRIMARY (preregistered statistic)" if a == 0.1 else "descriptive"))
    K = pd.DataFrame(krows, columns=["comparison", "scope", "family", "observable", "alpha", "n_cells", "estimate", "ci_lo", "ci_hi", "p_boot", "role"])
    K.to_csv(TAB / "k1_k2_id.csv", index=False)
    say(f"K1/K2 cluster bootstrap: {B} resamples, p = two-sided percentile bootstrap (floor {1 / (B + 1):.4f}); Holm applied in Phase 7.2")
    for r in K[K.role.str.startswith("PRIMARY")].itertuples():
        say(f"  {r.comparison} pooled alpha {r.alpha}: estimate {r.estimate:+.4f}, 95% CI [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}], raw p {r.p_boot:.4f}")

    # ---- R1 / H2 outcome (Amendment 5, section 7)
    O, a_fam = [], {}
    sim = summ[(summ.method == "sc_sim") & (summ.predictor == "fno_p") & ~summ.trivial]
    for (fam, ob, a), g in sim.groupby(["family", "observable", "alpha"]):
        lo_b, hi_b = M.binomial_band(1 - a, N_TEST)
        mean = g.cov_sim.mean()
        inside = lo_b <= mean <= hi_b
        rr = runs[(runs.family == fam) & (runs.observable == ob) & (runs.alpha == a) & (runs.method == "sc_sim")]
        share = float(np.mean((rr.cov_sim >= lo_b) & (rr.cov_sim <= hi_b)))
        cn = canon[(canon.family == fam) & (canon.observable == ob) & (canon.alpha == a) & (canon.method == "sc_sim") & (canon.predictor == "fno_p")]
        k = int(round(cn.n_covered.mean()))
        cp = M.clopper_pearson(k, N_TEST)
        O.append(dict(part="a", family=fam, observable=ob, alpha=a, value=mean, band_lo=lo_b, band_hi=hi_b, inside=bool(inside),
                      share_partitions_inside=share, canonical_cov_sim=cn.cov_sim.mean(), canonical_cp_lo=cp[0], canonical_cp_hi=cp[1]))
        a_fam.setdefault(fam, []).append(inside)
    for fam, v in a_fam.items():
        O.append(dict(part="a_family", family=fam, observable="all non-trivial", alpha="both", value=float(np.mean(v)), inside=bool(all(v))))
    ha = hcov[~hcov.trivial]
    b_hit = False
    for m in ("ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "quantile_head_sorted", "gp"):
        g = ha[ha.method == m]
        n_miss, n_all = int(g.miss_3pp.sum()), len(g)
        O.append(dict(part="b", family="all", observable="non-trivial pairs", alpha="both", method=m, value=n_miss / n_all, n_missed=n_miss, n_cells=n_all,
                      role="counts toward (b)" if m in ("ensemble", "mcdrop_gauss", "mcdrop_quant") else "descriptive"))
        if m in ("ensemble", "mcdrop_gauss", "mcdrop_quant") and n_miss > 0:
            b_hit = True
    a_ok = all(all(v) for v in a_fam.values())
    cat = "supported" if (a_ok and b_hit) else ("conformal valid, heuristics calibrated" if a_ok else "conformal misses nominal (falsified; check code first)")
    O.append(dict(part="outcome", family="all", observable="", alpha="", value=cat, inside=a_ok, n_missed=int(b_hit)))
    pd.DataFrame(O).to_csv(TAB / "r1_h2_outcome.csv", index=False)
    say(f"R1/H2 outcome: (a) conformal inside binomial band in all three families: {a_ok}; (b) a heuristic (ensemble / MC-dropout) misses by > 3 pp: {b_hit}")
    say(f"  category: {cat}")
    for fam in FAMILIES:
        g = [r for r in O if r["part"] == "a" and r["family"] == fam]
        say(f"  (a) {fam}: " + "; ".join(f"{r['observable']} a={r['alpha']} {r['value']:.4f} in [{r['band_lo']:.4f},{r['band_hi']:.4f}] share {r['share_partitions_inside']:.2f}" for r in g))
    for r in O:
        if r["part"] == "b":
            say(f"  (b) {r['method']}: {r['n_missed']}/{r['n_cells']} non-trivial cells > 3 pp from nominal ({r['role']})")

    # ---- completeness and headline table
    exp_bm = len(FAMILIES) * 4 * 2 * (len(CONF_M) + len(HEUR_M))
    say(f"coverage_by_method cells: {len(BM)} (expected {exp_bm}); NaN in coverage columns: {int(BM[['cov_pw', 'cov_sim']].isna().sum().sum())}")
    ok &= len(BM) == exp_bm and not BM[["cov_pw", "cov_sim"]].isna().any().any()
    ok &= BM.groupby(["family", "observable", "method", "alpha"]).size().max() == 1
    say("horizon observable, alpha 0.1 (cov_pw / cov_sim / width_norm), canonical split, seed or run mean:")
    for fam in FAMILIES:
        g = BM[(BM.family == fam) & (BM.observable == HORIZON[fam]) & (BM.alpha == 0.1)]
        say(f"  {fam} {HORIZON[fam]}: " + "; ".join(f"{r.method} {r.cov_pw:.3f}/{r.cov_sim:.3f}/{r.width_norm:.2f}" for r in g.itertuples()))
    for f in ("coverage_by_method.csv", "k1_k2_id.csv", "r1_h2_outcome.csv", "repartition_distribution.csv"):
        say(f"sha256 {f}: {hashlib.sha256((TAB / f).read_bytes()).hexdigest()[:16]}")
    say(f"total {(time.time() - t0) / 60:.1f} min")
    say("STEP 4.4 CHECKS " + ("PASS" if ok else "FAIL"))
    (LOGD / "step44_checks.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
