"""Step 4.3: conformal intervals (Amendment 5, sections 3 and 5).

Pool = ccal (240) + test (720) per family. Partition 0 is the canonical split (ccal calibrates, test evaluates);
partitions 1..200 are random trajectory-level re-partitions (240 calibration / 720 test).
Methods per observable and alpha: sc_pw, mc_pw, sc_sim, mc_sim, cqr_pw, cqr_sim (FNO-P / FNO-Q, 10 seeds);
exploratory (never in a verdict): mp_pw (Mondrian by phase bin), sc_pw/sc_sim around DeepONet and around the
10-seed ensemble mean. Calibration parameters are saved (not bands) under data/predictions/intervals/<family>/;
apply_band rebuilds any band from them. Run from the repo root:
  PYTHONPATH=src python phases/phase4_uncertainty/step43_conformal.py
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty import conformal as C, heuristics as H, metrics as M
from uncertainty.p4data import FAMILIES, FNO_Q_LEVELS, load_p4
from uncertainty.partition import partition_rng, repartition_trajectory

OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
SEEDS = tuple(range(10))
R, N_CAL, N_TEST, T = 200, 240, 720, 101
PRIMARY = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
EXPLORE = ("sc_pw", "sc_sim")
TRIVIAL = {("tfim", "e"), ("lfim", "e"), ("xxz", "e"), ("xxz", "m_z")}
ROOT_I, TAB, LOGD = Path("data/predictions/intervals"), Path("results/phase4/tables"), Path("results/phase4/logs")
COLS = ["family", "predictor", "observable", "method", "alpha", "seed", "partition", "cov_pw", "cov_sim",
        "width_norm", "score", "n_covered", "k"]
JOBS = [("fno_p", m) for m in PRIMARY] + [("fno_p", "mp_pw")] + [("don", m) for m in EXPLORE] + [("ens_mean", m) for m in EXPLORE]


def atag(a):
    return f"a{int(round(a * 1000)):03d}"


def label(pr, m):
    return "fno_q" if m.startswith("cqr") else pr


def phase_bin(fam, params):
    """Amendment 5 section 5: distance to criticality (TFIM |hx-1|, XXZ |delta-1|), LFIM by hx. params = J, hx, hz, delta."""
    hx, de = params[:, 1], params[:, 3]
    if fam == "tfim":
        d, edges = np.abs(hx - 1.0), [0.1, 0.25]
    elif fam == "xxz":
        d, edges = np.abs(de - 1.0), [0.1, 0.25]
    else:
        d, edges = hx, [0.35, 0.5]
    if not np.isfinite(d).all():
        raise AssertionError(f"{fam}: phase-bin variable not finite")
    return np.digitize(d, edges)


def eval_band(y, lo, hi, a, rms):
    ins = (y >= lo) & (y <= hi)
    tr = ins.all(axis=1)
    score = np.mean((hi - lo) + (2 / a) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)))
    return float(ins.mean()), float(tr.mean()), (float(np.mean(hi - lo)) / rms if rms > 1e-8 else np.nan), float(score), int(tr.sum())


def fit_apply(m, a, yc, hc, qc, ht, qt, sigma, bins):
    if m.startswith("cqr"):
        ql_c, qh_c = H.quantile_interval(qc, FNO_Q_LEVELS, a)
        ql_t, qh_t = H.quantile_interval(qt, FNO_Q_LEVELS, a)
        p = C.fit_band(m, a, yc, qlo=ql_c, qhi=qh_c)
        lo, hi = C.apply_band(p, qlo=ql_t, qhi=qh_t)
    else:
        p = C.fit_band(m, a, yc, hc, sigma=sigma, bins=bins)
        lo, hi = C.apply_band(p, yhat=ht)
    return p["q"], int(p["k"]), lo, hi


def fit_apply_mp(a, yc, hc, binc, ht, bint):
    sc = np.abs(yc - hc)
    q = np.array([C.conformal_quantile(sc[binc == b], a) if (binc == b).any() else np.inf for b in range(3)])
    half = q[bint][:, None]
    return q, int(C.rank_k(int((binc == 0).sum()) * T, a)), ht - half, ht + half


def load_family(fam):
    def stack(variant, key):
        out = []
        for s in SEEDS:
            a, b = load_p4(fam, variant, s, "ccal"), load_p4(fam, variant, s, "test")
            out.append(np.concatenate([a[key], b[key]]))
        return np.stack(out)

    a, b = load_p4(fam, "fno_p", 0, "ccal"), load_p4(fam, "fno_p", 0, "test")
    y = np.concatenate([a["y"], b["y"]])
    from uncertainty.p4data import load_labels5
    params = np.concatenate([load_labels5(fam, "ccal")["params"], load_labels5(fam, "test")["params"]])
    V = [load_p4(fam, "fno_p", s, "val") for s in SEEDS]
    return y, params, stack("fno_p", "point"), stack("don", "point"), stack("fno_q", "q"), V


def run_family(fam):
    t0 = time.time()
    y, params, P, Dn, Q, V = load_family(fam)
    npool = y.shape[0]
    assert npool == N_CAL + N_TEST
    pb = phase_bin(fam, params)
    preds = {"fno_p": P, "don": Dn, "ens_mean": P.mean(0, keepdims=True)}
    yv = V[0]["y"]
    sig = np.stack([[C.sigma_from_val(yv[:, :, o], V[s]["point"][:, :, o]) for o in range(4)] for s in range(len(SEEDS))])
    bins = C.time_bins(np.linspace(0, 5, T))
    part = [(np.arange(N_CAL), np.arange(N_CAL, npool))] + [repartition_trajectory(npool, N_CAL, partition_rng(fam, r)) for r in range(R)]
    store = {}
    for pr, m in JOBS:
        for a in ALPHAS:
            store[(label(pr, m), m, a)] = np.zeros((len(part), preds[pr].shape[0], 4, 3 if m == "mp_pw" else T))
    rows = []
    for pi, (ci, ti) in enumerate(part):
        yc, yt = y[ci], y[ti]
        rms = np.sqrt((yt ** 2).mean(axis=(0, 1)))
        for pr, m in JOBS:
            lab = label(pr, m)
            for si in range(preds[pr].shape[0]):
                seed = -1 if pr == "ens_mean" else si
                for o in range(4):
                    hc, ht = preds[pr][si][ci][:, :, o], preds[pr][si][ti][:, :, o]
                    for a in ALPHAS:
                        if m == "mp_pw":
                            q, k, lo, hi = fit_apply_mp(a, yc[:, :, o], hc, pb[ci], ht, pb[ti])
                        else:
                            q, k, lo, hi = fit_apply(m, a, yc[:, :, o], hc, Q[si][ci][:, :, :, o], ht, Q[si][ti][:, :, :, o], sig[si, o], bins)
                        store[(lab, m, a)][pi, si, o] = q
                        rows.append((fam, lab, OBS[o], m, a, seed, pi) + eval_band(yt[:, :, o], lo, hi, a, rms[o]) + (k,))
    d = ROOT_I / fam
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "conformal_partitions.npz", cal=np.stack([p[0] for p in part]), test=np.stack([p[1] for p in part]))
    maxdiff = 0.0
    for (lab, m, a), arr in store.items():
        kind = "cqr" if m.startswith("cqr") else ("scaled" if m == "mc_sim" else "abs")
        np.savez(d / f"conformal_{lab}_{m}_{atag(a)}.npz", q=arr, kind=kind, alpha=a, method=m, predictor=lab,
                 sigma=sig if m == "mc_sim" else np.zeros(0))
    # apply interface: rebuild canonical bands from the SAVED parameters and compare with a fresh in-memory fit
    ci, ti = part[0]
    si = 3
    for pr, m in JOBS[:7]:
        lab = label(pr, m)
        for a in ALPHAS:
            z = np.load(d / f"conformal_{lab}_{m}_{atag(a)}.npz")
            for o in range(4):
                hc, ht = preds[pr][si][ci][:, :, o], preds[pr][si][ti][:, :, o]
                qt = Q[si][ti][:, :, :, o]
                if m == "mp_pw":
                    _, _, lo0, hi0 = fit_apply_mp(a, y[ci][:, :, o], hc, pb[ci], ht, pb[ti])
                    half = z["q"][0, si, o][pb[ti]][:, None]
                    lo1, hi1 = ht - half, ht + half
                else:
                    _, _, lo0, hi0 = fit_apply(m, a, y[ci][:, :, o], hc, Q[si][ci][:, :, :, o], ht, qt, sig[si, o], bins)
                    p = {"method": m, "kind": str(z["kind"]), "q": z["q"][0, si, o],
                         "sigma": z["sigma"][si, o] if m == "mc_sim" else np.ones(T)}
                    if m.startswith("cqr"):
                        ql, qh = H.quantile_interval(qt, FNO_Q_LEVELS, a)
                        lo1, hi1 = C.apply_band(p, qlo=ql, qhi=qh)
                    else:
                        lo1, hi1 = C.apply_band(p, yhat=ht)
                maxdiff = max(maxdiff, float(np.max(np.abs(lo0 - lo1))), float(np.max(np.abs(hi0 - hi1))))
    return fam, rows, maxdiff, time.time() - t0


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    LOGD.mkdir(parents=True, exist_ok=True)
    log, ok = [], True

    def say(s):
        print(s)
        log.append(s)

    t0 = time.time()
    with Pool(len(FAMILIES)) as pool:
        res = pool.map(run_family, FAMILIES)
    rows = [r for _, rr, _, _ in res for r in rr]
    for fam, rr, md, sec in res:
        say(f"[{fam}] {len(rr)} rows, {sec / 60:.1f} min; apply_band(saved params) vs in-memory max |diff| = {md:.2e}")
        ok &= md < 1e-12
    D = pd.DataFrame(rows, columns=COLS)
    D["trivial"] = [(f, o) in TRIVIAL for f, o in zip(D.family, D.observable)]
    exp = len(FAMILIES) * 4 * 2 * (len(SEEDS) * (len(PRIMARY) + 1 + len(EXPLORE)) + len(EXPLORE)) * (R + 1)
    say(f"rows: {len(D)} (expected {exp}); NaN in coverage/score: {int(D[['cov_pw', 'cov_sim', 'score']].isna().sum().sum())}")
    ok &= len(D) == exp and D[["cov_pw", "cov_sim", "score"]].notna().all().all()
    canon = D[D.partition == 0].copy()
    cp = [M.clopper_pearson(int(k), N_TEST) for k in canon.n_covered]
    canon["cp_lo"], canon["cp_hi"] = [c[0] for c in cp], [c[1] for c in cp]
    canon.drop(columns="partition").to_csv(TAB / "conformal_canonical.csv", index=False)
    rep = D[D.partition > 0]
    rep.to_csv(TAB / "conformal_repartition_runs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    keys = ["family", "predictor", "observable", "method", "alpha", "seed", "trivial"]
    S = rep.groupby(keys).agg(cov_pw=("cov_pw", "mean"), cov_pw_sd=("cov_pw", "std"), cov_sim=("cov_sim", "mean"),
                              cov_sim_sd=("cov_sim", "std"), width_norm=("width_norm", "mean"), score=("score", "mean")).reset_index()
    S.to_csv(TAB / "conformal_repartition_summary.csv", index=False)
    # code-validity check (Amendment 5 / plan 4.3): simultaneous methods, non-trivial pairs
    V = S[S.method.isin(["sc_sim", "mc_sim", "cqr_sim"]) & ~S.trivial & S.predictor.isin(["fno_p", "fno_q"])].copy()
    V["target"] = [C.rank_k(N_CAL, a) / (N_CAL + 1) for a in V.alpha]
    kk = [C.rank_k(N_CAL, a) for a in V.alpha]
    V["beta_sd"] = [np.sqrt(k * (N_CAL + 1 - k) / ((N_CAL + 1) ** 2 * (N_CAL + 2))) for k in kk]
    V["mean_dev_pp"] = 100 * (V.cov_sim - V.target).abs()
    V["sd_ratio"] = V.cov_sim_sd / V.beta_sd
    V["pass"] = (V.mean_dev_pp <= 2.0) & (V.sd_ratio >= 1 / 1.5) & (V.sd_ratio <= 1.5)
    V.to_csv(TAB / "conformal_validity_check.csv", index=False)
    say(f"validity check on {len(V)} (family, observable, method, alpha, seed) cells: {int(V['pass'].sum())} pass; "
        f"max mean deviation {V.mean_dev_pp.max():.2f} pp; sd ratio range {V.sd_ratio.min():.2f} to {V.sd_ratio.max():.2f}")
    ok &= bool(V["pass"].all())
    h = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
    say("first look, horizon observable, alpha 0.1, mean over seeds. canonical cov_sim / re-partition mean cov_sim | cov_pw:")
    for fam in FAMILIES:
        for m in PRIMARY:
            c = canon[(canon.family == fam) & (canon.observable == h[fam]) & (canon.alpha == 0.1) & (canon.method == m) & (canon.predictor == label("fno_p", m))]
            r = S[(S.family == fam) & (S.observable == h[fam]) & (S.alpha == 0.1) & (S.method == m) & (S.predictor == label("fno_p", m))]
            say(f"  {fam} {h[fam]} {m}: canonical {c.cov_sim.mean():.3f} / repart {r.cov_sim.mean():.3f} | pointwise {c.cov_pw.mean():.3f} / {r.cov_pw.mean():.3f}; width_norm {c.width_norm.mean():.2f}")
    for f in ("conformal_canonical.csv", "conformal_repartition_runs.csv.gz", "conformal_repartition_summary.csv"):
        say(f"sha256 {f}: {hashlib.sha256((TAB / f).read_bytes()).hexdigest()[:16]}")
    say(f"total {(time.time() - t0) / 60:.1f} min")
    say("STEP 4.3 CHECKS " + ("PASS" if ok else "FAIL"))
    (LOGD / "step43_checks.txt").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
