"""Step 4.2: heuristic intervals on the canonical `test` set (Amendment 5, section 6).

Builds ensemble, MC-dropout (Gaussian and quantile), raw FNO-Q quantile-head and GP intervals at
alpha 0.1 and 0.05 for every family, saves them (float32) under data/predictions/intervals/<family>/,
then computes ALL tables by reading the saved files back (so every number regenerates from files).
No rescaling, no repair; the sorted-heads row for FNO-Q is a sensitivity row computed at evaluation.
Run from the repo root:  PYTHONPATH=src python phases/phase4_uncertainty/step42_heuristics.py
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty import heuristics as H, metrics as M
from uncertainty.p4data import FAMILIES, FNO_D_LEVELS, FNO_Q_LEVELS, load_p4
from uncertainty.partition import FAMILY_ID, MASTER_SEED

OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
SEEDS = tuple(range(10))
B, N_MEM = 20, 5
TRIVIAL = {("tfim", "e"), ("lfim", "e"), ("xxz", "e"), ("xxz", "m_z")}
SAVED = ("ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "gp")
EVAL_METHODS = SAVED + ("quantile_head_sorted",)
ROOT_I = Path("data/predictions/intervals")
TAB, LOGD = Path("results/phase4/tables"), Path("results/phase4/logs")
LOG = []


def log(msg):
    print(msg)
    LOG.append(msg)


def atag(a):
    return f"a{int(round(a * 1000)):03d}"


def ens_rng(fam):  # slot 2 = ensemble draws (slot 0 = re-partitions, slot 1 = pilot code tests)
    return np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(4, FAMILY_ID[fam], 2, 0)))


def _quant(qs, levels, a):
    lo = np.empty((len(qs),) + qs[0].shape[:2] + (4,))
    hi = np.empty_like(lo)
    for s, q in enumerate(qs):
        for o in range(4):
            lo[s, :, :, o], hi[s, :, :, o] = H.quantile_interval(q[:, :, :, o], levels, a)
    return lo, hi


def build(fam):
    P = [load_p4(fam, "fno_p", s, "test") for s in SEEDS]
    D = [load_p4(fam, "fno_d", s, "test") for s in SEEDS]
    Q = [load_p4(fam, "fno_q", s, "test") for s in SEEDS]
    G = load_p4(fam, "gp", 0, "test")
    em, es = H.ensemble_draws(np.stack([p["point"] for p in P]), N_MEM, B, ens_rng(fam))
    dm, ds = np.stack([d["point"] for d in D]), np.stack([d["std"] for d in D])
    out = {}
    for a in ALPHAS:
        out[("ensemble", a)] = H.gaussian_interval(em, es, a)
        out[("mcdrop_gauss", a)] = H.gaussian_interval(dm, ds, a)
        out[("mcdrop_quant", a)] = _quant([d["q"] for d in D], FNO_D_LEVELS, a)
        out[("quantile_head", a)] = _quant([q["q"] for q in Q], FNO_Q_LEVELS, a)
        out[("gp", a)] = H.gaussian_interval(G["point"][None], G["std"][None], a)
    return out, P[0]["y"]


def save(fam, out):
    d = ROOT_I / fam
    d.mkdir(parents=True, exist_ok=True)
    man = []
    for (m, a), (lo, hi) in out.items():
        p = d / f"heuristic_{m}_{atag(a)}.npz"
        np.savez(p, lo=lo.astype(np.float32), hi=hi.astype(np.float32), alpha=a, method=m, family=fam)
        man.append((fam, m, a, str(p), lo.shape[0], hashlib.sha256(p.read_bytes()).hexdigest()))
    return man


def evaluate(fam, y):
    rows = []
    rms = {o: float(np.sqrt(np.mean(y[:, :, i] ** 2))) for i, o in enumerate(OBS)}
    for m in EVAL_METHODS:
        for a in ALPHAS:
            z = np.load(ROOT_I / fam / f"heuristic_{'quantile_head' if m.endswith('sorted') else m}_{atag(a)}.npz")
            LO, HI = z["lo"].astype(np.float64), z["hi"].astype(np.float64)
            for r in range(LO.shape[0]):
                for i, o in enumerate(OBS):
                    lo, hi, yo = LO[r, :, :, i], HI[r, :, :, i], y[:, :, i]
                    if m.endswith("sorted"):
                        lo, hi = M.rearrange(lo, hi)
                    s_lo, s_hi = M.rearrange(lo, hi)  # score on ordered intervals for every method
                    w = M.mean_width_valid(lo, hi)
                    rows.append(dict(family=fam, observable=o, method=m, alpha=a, run=r, trivial=(fam, o) in TRIVIAL,
                                     cov_pw=M.coverage_pointwise(yo, lo, hi), cov_sim=M.coverage_simultaneous(yo, lo, hi),
                                     width=w, width_norm=(w / rms[o] if rms[o] > 1e-8 else np.nan),
                                     score=M.interval_score(yo, s_lo, s_hi, a), crossed=M.crossed_fraction(lo, hi)))
    return pd.DataFrame(rows)


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    LOGD.mkdir(parents=True, exist_ok=True)
    man, runs, ok = [], [], True
    for fam in FAMILIES:
        out, y = build(fam)
        out2, _ = build(fam)  # determinism: rebuilding must give identical arrays
        same = all(np.array_equal(out[k][0], out2[k][0]) and np.array_equal(out[k][1], out2[k][1]) for k in out)
        ok &= same
        bad = [(m, a) for (m, a), (lo, hi) in out.items()
               if not (np.isfinite(lo).all() and np.isfinite(hi).all()) or (m != "quantile_head" and (lo > hi).any())]
        ok &= not bad
        log(f"[{fam}] built {len(out)} interval sets; rebuild identical: {same}; non-finite or lo>hi (raw heads exempt): {bad or 'none'}")
        man += save(fam, out)
        runs.append(evaluate(fam, y))
    R = pd.concat(runs, ignore_index=True)
    R2 = pd.concat([evaluate(f, load_p4(f, "fno_p", 0, "test")["y"]) for f in FAMILIES], ignore_index=True)
    regen = R.equals(R2)
    ok &= regen
    log(f"tables regenerate identically from the saved files: {regen}")
    R.to_csv(TAB / "heuristic_coverage_runs.csv", index=False)
    pd.DataFrame(man, columns=["family", "method", "alpha", "file", "n_runs", "sha256"]).to_csv(TAB / "heuristic_interval_manifest.csv", index=False)
    g = R.groupby(["family", "observable", "method", "alpha"])
    S = g.agg(n_runs=("run", "size"), trivial=("trivial", "first"), cov_pw=("cov_pw", "mean"), cov_pw_sd=("cov_pw", "std"),
              cov_sim=("cov_sim", "mean"), cov_sim_sd=("cov_sim", "std"), width_norm=("width_norm", "mean"),
              score=("score", "mean"), crossed=("crossed", "mean")).reset_index()
    S["miss_3pp"] = (S["cov_pw"] - (1 - S["alpha"])).abs() > 0.03
    S.to_csv(TAB / "heuristic_coverage.csv", index=False)
    cells = len(S)
    exp = len(FAMILIES) * len(OBS) * len(EVAL_METHODS) * len(ALPHAS)
    ok &= cells == exp
    nan_cov = int(R[["cov_pw", "cov_sim", "score"]].isna().sum().sum())
    ok &= nan_cov == 0
    log(f"cells: {cells} (expected {exp}); NaN in coverage/score columns: {nan_cov}")
    h = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
    log("first look, horizon observable, alpha 0.1, mean pointwise / simultaneous coverage over runs:")
    for fam in FAMILIES:
        t = S[(S.family == fam) & (S.observable == h[fam]) & (S.alpha == 0.1)]
        log(f"  {fam} {h[fam]}: " + "; ".join(f"{r.method} {r.cov_pw:.3f}/{r.cov_sim:.3f}" for r in t.itertuples()))
    log("STEP 4.2 CHECKS " + ("PASS" if ok else "FAIL"))
    (LOGD / "step42_checks.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
