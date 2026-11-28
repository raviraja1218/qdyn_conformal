"""Step 4.1 items 4-5: pipeline code test on the PILOT predictions, and the pilot re-partition test.

Pilot pool = pilot `ccal` + pilot `test` subsets; calibration size = size of pilot ccal;
200 trajectory-level re-partitions (slot 1 seeds); 10 FNO-P / FNO-Q seeds (indices 0-9).
mc_sim scale sigma(t) comes from the pilot `val` subset of the same seed.
Writes results/phase4/tables/pilot_repartition.csv, pilot_heuristics_smoke.csv and
results/phase4/logs/code_test_pilot.txt. Nothing here is a result: the pilot is tiny.
Run from the repo root:  PYTHONPATH=src python phases/phase4_uncertainty/step41_pilot_test.py
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from uncertainty import conformal as C, heuristics as H, metrics as M
from uncertainty.p4data import FAMILIES, FNO_D_LEVELS, FNO_Q_LEVELS, load_p4
from uncertainty.partition import partition_rng, repartition_trajectory
from uncertainty.pipeline import conformal_eval, natural_coverage_key

OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
SEEDS = tuple(range(10))
R = 200
TOL_PP = 5.0
TRIVIAL = {("tfim", "e"), ("lfim", "e"), ("xxz", "e"), ("xxz", "m_z")}
LOG = []


def log(msg):
    print(msg)
    LOG.append(msg)


def pool(fam, variant, seed):
    a, b = load_p4(fam, variant, seed, "pilot", "ccal"), load_p4(fam, variant, seed, "pilot", "test")
    return {k: np.concatenate([a[k], b[k]]) for k in a if k != "ids"}, len(a["ids"])


def heuristics_smoke(fam, rows):
    te = {s: load_p4(fam, "fno_p", s, "pilot", "test") for s in SEEDS}
    y = te[0]["y"]
    n = y.shape[0]
    preds = np.stack([te[s]["point"] for s in SEEDS])  # (10, n, T, 4)
    fd, fq, gp = load_p4(fam, "fno_d", 0, "pilot", "test"), load_p4(fam, "fno_q", 0, "pilot", "test"), load_p4(fam, "gp", 0, "pilot", "test")
    rng = np.random.default_rng(0)
    em, es = H.ensemble_draws(preds, 5, 20, rng)
    ok = True
    for a in ALPHAS:
        for o, name in enumerate(OBS):
            items = {
                "ensemble": [H.gaussian_interval(em[b][:, :, o], es[b][:, :, o], a) for b in range(20)],
                "mcdrop_gauss": [H.gaussian_interval(fd["point"][:, :, o], fd["std"][:, :, o], a)],
                "mcdrop_quant": [H.quantile_interval(fd["q"][:, :, :, o], FNO_D_LEVELS, a)],
                "quantile_head": [H.quantile_interval(fq["q"][:, :, :, o], FNO_Q_LEVELS, a)],
                "gp": [H.gaussian_interval(gp["point"][:, :, o], gp["std"][:, :, o], a)],
            }
            for meth, ivs in items.items():
                for lo, hi in ivs:
                    # raw quantile heads may cross (design: kept raw, crossing fraction reported)
                    order_ok = True if meth == "quantile_head" else bool((lo <= hi).all())
                    ok &= lo.shape == hi.shape == (n, 101) and bool(np.isfinite(lo).all() and np.isfinite(hi).all()) and order_ok
                cov = np.mean([M.coverage_pointwise(y[:, :, o], lo, hi) for lo, hi in ivs])
                cross = np.mean([M.crossed_fraction(lo, hi) for lo, hi in ivs])
                rows.append((fam, name, meth, a, n, round(float(cov), 4), round(float(cross), 5)))
    return ok


def repartition_test(fam, rows, worst):
    acc = defaultdict(list)
    data = {}
    for s in SEEDS:
        P, n_cal0 = pool(fam, "fno_p", s)
        Q, _ = pool(fam, "fno_q", s)
        V = load_p4(fam, "fno_p", s, "pilot", "val")
        data[s] = (P, Q, V)
    n_pool = data[0][0]["y"].shape[0]
    bins = C.time_bins(np.linspace(0, 5, 101))
    for r in range(R):
        ci, ti = repartition_trajectory(n_pool, n_cal0, partition_rng(fam, r, slot=1))
        for s in SEEDS:
            P, Q, V = data[s]
            for o, name in enumerate(OBS):
                sigma = C.sigma_from_val(V["y"][:, :, o], V["point"][:, :, o])
                for a in ALPHAS:
                    res = conformal_eval(a, P["y"][ci, :, o], P["point"][ci, :, o], Q["q"][ci, :, :, o],
                                         P["y"][ti, :, o], P["point"][ti, :, o], Q["q"][ti, :, :, o], sigma, bins)
                    for m, v in res.items():
                        acc[(name, m, a)].append(v[natural_coverage_key(m)])
    n_te = n_pool - n_cal0
    for (name, m, a), v in sorted(acc.items()):
        v = np.array(v)
        target = C.rank_k(n_cal0, a) / (n_cal0 + 1) if m.endswith("sim") else 1 - a
        dev = 100 * abs(v.mean() - target)
        triv = (fam, name) in TRIVIAL
        ok = dev <= TOL_PP
        rows.append((fam, name, m, a, n_cal0, n_te, round(target, 4), round(float(v.mean()), 4), round(float(v.std()), 4),
                     round(dev, 2), triv, ok))
        if not ok and not triv:
            worst.append((fam, name, m, a, round(dev, 2)))


def main():
    out = Path("results/phase4/tables")
    out.mkdir(parents=True, exist_ok=True)
    Path("results/phase4/logs").mkdir(parents=True, exist_ok=True)
    smoke, rep, worst = [], [], []
    for fam in FAMILIES:
        ok = heuristics_smoke(fam, smoke)
        log(f"[{fam}] heuristic intervals: finite, shape (n,101), lo<=hi (raw quantile heads exempt, crossing reported): {'PASS' if ok else 'FAIL'}")
        repartition_test(fam, rep, worst)
        log(f"[{fam}] pilot re-partition done ({R} partitions x {len(SEEDS)} seeds x 4 obs x 2 alpha x 6 methods)")
    with open(out / "pilot_heuristics_smoke.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "observable", "method", "alpha", "n_test", "mean_pointwise_coverage", "crossed_fraction"])
        w.writerows(smoke)
    with open(out / "pilot_repartition.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "observable", "method", "alpha", "n_cal", "n_test", "target", "mean_cov", "sd_cov",
                    "abs_dev_pp", "trivial_pair", "within_5pp"])
        w.writerows(rep)
    for fam in FAMILIES:
        for a in ALPHAS:
            sel = [r for r in rep if r[0] == fam and r[3] == a and not r[10] and r[2] == "sc_sim"]
            log(f"[{fam}] alpha={a} sc_sim mean coverage by observable: " + ", ".join(f"{r[1]}={r[7]} (target {r[6]})" for r in sel))
    log(f"non-trivial rows beyond {TOL_PP} pp of target: {len(worst)}")
    for w_ in worst[:20]:
        log(f"  {w_}")
    log("CODE TEST " + ("PASS" if not worst else "FAIL (inspect rows above; pilot is tiny, so this flags gross bugs only)"))
    Path("results/phase4/logs/code_test_pilot.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
