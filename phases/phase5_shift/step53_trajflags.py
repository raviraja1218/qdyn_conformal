"""Trajectory-level inside flags on the canonical partition, for steps 5.3 and 5.4 (P12). Conformal flags are averaged over the
10 seeds, heuristic flags over their draws/seeds. Window: ID = test tau<=5, S1 = test tau in (5,10], others tau<=5."""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step5_shift_eval as E
from uncertainty import conformal as C, heuristics as H
from shift_audit import apply as A, p5data

TAB = Path("results/phase5/tables")
SETS = (("ID", "test", slice(0, 101)), ("S1", "test", slice(101, 201)), ("S2", "S2", slice(0, 101)),
        ("S2N18", "S2N18", slice(0, 101)), ("S3", "S3", slice(0, 101)), ("S4a", "S4a", slice(0, 101)), ("S4b", "S4b", slice(0, 101)))


def tbin_of(cols):
    c = np.arange(cols.start, cols.stop)
    return np.where(c <= 100, np.minimum(c // 20, 4), 5 + (c - 101) // 20)


def flags(y, lo, hi, tb):
    ins = (y >= lo) & (y <= hi)
    tbc = np.full((len(y), 10), np.nan)
    for b in np.unique(tb):
        tbc[:, b] = ins[:, tb == b].mean(axis=1)
    return ins.all(axis=1).astype(float), ins.mean(axis=1), tbc


def run_family(fam):
    t0 = time.time()
    stores = {(m, a): A.load_store(fam, m, a) for m in E.METHODS for a in E.ALPHAS}
    out, hcache = {}, {}
    for label, set_name, cols in SETS:
        lab, cov = p5data.load_labels_p5(fam, set_name), p5data.load_covariates(fam, set_name)
        y = lab["obs"].astype(np.float64)[:, cols, :]
        n, tb = len(y), tbin_of(cols)
        for k in ("ids", "N", "cell", "kind", "s3_region", "params"):
            out[f"meta|{label}|{k}"] = np.asarray(cov[k])
        P = [p5data.load_p5(fam, "fno_p", s, set_name) for s in range(E.NS)]
        Q = [p5data.load_p5(fam, "fno_q", s, set_name) for s in range(E.NS)]
        acc = {}

        def add(key, o, f, w):
            if key not in acc:
                acc[key] = [np.zeros((4, n)), np.zeros((4, n)), np.zeros((4, n, 10))]
            acc[key][0][o] += f[0] * w
            acc[key][1][o] += f[1] * w
            acc[key][2][o] += f[2] * w

        for s in range(E.NS):
            for o in range(4):
                yh, qq, yo = P[s]["point"][:, cols, o], Q[s]["q"][:, cols, :, o], y[:, :, o]
                for a in E.ALPHAS:
                    ql, qh = H.quantile_interval(qq, p5data.FNO_Q_LEVELS, a)
                    for m in E.METHODS:
                        pp = A.slice_params(stores[(m, a)], 0, s, o, 201)
                        pc = {"kind": pp["kind"], "q": pp["q"][cols], "sigma": pp["sigma"][cols]}
                        lo, hi = C.apply_band(pc, qlo=ql, qhi=qh) if m.startswith("cqr") else C.apply_band(pc, yhat=yh)
                        add((m, a), o, flags(yo, lo, hi, tb), 1.0 / E.NS)
        if set_name not in hcache:
            hcache = {set_name: E.build_heuristics(fam, set_name)} if set_name == "test" else {**hcache}
        res = hcache.get(set_name) or E.build_heuristics(fam, set_name)
        for (m, a), (lo, hi) in res.items():
            R = lo.shape[0]
            for o in range(4):
                for r in range(R):
                    add((m, a), o, flags(y[:, :, o], lo[r][:, cols, o], hi[r][:, cols, o], tb), 1.0 / R)
        for (m, a), v in acc.items():
            out[f"sim|{label}|{m}|{a}"], out[f"pw|{label}|{m}|{a}"], out[f"tb|{label}|{m}|{a}"] = v
        print(f"[{fam}] {label} done {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(TAB / f"traj_flags_{fam}.npz", **out)
    return fam, time.time() - t0


if __name__ == "__main__":
    with Pool(3) as pool:
        for fam, sec in pool.imap_unordered(run_family, ["tfim", "lfim", "xxz"]):
            print(f"{fam}: finished in {sec:.0f}s")
