"""Shift evaluation of conformal and heuristic intervals (steps 5.2 and 5.3; Amendment 6 sections 3 to 5).

Conformal: stored Phase 4 parameters (201 partitions x 10 seeds x 4 observables), applied without recalibration.
Heuristic: rebuilt from saved predictions with the Phase 4 rules (no rescaling); interval arrays are written to
data/predictions/intervals/shift/<family>/. Run from the repo root, e.g.
  PYTHONPATH=src python phases/phase5_shift/step5_shift_eval.py --sets test,S2,S2N18 --tag step52
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from uncertainty import conformal as C, heuristics as H
from shift_audit import apply as A, p5data

OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
METHODS = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
HMETHODS = ("ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "quantile_head_sorted", "gp")
NS, NP = 10, 201
LABEL = {"test": "S1", "S2": "S2", "S2N18": "S2N18", "S3": "S3", "S4a": "S4a", "S4b": "S4b"}
SET_INDEX = {"test": 0, "S2": 1, "S2N18": 2, "S3": 3, "S4a": 4, "S4b": 5}
FAMILY_ID = {"tfim": 0, "lfim": 1, "xxz": 2}
TAB = Path("results/phase5/tables")
OUTI = Path("data/predictions/intervals/shift")


def layout(set_name):
    """(columns of the 201-point grid that are evaluated, evaluation windows relative to them)."""
    if set_name == "test":
        return slice(101, 201), {"s1": slice(0, 100)}
    return slice(0, 201), {"w5": slice(0, 101), "w10": slice(101, 201)}


def group_rows(set_name, N):
    g = {"all": np.arange(len(N))}
    if set_name == "S2":
        for k in (14, 16):
            g[f"N{k}"] = np.where(np.asarray(N) == k)[0]
    return g


def rows_of(set_name, rows, zt, p):
    """S1: the `test` rows of partition p that are not calibration members (pool index >= 240)."""
    if set_name != "test":
        return rows
    t = zt[p]
    return np.sort(t[t >= 240] - 240)


def row_stats(y, lo, hi, a, wins):
    ins = (y >= lo) & (y <= hi)
    w = hi - lo
    sc = w + (2.0 / a) * (np.maximum(lo - y, 0.0) + np.maximum(y - hi, 0.0))
    st = {}
    for name, sl in wins.items():
        i = ins[:, sl]
        st[name] = (i.sum(axis=1), i.all(axis=1), w[:, sl].sum(axis=1), sc[:, sl].sum(axis=1), i.shape[1])
    return st, ins


def agg(st, w, rows, rm):
    cnt, trj, ws, ss, Tw = st[w]
    npts = len(rows) * Tw
    return (cnt[rows].sum() / npts, trj[rows].mean(),
            (ws[rows].sum() / npts) / rm if rm > 1e-8 else np.nan, ss[rows].sum() / npts)


def eval_conformal(fam, set_name, lab, zt, stores, out, nseeds, nparts):
    label = LABEL[set_name]
    cols, wins = layout(set_name)
    y = lab["obs"].astype(np.float64)[:, cols, :]
    Tc = y.shape[1]
    groups = group_rows(set_name, lab["N"])
    arrs, nn = {}, {}
    for g, r in groups.items():
        for w, sl in wins.items():
            out[f"conf|{label}|{g}|{w}"] = arrs[(g, w)] = np.full((4, len(METHODS), 2, NS, NP, 4), np.nan)
            out[f"nconf|{label}|{g}|{w}"] = nn[(g, w)] = np.zeros(NP, dtype=np.int64)
            out[f"rms|{label}|{g}|{w}"] = np.sqrt(np.mean(y[r][:, sl, :] ** 2, axis=(0, 1)))
    rms = {(g, w): out[f"rms|{label}|{g}|{w}"] for g in groups for w in wins}
    tcov = out[f"tcov|{label}"] = np.zeros((4, len(METHODS), 2, NS, 2, Tc))
    allrows = groups["all"]
    for s in range(nseeds):
        P = p5data.load_p5(fam, "fno_p", s, set_name)
        Q = p5data.load_p5(fam, "fno_q", s, set_name)
        for o in range(4):
            yh, qq, yo = P["point"][:, cols, o], Q["q"][:, cols, :, o], y[:, :, o]
            for ai, a in enumerate(ALPHAS):
                ql, qh = H.quantile_interval(qq, p5data.FNO_Q_LEVELS, a)
                for mi, m in enumerate(METHODS):
                    Z = stores[(m, a)]
                    for p in range(nparts):
                        pp = A.slice_params(Z, p, s, o, 201)
                        pc = {"kind": pp["kind"], "q": pp["q"][cols], "sigma": pp["sigma"][cols]}
                        lo, hi = C.apply_band(pc, qlo=ql, qhi=qh) if m.startswith("cqr") else C.apply_band(pc, yhat=yh)
                        st, ins = row_stats(yo, lo, hi, a, wins)
                        for g, gr in groups.items():
                            rows = rows_of(set_name, gr, zt, p)
                            for w in wins:
                                arrs[(g, w)][o, mi, ai, s, p] = agg(st, w, rows, rms[(g, w)][o])
                                nn[(g, w)][p] = len(rows)
                        tc = ins[rows_of(set_name, allrows, zt, p)].mean(axis=0)
                        if p == 0:
                            tcov[o, mi, ai, s, 0] = tc
                        else:
                            tcov[o, mi, ai, s, 1] += tc
    tcov[..., 1, :] /= max(nparts - 1, 1)


def build_heuristics(fam, set_name):
    rng = np.random.default_rng(np.random.SeedSequence(20261126, spawn_key=(5, FAMILY_ID[fam], 1, SET_INDEX[set_name])))
    preds = np.stack([p5data.load_p5(fam, "fno_p", s, set_name)["point"] for s in range(NS)])
    em, es = H.ensemble_draws(preds, 5, 20, rng)
    D = [p5data.load_p5(fam, "fno_d", s, set_name) for s in range(NS)]
    Qs = [p5data.load_p5(fam, "fno_q", s, set_name) for s in range(NS)]
    G = p5data.load_p5(fam, "gp", 0, set_name)
    res = {}
    for a in ALPHAS:
        res[("ensemble", a)] = H.gaussian_interval(em, es, a)
        res[("mcdrop_gauss", a)] = tuple(np.stack(x) for x in zip(*[H.gaussian_interval(d["point"], d["std"], a) for d in D]))
        res[("mcdrop_quant", a)] = tuple(np.stack(x) for x in zip(*[H.quantile_interval(d["q"], p5data.FNO_D_LEVELS, a) for d in D]))
        raw = tuple(np.stack(x) for x in zip(*[H.quantile_interval(q["q"], p5data.FNO_Q_LEVELS, a) for q in Qs]))
        res[("quantile_head", a)] = raw
        res[("quantile_head_sorted", a)] = (np.minimum(raw[0], raw[1]), np.maximum(raw[0], raw[1]))
        lo, hi = H.gaussian_interval(G["point"], G["std"], a)
        res[("gp", a)] = (lo[None], hi[None])
    return res


def eval_heuristics(fam, set_name, lab, res, out, save):
    label = LABEL[set_name]
    cols, wins = layout(set_name)
    y = lab["obs"].astype(np.float64)[:, cols, :]
    groups = group_rows(set_name, lab["N"])
    for g, r in groups.items():
        for w in wins:
            out[f"nheur|{label}|{g}|{w}"] = np.int64(len(r))
    cross = out[f"cross|{label}"] = np.zeros((4, 2, NS))
    for (m, a), (lo, hi) in res.items():
        ai, R = ALPHAS.index(a), lo.shape[0]
        harr = {(g, w): out.setdefault(f"heur|{label}|{g}|{w}|{m}", np.full((4, 2, R, 4), np.nan))
                for g in groups for w in wins}
        htc = out.setdefault(f"hcov|{label}|{m}", np.full((4, 2, R, y.shape[1]), np.nan))
        for o in range(4):
            for r in range(R):
                st, ins = row_stats(y[:, :, o], lo[r][:, cols, o], hi[r][:, cols, o], a, wins)
                for g, gr in groups.items():
                    for w in wins:
                        harr[(g, w)][o, ai, r] = agg(st, w, gr, float(out[f"rms|{label}|{g}|{w}"][o]))
                htc[o, ai, r] = ins.mean(axis=0)
                if m == "quantile_head":
                    cross[o, ai, r] = np.mean(lo[r][:, cols, o] > hi[r][:, cols, o])
        if save:
            np.savez(OUTI / fam / f"heuristic_{m}_{label}_{A.atag(a)}.npz", lo=lo[:, :, cols, :].astype(np.float32),
                     hi=hi[:, :, cols, :].astype(np.float32), alpha=a, method=m, family=fam, set=label, t_start=cols.start)


def run_family(args):
    fam, sets, tag, nseeds, nparts, save = args
    t0 = time.time()
    stores = {(m, a): A.load_store(fam, m, a) for m in METHODS for a in ALPHAS}
    zt = np.load(f"data/predictions/intervals/{fam}/conformal_partitions.npz")["test"]
    out = {}
    for set_name in sets:
        lab = p5data.load_labels_p5(fam, set_name)
        eval_conformal(fam, set_name, lab, zt, stores, out, nseeds, nparts)
        print(f"[{fam}] {LABEL[set_name]} conformal done {time.time() - t0:.0f}s", flush=True)
        eval_heuristics(fam, set_name, lab, build_heuristics(fam, set_name), out, save)
        print(f"[{fam}] {LABEL[set_name]} heuristics done {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(TAB / f"shift_runs_{fam}_{tag}.npz", **out)
    return fam, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--families", default="tfim,lfim,xxz")
    ap.add_argument("--quick", action="store_true", help="1 seed, 3 partitions, no interval files")
    a = ap.parse_args()
    sets, fams = a.sets.split(","), a.families.split(",")
    job = [(f, sets, a.tag, 1 if a.quick else NS, 3 if a.quick else NP, not a.quick) for f in fams]
    with Pool(len(job)) as pool:
        for fam, sec in pool.imap_unordered(run_family, job):
            print(f"{fam}: finished in {sec:.0f}s")
