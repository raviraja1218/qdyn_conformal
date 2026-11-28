"""Step 5.1 pilot code test: the Phase 5 modules run end to end on pilot predictions only (never invented data)."""
import sys

import numpy as np

from uncertainty import conformal as C
from shift_audit import aci as I, apply as A, conditional as K, p5data, weighted as W

HORIZON = {"tfim": 0, "lfim": 0, "xxz": 2}
ok = True
out = []


def check(name, cond):
    global ok
    ok = ok and bool(cond)
    line = f"{'PASS' if cond else 'FAIL'}  {name}"
    print(line)
    out.append(line)


for fam in p5data.FAMILIES:
    o = HORIZON[fam]
    c = p5data.load_p5(fam, "fno_p", 0, "pilot", "ccal")
    t = p5data.load_p5(fam, "fno_p", 0, "pilot", "test")
    yc, hc, yt, ht = c["y"][:, :, o], c["point"][:, :, o], t["y"][:, :, o], t["point"][:, :, o]
    check(f"{fam}: pilot shapes cal {yc.shape} test {yt.shape}", yc.shape[1] == 101 and yt.shape[1] == 101)

    p = C.fit_band("sc_sim", 0.1, yc, hc)
    Z = {"kind": p["kind"], "q": np.asarray(p["q"])[None, None, None, :], "sigma": np.zeros(0)}
    lo, hi = A.band_from_store(Z, 0, 0, 0, 101, yhat=ht)
    lo2, hi2 = C.apply_band(p, yhat=ht)
    check(f"{fam}: store-format band equals apply_band", np.array_equal(lo, lo2) and np.array_equal(hi, hi2))

    cc = p5data.load_covariates(fam, "pilot", "ccal")
    ct = p5data.load_covariates(fam, "pilot", "test")
    wc, wt = W.density_ratio_weights(W.param_features(fam, cc["params"]), W.param_features(fam, ct["params"]))
    sc = np.abs(yc - hc).max(axis=1)
    q = W.weighted_quantile(sc, wc, wt, 0.1)
    check(f"{fam}: weighted radii shape {q.shape}, no NaN, ESS {W.effective_sample_size(wc):.1f}",
          q.shape == (len(yt),) and not np.isnan(q).any())
    unit = W.weighted_quantile(sc, np.ones(len(sc)), np.ones(len(yt)), 0.1)
    check(f"{fam}: unit weights reproduce the rank rule", np.all(unit == C.conformal_quantile(sc, 0.1)))

    cal = np.abs(yc - hc)
    for mode in ("cross", "traj"):
        r = I.aci_run(yt, ht, cal, 0.1, 0.05, mode)
        check(f"{fam}: ACI {mode} covered {r['covered'].shape}, miss rate {1 - r['covered'].mean():.3f}",
              r["covered"].shape == yt.shape and np.isfinite(r["alpha_path"]).all())
        r0 = I.aci_run(yt, ht, cal, 0.1, 0.0, mode)
        check(f"{fam}: ACI {mode} gamma 0 equals the fixed SC-pw radius", np.all(r0["radius"] == C.conformal_quantile(cal, 0.1)))

    pb = K.phase_bin(fam, ct["params"])
    check(f"{fam}: phase bins in 0..2, counts {np.bincount(pb, minlength=3).tolist()}", pb.min() >= 0 and pb.max() <= 2)
    ins = ((yt >= lo) & (yt <= hi)).all(axis=1).astype(float)
    r = K.cell_bootstrap(ct["cell"], ins, np.ones_like(ins), lambda x: x[:, 0] - 0.9, n_boot=200, seed=1)
    check(f"{fam}: cell bootstrap on {r['n_cells']} pilot cells, estimate {r['estimate']:.3f}", np.isfinite(r["estimate"]))

out.append("PILOT CODE TEST " + ("PASS" if ok else "FAIL"))
print(out[-1])
open("results/phase5/logs/code_test_pilot.txt", "w").write("\n".join(out) + "\n")
sys.exit(0 if ok else 1)
