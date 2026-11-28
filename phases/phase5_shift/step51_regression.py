"""Step 5.1 regression test: the Phase 5 apply path on ID `test` (tau <= 5) must reproduce the locked Phase 4
canonical coverage (results/phase4/tables/conformal_canonical.csv) to 1e-12. Also checks the partition file layout."""
import sys

import numpy as np
import pandas as pd

from uncertainty import heuristics as H
from shift_audit import apply as A, p5data

OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
METHODS = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
TOL = 1e-12
lines = []


def log(s):
    print(s)
    lines.append(s)


ok = True
ref = pd.read_csv("results/phase4/tables/conformal_canonical.csv")
log("conformal_canonical.csv columns: " + ",".join(ref.columns))
if "partition" in ref.columns:
    ref = ref[ref["partition"] == 0]
ref = ref[ref["method"].isin(METHODS)]
if "predictor" in ref.columns:
    ref = ref[ref["predictor"].isin(["fno_p", "fno_q"])]
ref = ref.assign(alpha_r=ref["alpha"].round(3))
idx = {(r.family, r.observable, r.method, r.alpha_r, int(r.seed)): r for r in ref.itertuples(index=False)}
log(f"reference rows: {len(idx)} (expected 1440)")
ok = ok and len(idx) == 1440

for fam in p5data.FAMILIES:
    z = np.load(f"data/predictions/intervals/{fam}/conformal_partitions.npz")
    row0 = np.array_equal(z["cal"][0], np.arange(240)) and np.array_equal(z["test"][0], np.arange(240, 960))
    cover = all(np.array_equal(np.sort(np.r_[z["cal"][r], z["test"][r]]), np.arange(960)) for r in range(201))
    log(f"{fam}: partition row 0 = ccal then test: {row0}; every row partitions the 960-pool: {cover}")
    ok = ok and row0 and cover

n = missing = 0
maxd = maxw = 0.0
bad = []
for fam in p5data.FAMILIES:
    Y = p5data.load_labels_p5(fam, "test")["obs"][:, :101].astype(np.float64)
    stores = {(m, a): A.load_store(fam, m, a) for m in METHODS for a in ALPHAS}
    for s in range(10):
        P = p5data.load_p5(fam, "fno_p", s, "test")
        Q = p5data.load_p5(fam, "fno_q", s, "test")
        for o, on in enumerate(OBS):
            y, yh, qq = Y[:, :, o], P["point"][:, :101, o], Q["q"][:, :101, :, o]
            rms = float(np.sqrt(np.mean(y ** 2)))
            for a in ALPHAS:
                ql, qh = H.quantile_interval(qq, p5data.FNO_Q_LEVELS, a)
                for m in METHODS:
                    Z = stores[(m, a)]
                    if m.startswith("cqr"):
                        lo, hi = A.band_from_store(Z, 0, s, o, 101, qlo=ql, qhi=qh)
                    else:
                        lo, hi = A.band_from_store(Z, 0, s, o, 101, yhat=yh)
                    ins = (y >= lo) & (y <= hi)
                    tr = ins.all(axis=1)
                    r = idx.get((fam, on, m, round(a, 3), s))
                    if r is None:
                        missing += 1
                        continue
                    d = max(abs(ins.mean() - r.cov_pw), abs(tr.mean() - r.cov_sim))
                    if "n_covered" in ref.columns and int(tr.sum()) != int(r.n_covered):
                        d = max(d, 1.0)
                    if "width_norm" in ref.columns and rms > 1e-8 and np.isfinite(r.width_norm):
                        maxw = max(maxw, abs(float(np.mean(hi - lo)) / rms - r.width_norm))
                    maxd = max(maxd, d)
                    n += 1
                    if d > TOL:
                        bad.append((fam, on, m, a, s, d))
log(f"compared rows: {n}; missing in reference: {missing}")
log(f"max |difference| in coverage (pointwise, simultaneous, n_covered): {maxd:.3e} (tolerance {TOL:.0e})")
log(f"max |difference| in width_norm (informational, RMS definition may differ): {maxw:.3e}")
if bad:
    log(f"first mismatches: {bad[:5]}")
ok = ok and n == 1440 and missing == 0 and maxd <= TOL
log("REGRESSION " + ("PASS" if ok else "FAIL"))
open("results/phase5/logs/regression_test.txt", "w").write("\n".join(lines) + "\n")
sys.exit(0 if ok else 1)
