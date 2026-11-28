"""Step 5.5 part 3: Phase 6 interface readiness. Reads stored parameters and shift-set heuristic arrays only; no inference."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from shift_audit import apply as A
from uncertainty import conformal as C

ROOT = Path("data/predictions/intervals")
OUT = Path("results/phase5/tables")
FAMS = ("tfim", "lfim", "xxz")
HI = {"tfim": 0, "lfim": 0, "xxz": 2}
T = 201
rng = np.random.default_rng(0)
rows, fails = [], []


def rec(kind, fam, name, ok, **kw):
    rows.append(dict(kind=kind, family=fam, item=name, ok=bool(ok), **kw))
    if not ok:
        fails.append((kind, fam, name, kw))


# A. conformal stores -> apply_band at T = 201 (compound window columns 101..200)
for fam in FAMS:
    files = sorted((ROOT / fam).glob("conformal_*_*_a*.npz"))
    for f in files:
        m = re.match(r"conformal_(fno_p|fno_q)_(.+)_(a\d{3})\.npz", f.name)
        if not m:
            continue
        pred, meth, at = m.groups()
        Z = C.load_params(f)
        q = np.asarray(Z["q"])
        phase5 = meth in ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
        shp_ok = q.ndim == 4 and q.shape[0] == 201 and (q.shape[-1] == 101 or not phase5)
        fin = bool(np.isfinite(q).all())
        worst_ptp, hl_ok, lohi_ok, shape_ok = 0.0, True, True, True
        for part in (0, 200):
            for seed in (0, q.shape[1] - 1):
                for obs in range(q.shape[2]):
                    n = 6
                    if meth.startswith("cqr"):
                        ql, qh = -np.ones((n, T)), np.ones((n, T))
                        lo, hi = A.band_from_store(Z, part, seed, obs, T, qlo=ql, qhi=qh)
                    else:
                        yh = rng.normal(size=(n, T))
                        lo, hi = A.band_from_store(Z, part, seed, obs, T, yhat=yh)
                    shape_ok &= lo.shape == (n, T) and hi.shape == (n, T)
                    lohi_ok &= bool(np.isfinite(lo).all() and np.isfinite(hi).all() and (hi >= lo).all())
                    w = (hi - lo)[:, 100:]
                    worst_ptp = max(worst_ptp, float(np.ptp(w, axis=1).max()))
        rec("conformal" if phase5 else "conformal_other", fam, f"{meth}|{at}", shp_ok and fin and shape_ok and lohi_ok and worst_ptp < 1e-6,
            kind_param=str(Z["kind"]), q_shape=str(q.shape), finite=fin, band_shape_ok=shape_ok, lo_le_hi=lohi_ok, max_width_ptp_after_tau5=worst_ptp)

# B. heuristic arrays on shift sets
ns = {}
for fam in FAMS:
    for f in sorted((ROOT / "shift" / fam).glob("heuristic_*.npz")):
        m = re.match(r"heuristic_(.+)_(S1|S2N18|S2|S3|S4a|S4b)_(a\d{3})\.npz", f.name)
        if not m:
            rec("heuristic", fam, f.name, False, why="name not parsed")
            continue
        meth, lab, at = m.groups()
        z = np.load(f)
        lo, hi, t0 = z["lo"], z["hi"], int(z["t_start"])
        K, n, Tn, no = lo.shape
        o = HI[fam]
        fin = bool(np.isfinite(lo[..., o]).all() and np.isfinite(hi[..., o]).all())
        crossed = float((lo[..., o] > hi[..., o]).mean())
        ns.setdefault((fam, lab), set()).add(n)
        rec("heuristic", fam, f"{meth}|{lab}|{at}", lo.shape == hi.shape and t0 + Tn == T and no == 4 and fin,
            K=K, n=n, T=Tn, t_start=t0, finite_horizon_obs=fin, crossed_share=crossed)
for (fam, lab), s in ns.items():
    rec("heuristic_n", fam, lab, len(s) == 1, n_values=str(sorted(s)))

R = pd.DataFrame(rows)
R.to_csv(OUT / "phase6_interface_check.csv", index=False)
summ = R.groupby("kind").agg(items=("ok", "size"), passed=("ok", "sum"))
print(summ)
h = R[R.kind == "heuristic"]
print("heuristic K by method:", h.assign(method=h.item.str.split("|").str[0]).groupby("method").K.unique().to_dict())
print("heuristic sets (n, T, t_start):", h.groupby(h.item.str.split("|").str[1])[["n", "T", "t_start"]].agg(lambda s: sorted(set(s))).to_dict("index"))
cs = h.assign(method=h.item.str.split("|").str[0]).groupby("method").crossed_share.max()
print("max crossed share by method:\n", cs.round(4).to_string())
md = ["# Phase 6 interface readiness (Phase 5)\n",
      f"- conformal parameter stores checked: {int((R.kind == 'conformal').sum())}, all pass: {bool(R[R.kind == 'conformal'].ok.all())}",
      f"- heuristic arrays checked: {int((R.kind == 'heuristic').sum())}, all pass: {bool(R[R.kind == 'heuristic'].ok.all())}",
      "- compound-window bands are built at T=201 from stores of 101 points, extended by repeating the last element (`shift_audit.apply.extend_last`); columns 101-200 are the tau in (5,10] window.",
      "- band width is constant over columns 100-200 for every store (max range reported in the CSV).",
      "- heuristic arrays have t_start + T = 201 (S1 stored for columns 101-200, the other sets for the full 201 grid).",
      "- crossed-band shares are descriptive; Phase 6 sorts or clips as its own design fixes.",
      "- this is an interface check; no coverage claim is made from it.\n"]
Path("results/phase5/supplement/phase6_readiness.md").write_text("\n".join(md) + "\n")
if fails:
    print("FAIL:", len(fails))
    for x in fails[:15]:
        print(" ", x)
    sys.exit(1)
print("PHASE 6 INTERFACE CHECK: PASS")
