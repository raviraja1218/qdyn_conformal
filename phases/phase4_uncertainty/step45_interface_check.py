"""Step 4.5b: Phase 5 readiness. apply_band on stored parameters and one shift set (S3) of FNO-P point predictions.
Interface check only: shapes, finiteness and lo <= hi. No labels are read, no coverage or width is computed, and
nothing from this run enters a Phase 4 table. Writes results/phase4/logs/interface_check.txt.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step43_conformal import atag  # noqa: E402
from uncertainty import conformal as C  # noqa: E402
from uncertainty.p4data import FAMILIES, load_interface_points  # noqa: E402

ROOT_I = Path("data/predictions/intervals")
out, ok = [], True
for fam in FAMILIES:
    try:
        pts = load_interface_points(fam, 0)
    except Exception as e:  # report, do not hide
        out.append(f"[{fam}] could not load S3 point predictions: {type(e).__name__}: {e}")
        ok = False
        continue
    for m in ("sc_pw", "mc_pw", "sc_sim", "mc_sim"):
        for a in (0.1, 0.05):
            z = np.load(ROOT_I / fam / f"conformal_fno_p_{m}_{atag(a)}.npz")
            for o in range(4):
                p = {"method": m, "kind": str(z["kind"]), "q": z["q"][0, 0, o],
                     "sigma": z["sigma"][0, o] if m == "mc_sim" else np.ones(101)}
                lo, hi = C.apply_band(p, yhat=pts[:, :, o])
                good = lo.shape == hi.shape == pts[:, :, o].shape and np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all()
                ok &= bool(good)
                if not good:
                    out.append(f"[{fam}] FAIL {m} alpha={a} obs={o}")
    out.append(f"[{fam}] S3 points {pts.shape}: apply_band ran for 4 methods x 2 alpha x 4 observables (shape, finite, lo<=hi checked)")
out.append("INTERFACE CHECK " + ("PASS" if ok else "FAIL"))
Path("results/phase4/logs/interface_check.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
