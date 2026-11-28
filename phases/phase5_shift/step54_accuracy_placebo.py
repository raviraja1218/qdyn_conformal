"""Step 5.4, last part: H3 accuracy component (per-seed pooled relative error, Amendment 3 A1), regression against the locked
accuracy table, and a post hoc placebo supplement (1000 draws)."""
from pathlib import Path

import numpy as np
import pandas as pd

from shift_audit import conditional as K, p5data

TAB = Path("results/phase5/tables")
FAMS = ("tfim", "lfim", "xxz")
FID = {"tfim": 0, "lfim": 1, "xxz": 2}
OBS = ("m_z", "m_x", "c_zz", "e")
HI = {"tfim": 0, "lfim": 0, "xxz": 2}
# (label, set, window columns, N filter, locked-table set name, locked-table window)
GR = (("ID", "test", slice(0, 101), None, "test", "<=5"), ("S1", "test", slice(101, 201), None, "test", "5-10"),
      ("S2", "S2", slice(0, 101), None, None, None), ("S2_N14", "S2", slice(0, 101), 14, "S2_N14", "<=5"),
      ("S2_N16", "S2", slice(0, 101), 16, "S2_N16", "<=5"), ("S2N18", "S2N18", slice(0, 101), None, "S2_N18", "<=5"),
      ("S3", "S3", slice(0, 101), None, "S3", "<=5"), ("S4a", "S4a", slice(0, 101), None, "S4a", "<=5"),
      ("S4b", "S4b", slice(0, 101), None, "S4b", "<=5"))


def relerr(point, y, cols, mask):
    p, t = point[mask][:, cols, :].astype(np.float64), y[mask][:, cols, :].astype(np.float64)
    sd, sy = ((p - t) ** 2).sum((0, 1)), (t ** 2).sum((0, 1))
    rms = np.sqrt(sy / (t.shape[0] * t.shape[1]))
    return np.where(rms < 1e-8, np.nan, np.sqrt(sd / np.maximum(sy, 1e-300)))


rows = []
for fam in FAMS:
    for label, set_name, cols, nf, _, _ in GR:
        lab = p5data.load_labels_p5(fam, set_name)
        y = lab["obs"].astype(np.float64)
        mask = np.ones(len(y), bool) if nf is None else (np.asarray(lab["N"]) == nf)
        for s in range(10):
            P = p5data.load_p5(fam, "fno_p", s, set_name)["point"]
            r = relerr(P, y, cols, mask)
            for o, on in enumerate(OBS):
                rows.append(dict(family=fam, group=label, observable=on, seed=s, relerr=r[o], n=int(mask.sum())))
AC = pd.DataFrame(rows)
AC.to_csv(TAB / "accuracy_seed_values.csv", index=False)

need = ["family", "variant", "set", "window", "observable", "err_mean", "err_worst"]
frames = []
for fn in ("accuracy_shift_axes.csv", "accuracy_by_set.csv"):
    Lk = pd.read_csv("results/phase3/tables/" + fn)
    print(fn, "columns:", Lk.columns.tolist(), "| sets:", sorted(Lk["set"].dropna().unique().tolist())[:30] if "set" in Lk else "no set column",
          "| windows:", sorted(Lk["window"].dropna().unique().tolist()) if "window" in Lk else "-")
    if "kind" in Lk:
        Lk = Lk[Lk.kind == "all"]
    if "tau" in Lk:
        Lk = Lk[Lk.tau.isna()]
    if all(c in Lk.columns for c in need):
        frames.append(Lk[need])
lock = pd.concat(frames, ignore_index=True)
lock = lock[lock.variant == "fno_p"].drop_duplicates(subset=["family", "set", "window", "observable"])
print("locked rows available:", len(lock), sorted(lock["set"].unique().tolist()))
diffs = []
for fam in FAMS:
    for label, set_name, cols, nf, ls, lw in GR:
        if ls is None:
            continue
        for on in OBS:
            L = lock[(lock.family == fam) & (lock.set == ls) & (lock.window == lw) & (lock.observable == on)]
            v = AC[(AC.family == fam) & (AC.group == label) & (AC.observable == on)].relerr.values
            if len(L) >= 1 and np.isfinite(v).all():
                diffs.append((abs(v.mean() - L.err_mean.iloc[0]) / max(abs(L.err_mean.iloc[0]), 1e-12),
                              abs(v.max() - L.err_worst.iloc[0]) / max(abs(L.err_worst.iloc[0]), 1e-12)))
d = np.array(diffs).reshape(-1, 2)
reg_ok = len(d) > 0 and d.max() < 1e-5
if len(d) == 0:
    print("ACCURACY REGRESSION FAIL: no locked rows matched")
    print(lock[lock.set == "test"][["family", "window", "observable", "axis", "tau", "err_mean"]].head(12).to_string())
else:
    print(f"ACCURACY REGRESSION vs locked accuracy_shift_axes.csv: {len(d)} cells, max rel diff of mean {d[:, 0].max():.2e}, of worst seed {d[:, 1].max():.2e} ->",
          "ACCURACY REGRESSION PASS" if reg_ok else "ACCURACY REGRESSION FAIL")

H = pd.read_csv(TAB / "r2_h3_outcome.csv")
H = H[~((H.hypothesis == "H3") & (H.component == "accuracy"))]
new = []
for lab in ("S1", "S2", "S2N18", "S3", "S4a", "S4b"):
    res = {}
    for fam in FAMS:
        on = "m_z" if fam != "xxz" else "c_zz"
        idv = AC[(AC.family == fam) & (AC.group == "ID") & (AC.observable == on)].relerr.values
        sv = AC[(AC.family == fam) & (AC.group == lab) & (AC.observable == on)].relerr.values
        res[fam] = (bool(sv.min() > idv.max()), float(sv.min()), float(idv.max()))
    new.append(dict(hypothesis="H3", component="accuracy", scope=lab,
                    quantity="shift min-seed RelErr above ID max-seed: " + "; ".join(f"{f} {v[0]} ({v[1]:.3f} vs {v[2]:.3f})" for f, v in res.items()),
                    holds=any(v[0] for v in res.values())))
H = pd.concat([H, pd.DataFrame(new)], ignore_index=True)
H.to_csv(TAB / "r2_h3_outcome.csv", index=False)
h3 = H[H.hypothesis == "H3"].pivot(index="scope", columns="component", values="holds")
print(h3)
print("H3 holds (any component on any set):", bool(h3.astype(bool).any().any()))

print("\n=== post hoc placebo supplement (1000 draws; does not replace the preregistered 200-draw result) ===")
Zf = {f: np.load(TAB / f"traj_flags_{f}.npz") for f in FAMS}
prow = []
for fam in FAMS:
    z, o = Zf[fam], HI[fam]
    cells = np.asarray(z["meta|ID|cell"]).astype(str)
    uc, inv = np.unique(cells, return_inverse=True)
    for kind, key, kid in (("simultaneous (SC-sim)", "sim|ID|sc_sim|0.1", 0), ("pointwise (SC-pw)", "pw|ID|sc_pw|0.1", 1)):
        y = z[key][o]
        rng = np.random.default_rng(np.random.SeedSequence(20261126, spawn_key=(5, FID[fam], 10, kid)))
        ps = []
        for _ in range(1000):
            grp = np.empty(len(uc), int)
            for g, part in enumerate(np.array_split(rng.permutation(len(uc)), 3)):
                grp[part] = g
            gt = grp[inv]
            m0, m2 = (gt == 0).astype(float), (gt == 2).astype(float)
            with np.errstate(all="ignore"):
                r = K.cell_bootstrap(cells, np.stack([y * m0, y * m2], 1), np.stack([m0, m2], 1), lambda r: r[:, 0] - r[:, 1],
                                     seed=int(rng.integers(1, 2 ** 31 - 1)))
            ps.append(r["p_less"])
        fp = float(np.mean(np.array(ps) <= 0.05))
        h = 1.96 * np.sqrt(0.05 * 0.95 / 1000)
        prow.append(dict(family=fam, statistic=kind, n_draws=1000, false_positive_rate=fp, band_lo=0.05 - h, band_hi=0.05 + h,
                         inside_band=bool(0.05 - h <= fp <= 0.05 + h), status="post hoc diagnostic"))
PS = pd.DataFrame(prow)
PS.to_csv(TAB / "placebo_test_supplement.csv", index=False)
print(PS.round(4).to_string(index=False))
