import sys, gzip, io
from pathlib import Path
import numpy as np, pandas as pd
scr, repo = Path(sys.argv[1]), Path(sys.argv[2]); TOL = 1e-12
inputs = set(Path("/tmp/p7_inputs.txt").read_text().split())
EXPECT = {"phase3": ["accuracy_by_set.csv", "accuracy_by_init_kind.csv", "accuracy_shift_axes.csv", "accuracy_bar_decision.csv",
                     "physical_bounds_diag.csv", "variant_comparison.csv", "fno_grid_mismatch_test.csv", "pilot_sanity.csv"],
          "phase4": ["coverage_by_method.csv", "coverage_vs_tau.csv", "coverage_by_init_kind.csv", "coverage_by_phase_bin.csv",
                     "width_comparison.csv", "interval_score.csv", "repartition_distribution.csv", "k1_k2_id.csv", "r1_h2_outcome.csv"]}
rd = lambda f: gzip.open(f).read() if f.suffix == ".gz" else f.read_bytes()
rows = []
for ph in ("phase3", "phase4"):
    sd, rp = scr/"results"/ph/"tables", repo/"results"/ph/"tables"
    for name in EXPECT[ph]:
        if not (sd/name).exists():
            rows.append((ph, name, "MISSING_IN_SCRATCH", np.nan))
    for p in sorted(sd.iterdir()):
        if f"{ph}/{p.name}" in inputs or p.name == ".gitkeep":
            continue
        q = rp/p.name
        if not q.exists():
            rows.append((ph, p.name, "NEW_IN_SCRATCH", np.nan)); continue
        a, b = rd(p), rd(q)
        if a == b:
            rows.append((ph, p.name, "IDENTICAL", 0.0)); continue
        if p.suffix not in (".csv", ".gz"):
            rows.append((ph, p.name, "BYTES_DIFFER_NONCSV", np.nan)); continue
        da, db = pd.read_csv(io.BytesIO(a)), pd.read_csv(io.BytesIO(b))
        if da.shape != db.shape or list(da.columns) != list(db.columns):
            rows.append((ph, p.name, "SHAPE_DIFF", np.nan)); continue
        num = list(da.select_dtypes("number").columns); non = [c for c in da.columns if c not in num]
        if non and not da[non].equals(db[non]):
            rows.append((ph, p.name, "TEXT_DIFF", np.nan)); continue
        A, B = da[num].to_numpy(float), db[num].to_numpy(float)
        if not np.array_equal(np.isnan(A), np.isnan(B)):
            rows.append((ph, p.name, "NAN_PATTERN_DIFF", np.nan)); continue
        m = ~np.isnan(A)
        rel = float(np.max(np.abs(A[m]-B[m]) / np.maximum(np.abs(B[m]), 1e-300))) if m.any() else 0.0
        rows.append((ph, p.name, "NUMERIC_WITHIN_TOL" if rel <= TOL else "DIFFERENT", rel))
R = pd.DataFrame(rows, columns=["phase", "table", "status", "max_rel_diff"])
out = repo/"results/phase7/logs"; out.mkdir(parents=True, exist_ok=True)
R.to_csv(out/"regeneration_tables.csv", index=False)
n_exp = sum(len(v) for v in EXPECT.values())
print(R.groupby(["phase", "status"]).size().to_string()); print(f"expected outputs: {n_exp}, compared rows: {len(R)}")
print("\nnot identical:"); print(R[R.status != "IDENTICAL"].to_string(index=False))
print("\ninputs copied (excluded):", sorted(inputs))
ok = len(R) >= n_exp and R.status.isin(["IDENTICAL", "NUMERIC_WITHIN_TOL"]).all()
sys.exit(0 if ok else 1)
