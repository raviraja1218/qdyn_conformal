import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simulation import load_config, time_grid
from simulation.datagen import generate_set
from simulation.checks import check_file

cfg = load_config(); times = time_grid(cfg); tol = cfg["tolerances"]
PIL = ROOT / "data/raw_trajectories/pilot"; TAB = ROOT / "results/phase2/tables"
rows, infos = [], []
for f in sorted(PIL.glob("pilot_*.npz")):
    r, i = check_file(f, cfg); rows += r; infos.append(i)
df, fdf = pd.DataFrame(rows), pd.DataFrame(infos)
df.to_csv(TAB / "pilot_validity_report.csv", index=False)

counts_ok = all(((fdf.family == fam) & (fdf.set == s)).sum() == 1 and
                int(fdf[(fdf.family == fam) & (fdf.set == s)].n.iloc[0]) == n
                for fam in ["tfim", "lfim", "xxz"]
                for s, n in [("iid", 100), ("S2", 5), ("S3", 5), ("S4a", 5), ("S4b", 5)])
repro = True
for fam in ["tfim", "lfim", "xxz"]:
    z = np.load(PIL / f"pilot_{fam}_iid.npz")
    new = generate_set("pilot", fam, "iid", 5, cfg, times)
    same = np.array_equal(z["obs"][:5], new["obs"]) and np.array_equal(z["theta"][:5], new["theta"])
    print(f"reproducibility {fam}: {'identical' if same else 'DIFFERENT'}"); repro &= same
ids_unique = df.traj_id.is_unique

crit = {
    "counts match design (100 iid + 5 per shift, per family)": counts_ok,
    "no NaN or Inf": bool(df.finite.all()),
    "observables inside physical bounds": bool(df.bounds.all()),
    f"energy drift <= {tol['energy_drift']:.0e}": bool(df.energy_ok.all()),
    f"norm error <= {tol['norm']:.0e}": bool(df.norm_ok.all()),
    "t=0 observables equal analytic initial values (1e-12)": bool(df.init_ok.all()),
    f"XXZ m_z constant (<= {tol['conserved']:.0e})": bool(df.mz_const_ok.all()),
    "padding and mask consistent": bool(df.padding_ok.all()),
    "time grid: 201 points, 0 to 10, step 0.05, in every file": bool(fdf.time_ok.all()),
    "provenance stamp complete in every file": bool(fdf.prov_ok.all()),
    "stamped from clean committed code": bool(fdf.code_clean.all()),
    "pilot stage, ids unique (disjoint from full-data seeds)": bool(fdf.stage_ok.all() and ids_unique),
    "5 regenerated trajectories per family bit-identical": bool(repro),
}
ok = all(crit.values())
L = ["# Step 2.2 pilot validity report", f"trajectories checked: {len(df)} in {len(fdf)} files", "",
     "| check | result |", "|---|---|"] + [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in crit.items()]
L += ["", "Worst values: " + f"norm {df.norm_err.max():.2e}, energy drift {df.energy_drift.max():.2e}, "
      f"initial-observable error {df.init_err.max():.2e}, XXZ m_z range {df[df.family=='xxz'].mz_range.max():.2e}",
      "", f"OVERALL: {'PASS' if ok else 'FAIL'}"]
(TAB / "pilot_validity_report.md").write_text("\n".join(L)); print("\n".join(L))
sys.exit(0 if ok else 1)
