import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simulation import load_config
from simulation.datagen import generate_set, PILOT_PLAN
from simulation.checks import check_file

cfg = load_config(); tol = cfg["tolerances"]
PIL = ROOT / "data/raw_trajectories/pilot"; TAB = ROOT / "results/phase2/tables"
rows, infos = [], []
for f in sorted(PIL.glob("pilot_*.npz")):
    r, i = check_file(f, cfg, "pilot"); rows += r; infos.append(i)
df, fdf = pd.DataFrame(rows), pd.DataFrame(infos)
df.to_csv(TAB / "pilot_validity_report.csv", index=False)

counts_ok = all(((fdf.family == fam) & (fdf.set == s)).sum() == 1 and
                int(fdf[(fdf.family == fam) & (fdf.set == s)].n.iloc[0]) == len(idx)
                for fam in ["tfim", "lfim", "xxz"] for s, idx in PILOT_PLAN.items())
repro = True
for fam in ["tfim", "lfim", "xxz"]:
    z = np.load(PIL / f"pilot_{fam}_train.npz")
    new = generate_set("pilot", fam, "train", list(range(5)), cfg)
    same = np.array_equal(z["obs"][:5], new["obs"]) and np.array_equal(z["theta"][:5], new["theta"])
    print(f"reproducibility {fam}: {'identical' if same else 'DIFFERENT'}"); repro &= same

crit = {
    "counts match the pilot plan": counts_ok,
    "no NaN or Inf": bool(df.finite.all()),
    "observables inside physical bounds": bool(df.bounds.all()),
    f"relative energy drift <= {tol['energy_drift']:.0e}": bool(df.energy_ok.all()),
    f"norm error <= {tol['norm']:.0e}": bool(df.norm_ok.all()),
    "t=0 observables equal analytic initial values (1e-12)": bool(df.init_ok.all()),
    f"XXZ m_z constant (<= {tol['conserved']:.0e})": bool(df.mz_const_ok.all()),
    "padding and mask consistent": bool(df.padding_ok.all()),
    "design: sizes, parameter domains, initial-state families per set": bool(df.design_ok.all()),
    "time grid and array shape per set (101 pts train/val/cal, 201 test/shifts)": bool(fdf.time_ok.all() and fdf.shape_ok.all()),
    "provenance stamp complete in every file": bool(fdf.prov_ok.all()),
    "stamped from clean committed code": bool(fdf.code_clean.all()),
    "pilot stage, ids unique (disjoint from full-data seeds)": bool(fdf.stage_ok.all() and df.traj_id.is_unique),
    "5 regenerated trajectories per family bit-identical": bool(repro),
}
ok = all(crit.values())
L = ["# Step 2.2 pilot validity report (preregistered Hamiltonians)",
     f"trajectories checked: {len(df)} in {len(fdf)} files", "", "| check | result |", "|---|---|"]
L += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in crit.items()]
L += ["", f"Worst values: norm {df.norm_err.max():.2e}, relative energy drift {df.energy_drift.max():.2e}, "
      f"initial-observable error {df.init_err.max():.2e}, XXZ m_z range {df[df.family=='xxz'].mz_range.max():.2e}",
      "", f"OVERALL: {'PASS' if ok else 'FAIL'}"]
(TAB / "pilot_validity_report.md").write_text("\n".join(L)); print("\n".join(L))
if not ok:
    print(df[~df.all_ok][["traj_id", "finite", "bounds", "energy_ok", "norm_ok", "init_ok", "design_ok"]].head(20).to_string())
sys.exit(0 if ok else 1)
