import sys, time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from simulation import (load_config, time_grid, make_problems, simulate,
                        config_hash, simulator_version)
from simulation.validation import check_problem

ROOT = Path(__file__).resolve().parents[2]
TAB, FIG = ROOT / "results/phase2/tables", ROOT / "results/phase2/figures"
CFG, TIMES = load_config(), time_grid(load_config())
TOL = CFG["tolerances"]
rows, drift = [], {}

for fam in ["tfim", "lfim", "xxz"]:
    d = np.zeros(len(TIMES))
    for N, n in [(8, 30), (10, 5)]:
        for p in make_problems(fam, N, n, seed=100 + N, cfg=CFG):
            row, dt_ = check_problem(p, TIMES, dense=True, qutip=True)
            rows.append(row); d = np.maximum(d, dt_)
            print(fam, N, p["kind"], f"qutip={row['qutip_diff']:.2e} dense={row['dense_diff']:.2e}", flush=True)
    drift[fam] = d

df = pd.DataFrame(rows)
df.to_csv(TAB / "validation_report.csv", index=False)

lines = [f"# Step 2.1 validation summary",
         f"simulator commit: {simulator_version()}  config sha256: {config_hash()}", "",
         "| family | n cfg | max norm err | max energy drift | max dense diff | max qutip diff | XXZ m_z range | PASS |",
         "|---|---|---|---|---|---|---|---|"]
ok_all = True
for fam, g in df.groupby("family"):
    ok = (g.norm_err.max() <= TOL["norm"] and g.energy_drift.max() <= TOL["energy_drift"]
          and g.dense_diff.max() <= TOL["dense_agreement"] and g.qutip_diff.max() <= TOL["sim_agreement"]
          and (fam != "xxz" or g.mz_range.max() <= TOL["conserved"]))
    ok_all &= bool(ok)
    lines.append(f"| {fam} | {len(g)} | {g.norm_err.max():.2e} | {g.energy_drift.max():.2e} | "
                 f"{g.dense_diff.max():.2e} | {g.qutip_diff.max():.2e} | "
                 f"{g.mz_range.max():.2e} | {'PASS' if ok else 'FAIL'} |")

# timing: one N=12 trajectory per family
lines += ["", "| family | N=12 seconds per trajectory (201 times) |", "|---|---|"]
for fam in ["tfim", "lfim", "xxz"]:
    p = make_problems(fam, 12, 1, 999, CFG)[0]
    t0 = time.time(); simulate(p, TIMES); lines.append(f"| {fam} | {time.time() - t0:.2f} |")
lines.append(f"\nOVERALL: {'PASS' if ok_all else 'FAIL'}")
(TAB / "validation_summary.md").write_text("\n".join(lines))
print("\n".join(lines))

fig, ax = plt.subplots(figsize=(6, 4))
for fam, g in df.groupby("family"):
    ax.semilogy(np.arange(len(g)), g.qutip_diff.clip(lower=1e-18), "o", ms=4, label=f"{fam}: SciPy vs QuTiP")
ax.axhline(TOL["sim_agreement"], color="k", ls="--", label="tolerance 1e-8")
ax.set_xlabel("configuration index"); ax.set_ylabel("max |difference| over observables and times"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "crosscheck_error.png", dpi=200); fig.savefig(FIG / "crosscheck_error.pdf")

fig, ax = plt.subplots(figsize=(6, 4))
for fam, d in drift.items():
    ax.semilogy(TIMES, np.maximum(d, 1e-18), label=fam)
ax.axhline(TOL["energy_drift"], color="k", ls="--", label="tolerance 1e-8")
ax.set_xlabel(r"$\tau$"); ax.set_ylabel("max relative energy drift over configs"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "energy_conservation.png", dpi=200); fig.savefig(FIG / "energy_conservation.pdf")
sys.exit(0 if ok_all else 1)
