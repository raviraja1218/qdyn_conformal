"""Generate the README from the committed Phase 7 tables (results table cannot drift from the data)."""
import subprocess, pandas as pd
V = pd.read_csv("results/phase7/tables/hypothesis_verdicts.csv")
H = pd.read_csv("results/phase7/tables/holm_family.csv")
rows = "\n".join(f"| {r.hypothesis} | {r.role} | {r.verdict} |" for r in V.itertuples())
locked = subprocess.run("grep -l README.md locks/*.sha256", shell=True, capture_output=True, text=True).stdout.strip()
txt = f"""# qdyn_conformal

Coverage audit and certified trust horizons for neural-operator surrogates of spin-chain quantum dynamics.

This repository holds the code, configurations, locked result tables, figures and preregistration documents for a study of Fourier neural operator (FNO) surrogates of three one-dimensional spin-1/2 chains (transverse-field Ising, longitudinal-field Ising, XXZ). Ground truth comes from exact diagonalisation with Krylov time evolution. The study asks how well split-conformal and heuristic prediction bands cover the true dynamics under distribution shift (longer times, larger systems, unseen parameters, unseen initial states) and whether a conformal-risk-control stopping rule can certify how long a single surrogate prediction stays within a tolerance.

## Status
Phases 1 to 7 complete (data, models, uncertainty, shift audit, trust horizons, final statistics, reproducibility package). Phase 8 (manuscript and release) pending. Each phase is frozen by a hash manifest in `locks/` and a git tag.

## Results at a glance
Verdicts are generated from `results/phase7/tables/hypothesis_verdicts.csv`; the Holm-adjusted tests are in `holm_family.csv` ({int(H.at_floor.sum())} of {len(H)} tests sit at the bootstrap floor, adjusted P at most 0.012; {int(H['reject_at_0.05'].sum())} reject at 0.05). Every quoted number is mapped to a table row in `claim_map.csv`.

| Hypothesis | Role | Verdict |
|---|---|---|
{rows}

TFIM horizon results are exploratory (all seeds choose never to stop). Risk results under shift are empirical realized risk, not certified.

## Quick start
```bash
conda env create -f environment.yml && conda activate qdyn_conformal
pip install -r requirements_paper.txt
bash phases/phase7_final/demo.sh               # no data needed; rebuilds the statistics layer, Tables 1 and 2, Fig. 2 and Fig. 4 data and checks them against the committed files
DATA_DIR=/path/to/data bash phases/phase7_final/demo.sh --with-data   # also regenerates the Phase 3 and 4 tables from the prediction store and re-simulates trajectories
```
The demo refuses to run if `paper/` or `results/phase7` has uncommitted changes. Run times are recorded in `results/phase7/logs/demo_log_*.txt`.

## Layout
`src/` library code (simulation, data loading, models, uncertainty, horizons); `configs/` per-phase configuration; `phases/phaseN_*/` the scripts and tests of each phase; `results/phaseN/` tables, figures, logs; `locks/` sha256 manifests; `paper/` final figures and tables; `00_admin/` preregistration, amendments and decision memos; `reports/` generated completion reports. See `DATA.md` for the data archive.

## Reproducing each phase
| What | Command | Time on the development machine |
|---|---|---|
| Phase 3 and 4 derived tables (scratch directory, from stored predictions) | `bash phases/phase7_final/step71_regen.sh` | about 51 s |
| Phase 5 tables and figures (cumulative re-run) | `bash phases/phase5_shift/step55_rerun.sh` | about 35 min |
| Phase 6 tables and figures (cumulative re-run) | `bash phases/phase6_horizons/step65_rerun.sh` | about 3 min |
| Tests | `pytest phases/*/tests` | 183 tests passed at the Phase 6 lock |
Model training and the conformal calibration step (`step43_conformal.py`, which writes into `data/predictions/intervals`) are not re-run by the demo; stored checkpoints, predictions and calibration parameters are the root data and are covered by the lock hashes.

## Locks and preregistration
`bash phases/phase7_final/verify_locks.sh` checks every manifest. Three `superseded_*` manifests fail by design and are listed as superseded. Nine regenerable Phase 5 intermediates are untracked (`shift_runs_*`, `traj_flags_*`); a fresh clone reports them as not present, not as a mismatch. Preregistration and amendments are in `00_admin/preregistration/`; Amendment 8 freezes the Phase 7 confirmatory family.

## Tested environment
AMD Ryzen 7 7735HS (16 logical CPUs, 9 GB visible to WSL2), NVIDIA RTX 4050 Laptop GPU (6 GB), Linux 6.18 (WSL2), Python 3.10.22, numpy 2.2.6, scipy 1.15.2, pandas 2.3.3, matplotlib 3.10.9, torch 2.10.0+cu130, qutip 5.2.3.

## Known limitations
See Amendment 8, section 5: the TFIM horizon results are exploratory; the half-width signal depends on time only; stops on S1 can be triggered at the tau = 5 splice; e0 is read from the t = 0 label; the preregistered loss differs from the older `horizon_loss` convention on S2N18, S4a and S4b; the Gaussian-process baseline has one seed; ACI uses oracle feedback; weighted conformal is vacuous on S2 and TFIM S3; K4 AUROC contains a shared time trend.

## Licence and citation
Code: MIT (`LICENSE`). Data archive: CC BY 4.0 (`DATA.md`). Citation and Zenodo DOI: to be added with the Phase 8 release. This work was developed with assistance from Claude (Anthropic); all results come from the code and tables in this repository.
"""
open("README.generated.md" if locked else "README.md", "w").write(txt)
print("README locked by:", locked, "-> wrote README.generated.md" if locked else "-> wrote README.md")
