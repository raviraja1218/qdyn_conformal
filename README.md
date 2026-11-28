# qdyn_conformal

Coverage audit and certified trust horizons for neural-operator surrogates of spin-chain quantum dynamics.

This repository holds the code, configurations, locked result tables, figures and preregistration documents for a study of Fourier neural operator (FNO) surrogates of three one-dimensional spin-1/2 chains (transverse-field Ising, longitudinal-field Ising, XXZ). Ground truth comes from exact diagonalisation with Krylov time evolution. The study asks how well split-conformal and heuristic prediction bands cover the true dynamics under distribution shift (longer times, larger systems, unseen parameters, unseen initial states) and whether a conformal-risk-control stopping rule can certify how long a single surrogate prediction stays within a tolerance.

## Status
Phases 1 to 7 complete (data, models, uncertainty, shift audit, trust horizons, final statistics, reproducibility package). Phase 8 (manuscript and release) pending. Each phase is frozen by a hash manifest in `locks/` and a git tag.

## Results at a glance
Verdicts are generated from `results/phase7/tables/hypothesis_verdicts.csv`; the Holm-adjusted tests are in `holm_family.csv` (10 of 12 tests sit at the bootstrap floor, adjusted P at most 0.012; 10 reject at 0.05). Every quoted number is mapped to a table row in `claim_map.csv`.

| Hypothesis | Role | Verdict |
|---|---|---|
| H1 | confirmatory threshold rule | not met on 4 of 12 pairs: TFIM c_zz 6.86%, LFIM m_z 9.05%, LFIM m_x 6.53%, XXZ c_zz 8.50% |
| R1 with H2 | confirmatory | supported |
| R2 (with H3) | confirmatory | partially supported |
| R3 (alpha 0.10 and 0.05) | confirmatory (validated families LFIM, XXZ); TFIM exploratory | partially supported at alpha = 0.1 and partially supported at alpha = 0.05 |
| R4 | exploratory | falsified |
| R5 | confirmatory | supported |
| H4 (document 01) | superseded | superseded by Amendment 1b; tested as R3 and R4 |
| H3 (document 01) | confirmatory | holds (Amendment 6 section 8 rule: any shift set) |
| H5 (document 01) | confirmatory (validated families, in distribution) | supported for ensemble spread and energy drift on the validated families LFIM and XXZ in distribution (Phase 7 reading of a qualitative rule); half-width signal degenerate on XXZ; TFIM uninformative |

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
