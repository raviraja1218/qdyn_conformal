# Phase 1 Completion Report
Setup, environment, preregistration and go/no-go

Project: qdyn_conformal
Report date: 26 November 2026
Overall status: PASS. Phase 1 is complete and locked (tag phase1-locked, commit a52ce43).
Decision: GO on the core project, with a sharpened novelty claim.

## 1. Summary of steps
| Step | Description | Status | Checkpoint |
|---|---|---|---|
| 1.1 | Verify system tools | PASS | log in results/phase1/logs/system_check_step1_1.txt (b52e01e) |
| 1.2 | Project skeleton and dataset root | PASS | 11e71c3, step1.2-locked |
| 1.3 | Environment and tool verification | PASS, fixed after review | c6bc395 (step1.3-locked), then b52e01e |
| 1.4 | Preregistration | PASS, amended before any data | 4f730eb, 9e21656, 8e1252e |
| 1.5 | Literature sweep and decision | PASS: GO, core sharpened | a52ce43 (phase1-locked) |

## 2. Verified system and environment
- Ubuntu 24.04.4 LTS on WSL2, VS Code Remote-WSL, git 2.43.0, Conda 26.1.1.
- RTX 4050 Laptop GPU, 6141 MiB; torch.cuda.is_available() is True.
- Conda env qdyn_conformal, Python 3.10.22, no venv.
- PyTorch 2.10.0+cu130, NumPy 2.2.6, SciPy 1.15.2, pandas 2.3.3, matplotlib 3.10.9,
  scikit-learn 1.7.2, statsmodels 0.15.0, QuTiP 5.2.3 (stable).
- Two independent simulators: QuTiP and SciPy sparse (plan's contingency; QuSpin not installed).
- Smoke tests passed: expm_multiply norm, QuTiP Hermiticity, CUDA matmul.
- Reproducibility files: environment.yml, requirements.txt, locks/conda-linux-64-explicit.txt,
  locks/pip-freeze.txt.
- Corrections after review: QuTiP dev build replaced by stable, environment report added,
  caches cleaned, README folder map added.

## 3. Repository and data architecture
- ~/projects/qdyn_conformal with 00_admin, src, configs, locks, paper, phases/phase1-8,
  results/phase1-8 (tables, figures, logs).
- Dataset root ~/Research/Datasets/qdyn_conformal (raw_trajectories, splits, shift_sets,
  predictions with checkpoints/intervals/horizons, metadata), linked as ./data, not in git.

## 4. Preregistration (final protocol)
Documents 01-04 plus Amendment 1 (05) and 1b (06), checksummed in locks/phase1.sha256.
Where they conflict, Amendment 1 governs.
- Systems: TFIM, longitudinal-field Ising, XXZ; open boundaries; N = 8, 10, 12 ID; N = 14, 16 size shift.
- Targets: m_z, m_x, c_zz, energy density e on tau in [0, 5], step 0.05. No full-state target.
- Shifts: S1 time (5, 10], S2 size, S3 parameter, S4a random Bloch states, S4b domain-wall states.
- Tolerances: norm 1e-10; energy drift 1e-8; simulator agreement 1e-8; Phase 3 bar 5% mean relative error.
- Statistics: 10 seeds; alpha 0.1 and 0.05; Clopper-Pearson; at least 200 re-partitions; cluster
  bootstrap over Hamiltonian cells with Holm over comparison family K1-K5.
- Trust horizon: conformal risk control, epsilon = 0.05 on m_z; signals: ensemble spread,
  time-varying interval half-width, energy-density drift; oracle horizon, certified-to-oracle
  ratio, AUROC.
- Hypotheses: H1-H5 (doc 01, statuses in 1b) and R1-R5 (project report).
- Cut order: XXZ, entanglement entropy, N = 18.

Problems found in the first Step 1.4 and fixes:
1. Full-state target broke storage and model budgets -> observables (Amendment 1).
2. Trust horizon had no guarantee -> conformal risk control primary.
3. Missing accuracy bar, agreement tolerance, 10 seeds, Clopper-Pearson, re-partitions,
   comparison family, cut order -> added.
4. Hypothesis label clash -> R1-R5 (Amendment 1b).
5. F < 0.95 criterion redundant with d > 0.05 for normalized states -> superseded.

## 5. Literature sweep and decision
- 18 dated queries and 6 page fetches in 00_admin/novelty_log/01_novelty_log.md.
- No paper found combining calibrated or conformal UQ, neural-operator surrogates of quantum
  spin-chain dynamics, a shift audit and trust horizons.
- Closest work is methodological and classical (conformal for neural operators on PDEs,
  time-dependence breaking coverage, trust horizons for world models). Cook's thesis applies
  conformal prediction only to a nuclear EoS emulator; Shah et al. report no calibrated UQ.
- Defensible claim: to our knowledge, no prior work audits conformal and ensemble uncertainty
  against exact truth for neural-operator surrogates of spin-chain dynamics under time, size,
  parameter and initial-state shift, or certifies per-trajectory trust horizons with conformal
  risk control from label-free signals.
- Do not claim novelty for conformal prediction on neural operators, time-dependence breaking
  coverage, or the term trust horizon in general.

## 6. Gate checklist
| Gate item | Result |
|---|---|
| Five system checks pass | Yes |
| Every tool imports; versions frozen | Yes |
| Folder map exists; data link resolves | Yes |
| Preregistration tagged before any data | Yes |
| Decision memo names the project | Yes: core, sharpened |
| Lock: checksums, read-only, phase1-locked | Yes: 15 files OK, a52ce43 |

## 7. Caveats and open items
- Cited-by lookups not done; do them manually in Google Scholar and set alerts.
- Floquet FNO, NOQS, UNP and Nature Communications surrogate papers read at abstract level only;
  the Gopakumar MLST page was blocked and read via arXiv.
- Repeat the sweep on day 6 and on submission day.
- Several tolerance and seed values were proposed during amendment; change only by documented amendment.
- N = 16 Krylov timing belongs to step 2.2.
- step*-locked tags are step checkpoints; the phase lock is phase1-locked.

## 8. Handover to Phase 2
- Entry check: sha256sum -c locks/phase1.sha256 must print OK for every file.
- Steps: 2.1 simulator and tests, 2.2 pilot (100 per family), 2.3 full generation,
  2.4 audits and visuals, 2.5 rehearsal and lock.
- To freeze before generation: exact parameter values and sampling distributions, split counts
  and manifest format, data representation.
