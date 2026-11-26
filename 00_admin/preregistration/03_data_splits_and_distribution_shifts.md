# Dataset Splits, Calibration, and Distribution Shifts

**Project:** Coverage Audit and Certified Trust Horizons for Neural-Operator Surrogates of Spin-Chain Quantum Dynamics

**Status:** Revised preregistration draft — Phase 1, Step 1.4.4

## 1. In-distribution trajectory population

The in-distribution population contains:
- TFIM, longitudinal-field Ising, and XXZ Hamiltonian families.
- System sizes N = 8, 10, 12.
- In-distribution Hamiltonian parameter domains defined in the benchmark specification.
- In-distribution initial-state families defined in the benchmark specification.
- Training-time interval tau in [0, 5].

The independent allocation unit is a complete trajectory group. A trajectory group includes its Hamiltonian instance, initial state, system size, and complete time sequence.

## 2. Group-level partition allocation

Partition eligible in-distribution trajectory groups:

| Partition | Allocation | Purpose |
|---|---:|---|
| Training | 60% | Fit model parameters |
| Validation | 15% | Architecture and hyperparameter selection |
| Calibration | 10% | Independent uncertainty and trust calibration |
| In-distribution test | 15% | Final held-out evaluation |

The 10% calibration partition is divided into two disjoint subsets:

| Calibration subset | Share of total ID population | Purpose |
|---|---:|---|
| Conformal calibration | 5% | Estimate conformal score quantiles |
| Trust-signal calibration | 5% | Set label-free trust-signal thresholds |

No trajectory group may occur in more than one partition or calibration subset.

Partitioning must be stratified by Hamiltonian family and system size where group counts permit. Exact group counts and any rounding must be recorded. If a stratum is too small to support all partitions, the limitation must be recorded before simulation and the allocation adjusted transparently.

The random partition seed is derived deterministically from the master seed. The split manifest is frozen before model training.

Before simulation, calculate the expected and final independent group counts in both calibration subsets. The 95% split-conformal quantile requires enough conformal calibration groups for its finite-sample order statistic; if k=ceil((n+1)*0.95)>n, its radius is unbounded. The trust-signal calibration subset must contain at least 30 independent trajectory groups and at least one positive failure group to attempt the pre-registered threshold fit. If either requirement is unmet, record the affected analysis as unestimable or exploratory; do not silently move groups between subsets after seeing model results.

## 3. Leakage prevention

1. Assign complete trajectory groups to one partition only.
2. Never distribute time samples from the same trajectory across partitions.
3. Keep validation data separate from gradient-based model fitting.
4. Keep conformal calibration data separate from model fitting, model selection, and trust-signal threshold fitting.
5. Keep trust-signal calibration data separate from model fitting and conformal score-quantile estimation.
6. Never use final in-distribution test labels to fit models, select thresholds, calibrate intervals, or make inference-time trust decisions.
7. Never use S1–S4 evaluation labels for model selection or threshold fitting.
8. Record the master seed, derived seeds, group IDs, and partition assignments.
9. Freeze and checksum split manifests before model training.

## 4. Distribution-shift evaluation protocols

Each shift is constructed independently. Combined shifts are exploratory and must be identified as such.

### S1 — Longer-time extrapolation

Use held-out in-distribution test trajectories with the same eligible Hamiltonian and initial-state domains.

- Training interval: tau in [0, 5].
- Shift evaluation interval: tau in (5, 10].
- The model receives no reference labels from the extended-time evaluation interval during training, validation, calibration, or threshold fitting.

Report prediction error, uncertainty coverage, interval width, and trust-horizon behavior separately for S1.

The S1 extension is not an exchangeable continuation of the ordinary calibration population for purposes of claiming standard split-conformal coverage.

### S2 — Larger-system extrapolation

Evaluate N = 14 and N = 16.

These system sizes are excluded from:
- Model fitting.
- Architecture and hyperparameter selection.
- Conformal calibration.
- Trust-signal calibration.

Use the benchmark's documented in-distribution parameter and initial-state domains. Report each system size separately.

### S3 — Unseen Hamiltonian parameters

Use the held-out Hamiltonian parameter regions specified in the benchmark specification.

S3 evaluation trajectories must not enter training, validation, calibration, or model selection.

Record the exact parameter values and verify that no evaluation point is present in the in-distribution parameter manifest.

### S4 — Unseen initial states

Use the held-out random Bloch-product initial-state family specified in the benchmark specification.

No S4 trajectory or initial-state realization may enter training, validation, calibration, or model selection.

Record exact initial-state vectors and generation seeds.

## 5. Primary conformal prediction target

The primary target is the phase-invariant state-trajectory prediction error.

For normalized exact and predicted states, define:

d_t = min_phi ||psi(t) - exp(i*phi)*psi_hat(t)||_2

For each complete calibration trajectory g, define its nonconformity score:

s_g = max_t d_(g,t)

The maximum is taken over the pre-registered in-distribution evaluation grid tau in [0, 5].

The split-conformal quantile is estimated separately for nominal coverage levels 90% and 95%, using only the conformal calibration subset.

The resulting trajectory-level radius defines a phase-invariant error ball around the predicted trajectory. Its intended coverage event is simultaneous coverage of the entire evaluated trajectory, not independent pointwise coverage at each time.

The finite-sample quantile must use the standard conservative order-statistic convention, with the finite calibration sample count recorded. If the requested quantile is not estimable at the available sample size, report that limitation rather than silently substituting another method.

This trajectory-level score is the primary conformal baseline. Alternative scores and methods, including CQR and group-conditional methods, must be documented as separate experiments.

## 6. Conformal method comparisons

The planned comparison includes:

1. Split conformal prediction as the primary baseline.
2. Conformalized quantile regression (CQR).
3. Mondrian or group-conditional conformal prediction.
4. Weighted conformal prediction as a shift-aware experimental method.
5. Adaptive conformal prediction as an online or sequential experimental method.

For every method, record:
- Prediction target and nonconformity score.
- Calibration population and sample count.
- Nominal coverage.
- Quantile or interval construction.
- Exchangeability, weighting, or sequential assumptions.
- Whether labels are required at inference time.
- Limitations under each shift.

Ordinary split-conformal guarantees apply only under the stated exchangeability assumptions. No automatic nominal coverage guarantee is claimed for S1–S4.

Weighted conformal requires defensible weighting assumptions and an appropriate density-ratio model where applicable.

Adaptive conformal results must be reported with their exact sequential assumptions. They must not be described as automatically distribution-free under arbitrary distribution shift.

## 7. Trust-signal calibration and inference

Candidate inference-time signals:

1. Ensemble predictive spread.
2. Conformal interval half-width.
3. Energy-density drift.

Thresholds are determined using only the separate trust-signal calibration subset. They are frozen before final test evaluation.

The trust rule must not use exact reference labels at inference time.

The primary operational failure conditions are:
- Phase-invariant state error exceeds 0.05.
- Pure-state fidelity falls below 0.95.
- Energy-density error exceeds its pre-registered numerical or prediction threshold.

Reference-label-based errors are used to assess trust-rule performance during calibration and retrospective evaluation, not as inference-time inputs.

Signal thresholds must be selected on the trust-signal calibration subset to predict these failure conditions. The threshold-selection procedure, objective, and resulting numerical thresholds must be recorded before opening final test results.

A prediction is flagged as untrusted when the frozen decision rule predicts that at least one required reliability condition will fail.

The trust horizon is the last evaluated time before the first persistent untrusted decision. Persistence is defined as three consecutive evaluated time points. The exact signal combination and threshold-selection procedure must be frozen in the metrics and trust-rule specification before model evaluation.

The retrospective oracle horizon uses reference labels and is reported only as an evaluation comparator.

## 8. Coverage and statistical reporting

For nominal 90% and 95% coverage, report:
- Empirical trajectory-level coverage.
- Number of independent calibration and test trajectory groups.
- Mean and median trajectory-level interval radius.
- Coverage by Hamiltonian family and system size.
- Coverage by distribution shift.
- Confidence intervals calculated by resampling independent trajectory groups, not individual time points.

Use 95% trajectory-group bootstrap confidence intervals with the bootstrap seed and number of resamples recorded in the evaluation configuration.

Report pointwise coverage only as a secondary analysis, with the dependence between time points explicitly acknowledged.

## 9. Dataset manifest

Each trajectory record must include:
- Unique trajectory-group ID.
- Hamiltonian family.
- Exact Hamiltonian parameters.
- System size.
- Boundary conditions.
- Initial-state family and exact state specification.
- Time grid.
- Partition and calibration-subset assignment.
- Shift designation.
- Solver and numerical settings.
- Master and derived random seeds.
- Dataset generation software version.

The manifest must make it possible to reconstruct every partition and verify that no trajectory group crosses partition boundaries.

## 10. Reporting safeguards

1. Report all three Hamiltonian families and all four individual shifts.
2. Report negative, null, and inconclusive results.
3. Do not tune thresholds using final test labels.
4. Distinguish reference-solver numerical error from surrogate prediction error.
5. Distinguish empirical coverage from formal conformal guarantees.
6. Do not describe empirical trust horizons as mathematically certified without a valid certification argument.
7. Report insufficient calibration sample sizes and unestimable conformal quantiles.
8. Keep exploratory combined-shift results separate from pre-registered single-shift results.

**Approval status:** Revised draft pending final metrics and trust-rule consistency audit.
