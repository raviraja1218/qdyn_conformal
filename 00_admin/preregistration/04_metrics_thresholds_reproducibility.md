# Evaluation Metrics, Thresholds, and Reproducibility

**Project:** Coverage Audit and Certified Trust Horizons for Neural-Operator Surrogates of Spin-Chain Quantum Dynamics

**Status:** Revised preregistration draft — Phase 1, Step 1.4.5

## 1. Primary prediction target and state metrics

The primary prediction target is the complete normalized pure-state trajectory in the computational basis. Complex amplitudes are represented consistently as either complex tensors or paired real/imaginary channels; the implementation choice must be recorded before training and held fixed across model families.

For exact state psi(t) and predicted state psi_hat(t), use global-phase-invariant distance:

d_t = min_phi ||psi(t) - exp(i*phi)*psi_hat(t)||_2

For normalized pure states, fidelity is:

F_t = |<psi(t) | psi_hat(t)>|^2

The primary state error is d_t. Also report infidelity 1-F_t. Do not compare raw complex amplitudes without global-phase handling.

Report:
- Phase-invariant state L2 distance d_t.
- Relative L2 error, with denominator and zero-denominator safeguard documented.
- MAE and RMSE over real and imaginary amplitude components, reported separately and jointly only with the aggregation rule stated.
- Pure-state fidelity and infidelity.
- Predicted-state norm deviation | ||psi_hat(t)||_2 - 1 |.

Observable metrics are secondary. For energy density define e(t)=<psi(t)|H|psi(t)>/N and e_hat(t)=<psi_hat(t)|H|psi_hat(t)>/N. Report absolute energy-density prediction error |e_hat(t)-e(t)| and predicted energy-density drift |e_hat(t)-e_hat(0)| separately. The latter is computable from the predicted state and known Hamiltonian without reference labels.

## 2. Reference-solver acceptance criteria

Reference trajectories must satisfy the benchmark specification's provisional maximum absolute state-norm deviation of 1e-8 and maximum relative energy drift of 1e-8, with the documented near-zero initial-energy safeguard.

These are reference-solver quality criteria, not neural-surrogate performance thresholds. Failed reference trajectories are excluded and logged before model training.

## 3. Uncertainty and conformal metrics

The primary conformal target is simultaneous trajectory-level coverage of the phase-invariant state-error trajectory over tau in [0,5]. For each trajectory group g, the calibration score is s_g=max_t d_(g,t). Construct a phase-invariant error ball with radius given by the split-conformal quantile.

Evaluate nominal coverage levels 90% and 95% separately. Report:
- Empirical trajectory-level coverage.
- Number of independent calibration and test trajectory groups.
- Mean and median conformal radius.
- Coverage by Hamiltonian family and system size.
- Coverage separately for S1, S2, S3, and S4, without asserting ordinary split-conformal guarantees under these shifts.
- Secondary pointwise coverage, clearly labelled and with temporal dependence acknowledged.

For n independent conformal calibration groups, use the conservative split-conformal order statistic k=ceil((n+1)*(1-alpha)). If k>n, the conformal radius is unbounded/infinite at that nominal level; do not substitute the largest finite score or claim the requested finite-sample coverage. Report this explicitly. In particular, verify that the available calibration sample count can support the 95% target before interpreting finite interval widths.

Report interval width/radius alongside coverage. The primary state-space set is a phase-invariant error ball, not independent scalar intervals for each complex amplitude.

## 4. Preliminary engineering reliability criteria

These are pre-experiment operational targets, not achieved results or universal physical constants.

| Metric | Proposed target |
|---|---|
| Phase-invariant state distance d_t | <= 0.05 |
| Pure-state fidelity F_t | >= 0.95 |
| Predicted-state norm deviation | <= 1e-3 |
| Absolute energy-density prediction error | <= 0.01 in the J=1 units |
| Predicted energy-density drift from initial value | <= 1e-3 in the J=1 units |
| Empirical 90% trajectory-level coverage | 87% to 93% descriptive band |
| Empirical 95% trajectory-level coverage | 92% to 98% descriptive band |

A state prediction is a reference-label-defined failure if d_t>0.05 OR F_t<0.95 OR |e_hat(t)-e(t)|>0.01. These reference-label-defined outcomes are used only for calibration and retrospective evaluation, never as inference-time inputs. Predicted-state norm deviation and energy-density drift are available as inference-time diagnostics and are assessed against their respective targets.

Coverage bands are descriptive reporting bands, not formal guarantees and not substitutes for confidence intervals. Report sample counts and trajectory-group confidence intervals.

## 5. Trust-signal calibration and decision rule

The inference-time signals are:

1. Ensemble spread: standard deviation across ensemble members of the phase-invariant state prediction, computed using a documented phase-alignment procedure.
2. Conformal radius: the trajectory-level conformal radius applicable to the predicted trajectory; report the time-local diagnostic only if its construction is explicitly defined.
3. Predicted energy-density drift: |e_hat(t)-e_hat(0)|.

The trust-signal calibration subset is used to fit signal thresholds. It is disjoint from conformal calibration, model fitting, validation, and final testing. Reference labels may be used on this subset to identify the pre-defined failure outcome in Section 4 and assess threshold quality.

At inference time, the decision rule uses only the three signals and frozen thresholds. It does not use exact states, reference observables, or reference-label errors.

Threshold selection is performed at trajectory-group level using only the trust-signal calibration subset. For each signal, construct candidate thresholds from its empirical calibration-signal quantiles at {0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.975, 0.99}; include a threshold above the observed maximum to represent no flags. The conformal radius is a trajectory-level scalar and is held constant across that trajectory's evaluated time points. Ensemble spread and predicted energy-density drift are evaluated at each time point.

For each candidate threshold tuple, apply the same OR rule and three-consecutive-time-point persistence rule defined below. A calibration trajectory is positive if its reference-label-defined failure condition occurs at one or more evaluated time points. A trajectory is predicted positive if the frozen candidate rule produces a persistent untrusted sequence. Calculate sensitivity and specificity across complete trajectory groups, not individual time points. Select the tuple with the highest specificity among tuples achieving at least 90% trajectory-group sensitivity. Resolve ties by selecting the tuple producing more untrusted trajectory flags; if still tied, use lexicographic ordering in the fixed signal order: ensemble spread, conformal radius, energy-density drift. If no tuple reaches the sensitivity target, mark threshold fitting unsuccessful rather than relaxing the target. Freeze and record the quantile grid, candidate thresholds, selected thresholds, confusion counts, sensitivity, and specificity before opening final test labels.

The combined rule flags a trajectory/time point as untrusted when any signal exceeds its corresponding threshold. A trust-horizon failure is persistent when the rule flags three consecutive evaluated time points. The trust horizon is the last evaluated time before the first persistent untrusted sequence. If no persistent flag occurs, report that the horizon was not reached within the evaluated interval; do not extrapolate beyond it.

The 90% sensitivity objective is a calibration-set operating target, not a guarantee on future or shifted data. If the trust-signal calibration subset has fewer than 30 independent trajectory groups or contains no positive failure groups, report threshold fitting as insufficient and the trust-horizon experiment as exploratory; do not claim validated sensitivity.

The retrospective oracle horizon is computed from reference labels using the failure criteria in Section 4. It is an evaluation comparator only and is never an inference-time input.

## 6. Statistical reporting

Use independent trajectory groups as the resampling unit. Do not treat time points within one trajectory as independent samples.

For coverage, prediction metrics, and trust-rule performance, report point estimates and 95% trajectory-group bootstrap confidence intervals using 2,000 resamples. Bootstrap seed: 20261126. Resample complete trajectory groups with replacement within the reported evaluation stratum. If a stratum has too few groups for a meaningful bootstrap interval, report its group count and mark the interval unstable or unavailable.

Report results separately by Hamiltonian family, system size, and each individual shift. Combined shifts are exploratory and must be labelled accordingly.

## 7. Reproducibility and random seeds

Fixed dataset split seed: 42.

Five model-training seeds: 42, 123, 2026, 31415, 271828.

Bootstrap seed: 20261126.

Derive and record component seeds deterministically from the applicable master seed for Python, NumPy, PyTorch CPU, PyTorch CUDA, initial-state generation, and any stochastic simulation component. Record the derivation algorithm and resulting values in run metadata. Use the same frozen trajectory split across model seeds; do not regenerate test membership for each model seed.

Record:
- Hardware and GPU details.
- Python, Conda, CUDA, and package versions.
- Configuration files and their checksums.
- Dataset manifest and split-manifest checksums.
- Master and derived seeds.
- Model architecture and checkpoint identifiers.
- Training, calibration, and evaluation logs.
- Git commit hash.
- Any nondeterministic GPU operations and their implications.

Do not claim bitwise reproducibility if nondeterministic operations are present. Report each seed's result and aggregate across the five seeds; do not report only the best seed.

## 8. Reporting safeguards

1. Report all three Hamiltonian families and all four individual shifts.
2. Retain negative, null, and inconclusive findings.
3. Do not tune models, conformal scores, thresholds, or trust rules using final test labels.
4. Distinguish reference-solver numerical error from surrogate prediction error.
5. Distinguish empirical coverage from formal conformal guarantees.
6. Do not call an empirical trust horizon mathematically certified without a valid mathematical or statistical certification argument and its assumptions.
7. Report insufficient calibration sample sizes and unbounded conformal quantiles.
8. Keep exploratory combined-shift results separate from pre-registered single-shift results.

**Approval status:** Revised draft pending final cross-document audit.
