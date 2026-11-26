# Research Questions and Hypotheses

**Project:** Coverage Audit and Certified Trust Horizons for Neural-Operator Surrogates of Spin-Chain Quantum Dynamics

**Status:** Final preregistration draft — Phase 1, Step 1.4.2

## 1. Research objective

Evaluate predictive accuracy, uncertainty calibration, and label-free reliability monitoring for neural-operator surrogates of spin-chain quantum dynamics. The benchmark comprises the transverse-field Ising, longitudinal-field Ising, and XXZ Hamiltonians under the system sizes, parameter domains, initial states, and numerical protocols specified in the benchmark specification.

The primary prediction target is the normalized complex pure-state trajectory. The primary uncertainty target is simultaneous trajectory-level coverage using phase-invariant state error. The trust-horizon objective is to identify when label-free predictive signals indicate that surrogate reliability has deteriorated.

## 2. Research questions

**RQ1 — Predictive accuracy:** How accurately do Fourier Neural Operators and DeepONets approximate spin-chain quantum state trajectories compared with the Gaussian Process baseline across the three Hamiltonian families?

**RQ2 — In-distribution uncertainty calibration:** Does trajectory-level split conformal prediction achieve empirical coverage near its nominal 90% and 95% levels on held-out in-distribution trajectory groups, under the stated exchangeability assumptions?

**RQ3 — Distribution-shift robustness:** How do prediction error, uncertainty coverage, and interval size change under longer-time extrapolation (S1), larger-system extrapolation (S2), unseen Hamiltonian parameters (S3), and unseen initial-state families (S4)?

**RQ4 — Label-free reliability signals:** To what extent do ensemble predictive spread, conformal radius, and predicted energy-density drift identify reference-label-defined prediction failures without using reference labels at inference time?

**RQ5 — Trust horizons:** Can a frozen trust rule identify the onset of persistent prediction unreliability, and how does its empirical horizon compare with the retrospective reference-label oracle horizon?

## 3. Hypotheses

**H1:** Neural operators will achieve useful phase-invariant state prediction accuracy on the in-distribution test population. Performance differences between FNO, DeepONet, and Gaussian Process baselines will be measured rather than assumed.

**H2:** Under the pre-registered trajectory-group exchangeability assumptions and adequate calibration sample size, split conformal prediction will provide a finite-sample marginal coverage procedure for complete in-distribution trajectories. Empirical coverage will be reported with uncertainty; no claim is made that a finite test sample must fall inside a descriptive coverage band.

**H3:** At least one of S1–S4 will produce measurable degradation in prediction accuracy, coverage, or uncertainty efficiency relative to the in-distribution test population. The magnitude and direction of degradation remain empirical questions.

**H4:** The pre-registered label-free trust signals will contain information about reference-label-defined prediction failures. The calibration-set sensitivity objective is at least 90%, subject to the minimum sample-size and positive-group requirements. This is not a guarantee under future or shifted data.

**H5:** The trust rule will identify a persistent untrusted region before or near the retrospective oracle failure horizon on at least some evaluated trajectories. If this is not observed, the negative result will be reported.

## 4. Primary outcomes

1. Phase-invariant state distance and pure-state fidelity.
2. 90% and 95% simultaneous trajectory-level conformal coverage and trajectory-level radius.
3. Prediction and coverage performance reported separately for S1–S4.
4. Trust-rule sensitivity, specificity, false alarms, missed failures, and trust horizon.
5. Comparison of empirical trust horizon with the retrospective oracle horizon.

## 5. Experimental safeguards

- Exact reference trajectories are generated using the benchmark's documented ED or sparse-Krylov numerical protocol.
- Complete trajectory groups, not individual time points, are assigned to partitions.
- Model fitting, validation, conformal calibration, trust-signal calibration, and final testing remain disjoint.
- Final test and shifted-evaluation labels are not used for model selection or threshold fitting.
- Reference labels may be used on the dedicated trust-signal calibration subset to fit and evaluate the frozen trust rule; inference-time decisions use only label-free signals.
- Insufficient calibration sample sizes, unbounded conformal quantiles, failed numerical checks, and negative results are reported explicitly.
- Empirical trust horizons are not called mathematically certified without a valid formal argument and stated assumptions.

## 6. Scope and claim discipline

The study is limited to the Hamiltonian families, system sizes, boundary conditions, parameter domains, initial-state families, and time windows in the benchmark specification. Open systems, mixed states, time-dependent Hamiltonians, and periodic boundaries are outside the primary scope.

The word "certified" in the project title is a research objective, not a pre-established result. Claims will distinguish formal guarantees, finite-sample conformal statements under exchangeability, and empirical observations.

**Approval status:** Final draft pending cross-document audit and Step 1.4 lock.
