# Preregistration Amendment 1

Date: 2026-11-26
Status: written before any simulation data exist. Supersedes only the items named
below. Documents 01-04 stay unchanged on disk; where this amendment conflicts with
them, this amendment governs.

## 1. Why this amendment exists
The Step 1.4 documents (01-04) departed from the project report and execution plan:
the prediction target would make the planned dataset and model infeasible, the trust
horizon no longer used conformal risk control, and several required protocol items were
missing. This amendment corrects those items before any data are generated.

## 2. Prediction target (supersedes 02, "Prediction target")
The surrogate does NOT output the full quantum state. The primary targets are four
intensive observables on the grid tau = 0, 0.05, ..., 5 (101 points) for ID, and up to
tau = 10 for shift S1:
- m_z(t): mean <sigma^z> over sites
- m_x(t): mean <sigma^x> over sites
- c_zz(t): mean nearest-neighbour <sigma^z sigma^z>
- e(t): energy density <H>/N, which is conserved and serves as a free diagnostic
Half-chain entanglement entropy is a stretch goal only.
Reason: a full state at N = 16 is 65,536 complex amplitudes per time point, which
breaks the storage budget (about 30 MB total for observables) and a size-independent
model of under 1M parameters.
Phase-invariant fidelity F and distance d are removed from the primary protocol
because the surrogate produces no state. This also removes the redundant F criterion
(for normalized states d^2 = 2 - 2 sqrt(F), so d > 0.05 already implies F < 0.9975).

## 3. Simulator and accuracy tolerances (adds to 02 and 04)
- Norm preserved to 1e-10.
- Relative energy drift at most 1e-8.
- Agreement with dense matrix exponentiation: max absolute observable difference
  at most 1e-8 at N = 8 to 10.
- Agreement between the two independent implementations (QuTiP and SciPy sparse):
  max absolute observable difference at most 1e-8 at N = 8 to 10.
- Phase 3 accuracy bar: FNO mean relative error under 5% on m_z, m_x, c_zz and e,
  on the ID test set. A miss triggers the data checklist before any model change.

## 4. Statistical protocol (supersedes 04 where it differs)
- Model seeds: 10 per configuration: 42, 123, 2026, 31415, 271828, 7, 99, 1729,
  8191, 65537.
- Coverage targets: alpha = 0.1 and 0.05 (90% and 95%).
- Coverage reported with Clopper-Pearson 95% intervals, mean interval width and
  interval score. With about 500 ID test trajectories per cell, no coverage claim is
  finer than about 2.6 percentage points at 90%.
- Calibration and ID-test groups are re-partitioned at least 200 times; the
  distribution of realized coverage is reported.
- Interval types: pointwise per time bin and simultaneous (sup-norm band over the
  trajectory). Mondrian bins by time and phase.
- Method comparisons: cluster bootstrap over Hamiltonian cells (2000 resamples,
  seed 20261126) with Holm correction over this pre-specified family:
  K1 split conformal vs ensemble coverage error, per shift axis (ID, S1-S4);
  K2 split conformal vs CQR interval width on ID;
  K3 weighted vs unweighted conformal coverage under S3;
  K4 AUROC of ensemble spread vs energy-density drift (H4);
  K5 realized-risk gap under shift, ensemble spread vs energy drift (H3).
  No other comparison is tested.
- Conformal finite-sample rule from document 03 is unchanged: k = ceil((n+1)(1-alpha));
  if k > n the radius is reported as unbounded.
- Group-level splits (60/15/10/15 with calibration divided 5/5 into conformal and
  trust-signal parts) are unchanged. Counts are frozen in the Phase 2 manifest.
- The 90% and 95% descriptive bands in document 04 are kept as descriptive only.

## 5. Shift definitions (adds to 03)
- S1 time, S2 size, S3 parameter: as in document 03.
- S4 initial state: S4a random Bloch-product states (as in 03). New S4b: domain-wall
  states, held out from training, validation and calibration. Neel states stay in the
  training family as in 02, so no Neel claim is made about shift.
- Conditional coverage (H5): Mondrian bins by time, size, phase and distance to the
  critical region: |h_x/J - 1| for the transverse-field chain and |Delta - 1| for the
  XXZ chain; for the longitudinal-field chain, bins by h_x. These bins lie inside the
  ID range and test undercoverage near criticality even when marginal coverage holds.

## 6. Trust horizon: conformal risk control (supersedes 04, "Trust signals" and
## "Threshold selection")
- Tolerance: epsilon = 0.05 on m_z. Secondary flag: |e error| > 0.01 (kept from 04).
- Oracle horizon: the last time before the surrogate's m_z error first exceeds epsilon.
- Label-free signals, computed from saved predictions only: (a) ensemble spread,
  (b) time-varying interval half-width (Mondrian by time bin), (c) drift of predicted
  energy density from its known initial value. A constant per-trajectory conformal
  radius is NOT used as a trust signal because it cannot separate trajectories or times.
- Stopping rule: for signal score s_g(t) and threshold lambda, stop at
  tau_g(lambda) = first t with s_g(t) >= lambda. Loss L_g(lambda) = 1 if the true m_z
  error exceeded epsilon at some t <= tau_g(lambda), else 0. L is monotone in lambda.
- Conformal risk control: choose the largest lambda with
  (n/(n+1)) * mean_g L_g(lambda) + 1/(n+1) <= alpha, using the trust-signal
  calibration groups. Realized risk is then evaluated on ID test and on S1-S4.
- Utility: certified horizon divided by oracle horizon; AUROC of each signal for
  predicting error above epsilon.
- The minimum rule of document 03 stays (at least 30 groups, at least one failure
  group). If it is not met, results are exploratory and not reported as validated.
- The sensitivity/specificity threshold grid and persistence rule of document 04 are
  demoted to a secondary descriptive comparator, with no guarantee claimed.
- "Certified" is used only for the conformal-risk-control stopping rule, and only under
  its stated exchangeability assumption. Under shift, results are reported as empirical
  realized risk against alpha.
- Thresholds are never relaxed after results are seen.

## 7. Hypotheses
The five hypotheses in document 01 stay. In addition, the project-report hypotheses and
falsification conditions apply as follows:
- H1: conformal coverage lies inside the 95% binomial interval of 1 - alpha in all three
  families, and at least one ensemble or dropout interval misses nominal by more than
  3 percentage points. Falsified if conformal misses nominal on iid data, or every
  heuristic interval is calibrated (then report that).
- H2: unadjusted split conformal undercovers by more than 5 points at the largest time
  and size shifts; ensembles undercover more than conformal; weighted conformal
  restores coverage under S3 but not under S1 or S2.
- H3: risk is controlled in distribution for all signals; under shift the violation gap
  is larger for ensemble spread than for energy drift.
- H4 (exploratory): energy drift beats ensemble spread in AUROC.
- H5: conditional coverage shows undercoverage concentrated near criticality and at late
  times even when marginal coverage holds.
If the numbering in document 01 differs, document 01's numbering governs and this
list is its content check.

## 8. Cut order if time runs short
XXZ first, then entanglement entropy, then N = 18.
