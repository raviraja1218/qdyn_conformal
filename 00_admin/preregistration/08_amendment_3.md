# Amendment 3 - Metric definitions for degenerate observables

Date: 2026-11-27
Status: written after the step 2.4 audit of simulator data and before any surrogate model was trained or evaluated.
No threshold is relaxed and no hypothesis is changed. This amendment defines what the existing thresholds measure.

## Trigger (audit evidence, `results/phase2/tables/audit_degenerate_observables.csv`, `audit_tfim_mz_symmetry.csv`)
- m_x is identically zero in time for about 85% of TFIM and XXZ trajectories (0.82-0.91 across sets; 1.00 in S4b).
  Cause: TFIM conserves the parity of sigma^z and XXZ conserves total sigma^z, and Z-bitstring and Neel states are eigenstates of both.
- TFIM m_z is identically zero for anti-palindromic Z-bitstrings (Neel states and balanced domain walls included), about 17% of ID trajectories.
  Verified exactly: 1,098 of 1,098 constant-m_z trajectories are anti-palindromic Z-bitstrings, with no mismatches in 7,400.
- XXZ m_z and the energy density e are conserved in every trajectory.
- LFIM has no degenerate observable.

## A1. Definition of "mean relative error" (Amendment 1, Phase 3 accuracy bar; Amendment 1b, H1)
For observable o, family f and evaluation set S, with prediction y_hat and truth y:

RelErr(o, f, S) = sqrt( sum_{i in S} sum_t (y_hat - y)^2 ) / sqrt( sum_{i in S} sum_t y^2 )

The sums run over all trajectories in S and all stored time points in the evaluated window, with no trajectory excluded.
A spurious nonzero prediction on a degenerate trajectory therefore counts against the model.
If the denominator is zero the quantity is reported as unestimable. The 5% threshold is unchanged.
Absolute RMSE is reported next to every RelErr.

## A2. Persistence baseline
For every observable, family and set, report the persistence predictor y_hat(t) = y(0).
A (family, observable) pair is called trivial if its persistence RelErr on the ID test set is below 5%.
Trivial pairs (at least XXZ m_z and e in all families) still count toward the preregistered bar, but are flagged and are not cited as evidence that dynamics were learned.

## A3. Stratified reporting
Report RelErr and absolute RMSE separately for each initial-state kind (zbits, plus, neel) on the ID test set.
Report for every evaluated set the fraction of trajectories in which each observable is identically constant in time.

## A4. Observable for the trust horizon
The certified trust horizon (CRC, epsilon = 0.05, absolute error) is computed on m_z for TFIM and LFIM, and on c_zz for XXZ.
For XXZ, m_z is conserved, so a horizon on it only tests whether a constant was learned. It is reported as a secondary sanity result.

## A1 numerical note (added 2026-11-27 after the step 2.5 rehearsal, before any real model was trained)
"Zero denominator" in A1 is implemented as RMS(y) < 1e-8, because the simulator leaves about 1e-13 of numerical noise on observables that are exactly zero.
Strata below this tolerance (for example m_x for Z-bitstring states) are reported as unestimable and their absolute RMSE is reported instead.
No threshold, hypothesis or evaluation set changes.
