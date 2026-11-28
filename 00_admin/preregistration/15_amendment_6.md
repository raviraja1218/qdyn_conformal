# Preregistration Amendment 6 (Phase 5: shift audit)

Date: 2026-11-28
Status: written before any coverage, width or interval score was computed on any shift set (S1, S2, S2N18, S3, S4a, S4b). It changes no threshold, tolerance or hypothesis of Amendments 1 to 5; it fixes how Phase 5 evaluates them. Where it conflicts with `claude/phase5_execution_plan.md`, this amendment governs.
Governing documents: 01 to 04, Amendments 1, 1b, 2, 3, 4 to 4d, 5. Amendment 1 governs conflicts; Amendment 3 governs point-metric definitions; Amendment 5 governs the interval constructions.

## 0. What had and had not been seen
Seen: Phase 3 point accuracy on every shift set (`accuracy_shift_axes.csv`, `accuracy_by_set.csv`); Phase 4 coverage tables on ID data; label metadata of the shift sets (counts, cells, parameter ranges, initial-state kind, S3 region); FNO-P window-pass point predictions of S3 for shape and finiteness only (step 4.5a).
Not seen: any residual, coverage, width or interval score of any method on any shift set.

## 1. Hypothesis labels (Amendment 1b)
Phase 5 resolves **R2** (coverage under shift along time, size, parameter and initial state; Amendment 1 section 7 called it H2), tested together with document 01's **H3**, and **R5** (conditional coverage near criticality and at late times; Amendment 1 section 7 called it H5). Document 01's H5 is the trust-rule hypothesis and belongs to Phase 6; it is not used here. Document 01's H1 (accuracy) keeps its Phase 7 verdict. K1 (shift-axis parts) and K3 are the Phase 5 members of the comparison family of Amendment 1 section 4.

## 2. Data and sets (guard)
Phase 5 reads, through `src/shift_audit/p5data.py` only: `ccal` and `val` (tau <= 5, the latter only for sigma(t), already inside the stored parameters), `test` (tau <= 10, S1), and S2, S2N18, S3, S4a, S4b (tau <= 10); pilot subsets ccal, val, test for code tests. It never reads `tcal` or `train`. `test_p5_guard.py` enforces this and that the weights module never touches a label. Nothing is retrained, recalibrated or tuned on shifted labels.

## 3. Evaluation windows and band extension
- Primary window for S2, S2N18, S3, S4a, S4b is tau in [0, 5] (101 points): each shift moves one thing. S1 is `test` at tau in (5, 10] (100 points, indices 101 to 200).
- Compound windows (S2, S2N18, S3, S4a, S4b at tau in (5, 10]) are computed, stored for Phase 6 and reported as descriptive only.
- Stored Phase 4 parameters have 101 points. For any window beyond tau = 5 each stored vector (q, and sigma(t) for MC-sim) is extended by repeating its last element (last Mondrian bin [4, 5] for MC-pw, sigma(5) for MC-sim). No label beyond tau = 5 enters any calibration. Exploratory sensitivity, never in a verdict: log-linear extrapolation of sigma(t) fitted on [2.5, 5].
- FNO trajectories are the spliced ones of Amendment 4d. The S1 window starts after the splice at tau = 5.

## 4. Calibration spread
All 201 stored parameter sets are applied (partition 0 canonical; partitions 1 to 200 as in Amendment 5, file `conformal_partitions.npz`, pool = `ccal` rows 0..239 then `test` rows 240..959). Shift sets other than S1 are disjoint from the pool and are evaluated in full for every partition. For S1, partition r is evaluated on the pool indices of its test part that are >= 240 (mapped to `test` rows), so a trajectory is never calibrated at tau <= 5 and evaluated at tau > 5 in the same partition (about 540 trajectories; 720 for the canonical row).

## 5. Methods
Conformal (stored parameters, 10 seeds): SC-pw, MC-pw, SC-sim, MC-sim, CQR-pw, CQR-sim, around FNO-P (CQR: FNO-Q). Heuristic (rebuilt from saved predictions with the Amendment 5 section 6 rules, no rescaling): ensemble (5 of 10 seeds, B = 20), MC-dropout Gaussian and quantile, quantile heads, GP (seed 0, single-seed). New: weighted conformal (section 6) and adaptive conformal inference (section 7). Exploratory, never in a verdict: stored E1 (ensemble mean) and E2 (DeepONet) conformal files, MP-pw (Mondrian by phase bin).
Coverage definitions, targets, trivial-pair flags and the degenerate-stratum rule (RMS of y below 1e-8 is unestimable, shown and excluded from verdicts) are those of Amendments 3 and 5.

## 6. Weighted conformal
Weights w(x) = p_shift(x) / p_cal(x) from a regularised logistic classifier (C = 1, standardised features; shift = 1, calibration = 0), fitted per partition on that partition's calibration covariates against the shift-set covariates. Covariates only; no label enters (code test). Features: S3: TFIM [hx], LFIM [hx, |hz|], XXZ [delta, |hz|]; S2: [N]; S1: none (weights identically 1, so weighted equals unweighted); S4a, S4b: not weighted (their initial states separate from ID states, AUC >= 0.99, so no defensible density ratio exists). Weighted split-conformal quantile of the simultaneous score (SC-sim) and of the pooled pointwise scores (SC-pw), with the new point's own weight as an infinite-score mass. Sensitivity C in {0.1, 1, 10}, reported, not tuned.
The ID and S3 (or S2) covariate supports are disjoint, so the density ratio is not identified and the weighted guarantee does not apply; the weights are a regularised extrapolation. Every weighted row therefore reports effective sample size, the share of trajectories with an infinite band, coverage with infinite bands counted as covered, and coverage on finite bands only.

## 7. Adaptive conformal inference along time (S1)
Gibbs-Candes update alpha_{t+1} = alpha_t + gamma (alpha - err_t) on the SC-pw band, starting at tau = 5.05 with alpha_t = alpha, calibration scores pooled from the canonical `ccal` residuals. Modes: cross-sectional (err_t = miss rate over the evaluated trajectories at step t) and per-trajectory (own miss). Primary gamma = 0.05, fixed now; gamma in {0.01, 0.1} are sensitivity only. Both modes use labels of earlier times of the evaluated data ("oracle feedback"): they are not label-free and are not comparable with Phase 6 signals. Report band width, the share of steps with alpha_t <= 0 (infinite band) and the time-averaged miss rate beside the bound (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T). ACI is not described as distribution-free under arbitrary shift (document 03).

## 8. Decision rule for R2 and H3
Primary quantity: SC-sim mean simultaneous coverage (mean over 10 seeds and the 201 partitions), horizon observable, alpha 0.1, with the 95% binomial band for the n of the evaluated set and the exact Clopper-Pearson interval of the canonical row beside it. "Undercovers by more than 5 points" means mean coverage below 1 - alpha - 0.05.
- **(a)** Largest time shift = S1, whole window (last time bin (9, 10] secondary). Largest size shift = N = 16 of S2 at tau <= 5 (N = 18 descriptive). Holds in a family if SC-sim undercovers by more than 5 points at both. (a) is supported if it holds in all three families, partially if in some.
- **(b)** K1 on each of S1, S2, S3, S4 (section 10): estimate < 0 (conformal error smaller than ensemble error) on an axis supports "ensembles undercover more than conformal" there. (b) is supported if on all four axes, partially otherwise.
- **(c)** Weighted conformal restores coverage under S3: weighted SC-sim coverage inside the S3 binomial band and share of infinite bands <= 5%, in every family; and does not restore it under S2 (N-weights) or S1 (weights identically 1): weighted coverage outside the binomial band or infinite share > 5%. Supported if both parts hold, partially otherwise.
- **Outcome:** supported ((a), (b), (c) all); partially supported (components listed); falsified if SC-sim coverage lies inside its binomial band on every shift set (S1, S2, S2N18, S3, S4a, S4b), every non-trivial observable and both alpha. Reported with equal weight.
- **H3 (document 01):** holds if any of S1, S2, S2N18, S3, S4a, S4b shows measurable degradation in accuracy, coverage or efficiency. Coverage: SC-sim mean simultaneous coverage outside the binomial band of that set, horizon observable, at least one family, alpha 0.1. Efficiency: SC-sim width divided by RMS of y exceeds its ID value with non-overlapping seed ranges (minimum over seeds on the shift set above the maximum on ID `test`), horizon observable, at least one family. Accuracy: read from the locked `accuracy_shift_axes.csv` with the same seed-range rule on FNO-P pooled relative error. The outcome table lists the three components per set.

## 9. Decision rule for R5
Bins (Amendment 1 section 5): time (5 bins of width 1 on [0, 5] for ID; bins (5, 6] ... (9, 10] for S1), size (N = 8, 10, 12 ID; 14, 16, 18 shift), phase: TFIM |hx - 1|, XXZ |delta - 1|, edges 0.1 and 0.25 (bins 0, 1, 2), LFIM by hx, edges 0.35 and 0.5. A bin with fewer than 20 trajectories is greyed and excluded from tests.
Primary contrasts, on ID `test` at tau <= 5, canonical split, horizon observable, alpha 0.1, one-sided, cluster bootstrap over Hamiltonian cells (2000 resamples, seed 20261126):
- near-critical bin 0 minus far bin 2 of simultaneous SC-sim coverage, TFIM and XXZ (hypothesis: negative);
- late time bin [4, 5] minus early bin [0, 1) of pointwise SC-pw coverage, three families (hypothesis: negative).
Holm over these 5 contrasts. R5 is supported if at least one survives Holm in the hypothesised direction while marginal ID coverage holds (Phase 4 R1); falsified if none does (flat); a significant contrast in the opposite direction is reported as such. LFIM phase bins, size contrasts, all shift-set conditional tables, Fig. 5 and the MP-pw repair test are descriptive.

## 10. Comparison family (Phase 5 parts)
Estimator and bootstrap as Amendment 5 section 8: one statistic per comparison, per family on the horizon observable at alpha 0.1, averaged over families, canonical split, cluster bootstrap over Hamiltonian cells of the evaluated set (S3 cells are the extended grid already stored in the labels).
- **K1 shift parts:** |pointwise coverage of SC-pw - (1 - alpha)| minus the same for the ensemble, on S1, S2 (N = 14 and 16 pooled; S2N18 excluded), S3, S4 (S4a and S4b pooled; separate values descriptive).
- **K3:** |simultaneous coverage of weighted SC-sim - (1 - alpha)| minus the same for unweighted SC-sim, on S3; infinite bands count as covered; finite-band coverage reported beside it.
Raw p-values and intervals only; Holm over the full family K1 to K5 is applied in Phase 7.2. No other comparison is tested.

## 11. Checks fixed in advance
Regression: the Phase 5 apply path on ID `test` at tau <= 5 reproduces `conformal_canonical.csv` of Phase 4 to 1e-12. Placebo: random-cell bins on exchangeable ID data, 200 draws; the false-positive rate of the cluster-bootstrap contrast must lie inside the binomial band around 5%. Reproducibility: one full re-run reproduces all tables bit-for-bit.

## 12. Not done in Phase 5
No retraining, no recalibration, no rescaling of heuristics, no use of `tcal`, no tuning of gamma, C or bins on shifted labels. A bug found after this amendment goes through an incident entry and an amendment.
