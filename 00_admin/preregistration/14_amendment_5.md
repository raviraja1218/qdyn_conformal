# Preregistration Amendment 5 (Phase 4: uncertainty on exchangeable data)

Date: 2026-11-28
Status: written before any coverage, width or interval score was computed on the real `ccal`/`test` data. It changes no threshold, tolerance or hypothesis of Amendments 1 to 4d; it fixes how Phase 4 evaluates them. Where it conflicts with `claude/phase4_execution_plan.md` or its addendum 01, this amendment governs.
Governing documents: 01 to 04, Amendments 1, 1b, 2, 3, 4 to 4d. Amendment 1 governs conflicts; Amendment 3 governs point-metric definitions.

## 0. What had and had not been seen
Seen before this amendment: Phase 3 point accuracy and its dry-run conformal interface check on the pilot (n = 20 + 20 per family, coverage 0.95/0.65/0.70 TFIM/LFIM/XXZ at alpha 0.1); the `ccal`/`test` label metadata (ids, cells, parameters, initial-state kind, N), used for the exchangeability check; the pilot re-partition code test (`results/phase4/tables/pilot_repartition.csv`, 200 re-partitions x 10 seeds, no non-trivial row beyond 5 pp of target) and the heuristic-interval smoke test on the pilot.
Not seen: any residual, coverage, width or score on `ccal` or `test`.

## 1. Hypothesis labels
Phase 4 resolves **R1** (conformal vs heuristic interval coverage on ID data), tested together with document 01's **H2**, as fixed in Amendment 1b section 2. Document 01's H1 (FNO accuracy under 5%) is not resolved here; its verdict is written in Phase 7 from `tables/accuracy_bar_decision.csv`. The "H1" wording in Amendment 1 section 7 is the report's hypothesis now called R1.

## 2. Data and sets (guard)
Phase 4 reads only `ccal` and `test` (labels and predictions, tau in [0, 5], 101 points), `val` (only for the time-scale sigma(t) of method MC-sim) and the pilot subsets `ccal`, `val`, `test` (code tests only). It never reads `tcal`, `train`, S2, S2N18, S3, S4a, S4b, the pilot `tcal`/`train`/shift subsets, or any label beyond tau = 5. Access goes through `src/uncertainty/p4data.py`; `test_p4_guard.py` enforces this. FNO predictions use the window pass (tau <= 5), so the tau = 5 splice does not enter.
Nothing is retrained. No Phase 3 model is recalibrated or modified.

## 3. Calibration and test design
- **Canonical split:** `ccal` (240 trajectories) calibrates; `test` (720) evaluates.
- **Re-partitions:** pool = `ccal` + `test` (960 per family); 200 random partitions into 240 calibration and 720 test trajectories, seeded by `SeedSequence(20261126, spawn_key=(4, family_id, 0, r))`, r = 0..199, family_id tfim 0, lfim 1, xxz 2. The partition is by trajectory: the exchangeability check found that every `ccal` trajectory lies in a Hamiltonian cell that `test` also contains (cells shared 40/40, 93/100, 91/100 for ccal/test), so a cell-level split would not reproduce the real design. Pilot code tests use slot 1 in the spawn key.
- **Predictors:** each of the 10 FNO-P seeds (indices 0 to 9) is a replicate; CQR uses the FNO-Q heads of the same index. Reported: mean, SD and worst seed over seeds. Exploratory only, never in the verdict: E1 conformal around the 10-seed ensemble mean; E2 conformal around DeepONet.

## 4. Targets and coverage definitions
- Univariate intervals for each of m_z, m_x, c_zz, e per family.
- **Simultaneous coverage** (unit = trajectory, binary): the whole 101-point curve lies in the band. Exact Clopper-Pearson interval.
- **Pointwise coverage:** fraction of (trajectory, time) cells inside; cluster bootstrap over trajectories for its interval.
- **Trivial pairs** (Amendment 3 A2, from `accuracy_bar_decision.csv`): `e` in all three families and XXZ m_z. They are shown and flagged, and are excluded from every verdict below. The other 8 pairs are the verdict pairs.
- Horizon observable (m_z for TFIM and LFIM, c_zz for XXZ) is the headline observable in the figures.

## 5. Conformal methods
Rank rule (document 03, unchanged): threshold = k-th smallest score, k = ceil((n+1)(1-alpha)); infinite if k > n. At n = 240: k = 217 (alpha 0.1), 229 (alpha 0.05).
SC-pw, MC-pw (Mondrian, five time bins of width 1, [0,1) ... [4,5]), SC-sim (score = max over time of |y - y_hat|), MC-sim (score = max over time of |y - y_hat| / sigma(t), sigma(t) = per-time mean absolute residual of the same seed on `val`, floor 1e-8), CQR-pw, CQR-sim (heads at levels 0.05/0.95 for alpha 0.1 and 0.025/0.975 for alpha 0.05). Pointwise methods pool calibration scores over (trajectory, time) pairs and are valid on average over times. Simultaneous methods have a finite-sample guarantee per trajectory.
**Exploratory, never in a verdict:** MP-pw, Mondrian by phase bin (Amendment 1 section 5): distance to criticality d = |hx - 1| (TFIM), |delta - 1| (XXZ) with bins [0, 0.1), [0.1, 0.25), [0.25, inf); LFIM by hx with bins [0.2, 0.35), [0.35, 0.5), [0.5, 0.65]. Reported coverage by phase bin is informational; the formal conditional-coverage test (R5/H5) belongs to Phase 5.
Calibration parameters per (family, seed, method, alpha, partition) are stored as small `.npz` files with `apply_band` in `src/uncertainty/conformal.py`; Phase 5 and 6 apply them to shifted data without recalibration.

## 6. Heuristic intervals (no rescaling, no repair)
- **Ensemble:** 5 of the 10 FNO-P seeds drawn without replacement, B = 20 draws; interval = mean +/- z x (SD over members, ddof 1), z = 1.6449 (alpha 0.1), 1.9600 (0.05).
- **MC-dropout (FNO-D, 30 passes):** primary mean +/- z x std; variant: stored quantiles (0.05/0.95 and 0.025/0.975).
- **Quantile heads (FNO-Q, raw):** [q_0.05, q_0.95] and [q_0.025, q_0.975].
- **GP:** mean +/- z x predictive std, seed 0 only (labelled single-seed).
- **Crossed heads.** Raw quantile heads can cross (lower > upper; seen in up to 0.7% of pilot cells, FNO-Q only). They are kept raw: a crossed cell counts as not covered, mean width is taken over non-crossed cells, and the crossing fraction is reported beside every row. A sensitivity row uses the sorted heads (min, max). No heuristic interval is rescaled or recalibrated.

## 7. Decision rule for R1 / H2
The preregistered wording (Amendment 1 section 7) is kept: (a) conformal coverage lies inside the 95% binomial interval of 1 - alpha in all three families; (b) at least one ensemble or dropout interval misses nominal by more than 3 percentage points. Falsified if conformal misses nominal on iid data (then check the code first), or if every heuristic interval is calibrated (then report that).
Because one calibration draw of 240 has a coverage SD of 1.9 pp (1.4 pp at alpha 0.05) and the 720-trajectory binomial half-width is 2.19 pp (1.59 pp), a valid method falls outside the band on a single split about one time in three (document 01, H2: no claim is made that a finite test sample must fall inside a descriptive band). The rule is therefore fixed as follows:
- **(a)** For each family and each non-trivial observable, the mean simultaneous coverage of SC-sim over the 200 re-partitions and over the 10 seeds must lie inside the binomial band for n = 720 (nominal +/- 2.19 pp at alpha 0.1, +/- 1.59 pp at alpha 0.05), at both alpha levels. A family passes if all its non-trivial observables pass. Also reported, not decisive: the share of the 200 re-partitions whose realised coverage lies inside the band (about 0.67 expected for a valid method), the canonical single-split coverage with its Clopper-Pearson interval, and the distribution of realised coverage against Beta(k, n + 1 - k).
- **(b)** A heuristic (ensemble, MC-dropout Gaussian, MC-dropout quantile) "misses nominal" in a (family, non-trivial observable, alpha) cell if its pointwise coverage, averaged over seeds and draws, is more than 3 pp from 1 - alpha. (b) holds if at least one such cell exists. The number of missed cells out of all cells, and the same for quantile heads and GP, are reported.
- **Outcome categories:** supported ((a) and (b)); conformal valid, heuristics calibrated ((a) only, reported as such); conformal misses ((a) fails; falsified, code checked first); partial (any other combination). The result is reported with equal weight whichever way it falls.

## 8. Comparison family (K1, K2: ID parts)
Cluster bootstrap over Hamiltonian cells of `test` (2000 resamples, seed 20261126), canonical split only (not the re-partitions). One statistic per comparison, pooled over families by averaging the per-family statistic on the horizon observable at alpha 0.1; alpha 0.05 and per-family values are descriptive.
- **K1 (ID part):** |pointwise coverage of SC-pw - (1 - alpha)| minus |pointwise coverage of the ensemble - (1 - alpha)|.
- **K2:** mean width of SC-pw minus mean width of CQR-pw, each divided by the RMS of y on `test`.
Raw bootstrap p-values and 95% intervals are stored in `results/phase4/tables/k1_k2_id.csv`. Holm correction is applied once over the full family K1 to K5 in Phase 7.2, when the shift-axis parts of K1 and K3 to K5 exist. No other comparison is tested; conformal versus the other heuristics, and FNO versus DeepONet or GP, are descriptive.

## 9. Reporting rules
Coverage with Clopper-Pearson (simultaneous) or cluster bootstrap (pointwise); mean width, and width divided by RMS of y on `test`; Winkler interval score; coverage against tau (time bins) and by initial-state kind (informational); every seed and every observable shown, trivial pairs flagged, no seed or stratum excluded. With 720 test trajectories no coverage claim is finer than 2.3 pp at 90% (Amendment 1 section 4 stated 2.6 pp for about 500).
All randomness comes from numpy `Generator(SeedSequence(...))`; one full re-run must reproduce the coverage tables exactly.

## 10. Not done in Phase 4
No retraining, no tuning of any interval method on `test`, no rescaling of any heuristic, no use of `tcal` or of shifted data in a table (an interface check of `apply_band` on one shift set may run in step 4.5; its number is not used). A bug found after this amendment goes through an incident entry and a numbered amendment; later results are labelled post hoc. Thresholds are never relaxed after results are seen (Amendment 1).
