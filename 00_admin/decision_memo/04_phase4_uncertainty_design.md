# Decision memo 04: Phase 4 uncertainty design

Date: 2026-11-28. Companion to Amendment 5 (`00_admin/preregistration/14_amendment_5.md`) and `configs/phase4.json`. The amendment is binding; this memo records why.

## Evidence gathered in step 4.1 (no coverage on real ccal/test seen)
| Check | Result | Consequence |
|---|---|---|
| Entry: phase3-locked tag, checksums of Phases 1 to 3, 78 Phase 2 tests, 8 Phase 3 tests | all pass | Phase 4 starts from the locked state |
| ccal vs test | ids disjoint; ccal labels exactly 101 points; initial-state mix, N mix and parameter distributions show no shift (smallest p 0.07, flag level 0.01) | exchangeability assumption is plausible |
| Hamiltonian cells | all 240 ccal trajectories lie in cells that test also contains (cells ccal/test/shared: TFIM 40/40/40, LFIM 93/100/93, XXZ 91/100/91) | re-partitions are by trajectory, not by cell |
| Pilot re-partition test (200 x 10 seeds, 6 methods, 2 alphas) | mean coverage within 5 pp of target for every non-trivial row; simultaneous-band means within about 1 pp | the 0.65/0.70 pilot flag from Phase 3 was one small-sample draw; the code is not biased |
| Heuristic intervals on the pilot | ensemble, MC-dropout and GP finite and ordered; raw FNO-Q heads cross in up to 0.7% of cells | crossed heads kept raw and reported (Amendment 5, section 6) |

## Why the decision rule uses the mean over re-partitions
One 240-trajectory calibration draw has coverage SD 1.9 pp at alpha 0.1 (1.4 pp at 0.05); with the 720-trajectory sampling error the total SD is about 2.2 pp (1.6 pp), the same size as the binomial half-width (2.19 pp, 1.59 pp). A valid conformal method therefore leaves the band on a single split about one time in three, per family and alpha. Document 01 H2 already says no finite test sample is required to fall inside a descriptive band. The mean over 200 partitions removes that sampling noise; the share of partitions inside the band (about 0.67 if valid) and the Beta comparison are reported next to it so the check stays informative.

## Why these methods and targets
- Simultaneous bands have a finite-sample guarantee per trajectory (the exchangeable unit); pointwise bands are valid on average over times. Both are reported because Amendment 1 asks for both.
- The preregistered coverage unit is binary only for the simultaneous version, so the binomial band and Clopper-Pearson interval apply there; pointwise coverage uses a cluster bootstrap by trajectory.
- Trivial pairs (e everywhere, XXZ m_z) are shown but excluded from verdicts, as in Amendment 3. The other eight pairs include the four that miss the 5% accuracy bar. Conformal validity does not depend on accuracy, so coverage should hold there, with wide and heterogeneous intervals (the error is concentrated in zbits initial states). This is stated before any number exists.
- Heuristic intervals stay uncalibrated on purpose; rescaling them would turn them into conformal methods.
- MC-sim uses a per-time scale from `val`, which is disjoint from ccal and test. `val` was used for model selection in Phase 3; that does not touch calibration validity and is stated in Methods.
- The phase-bin Mondrian variant is exploratory because Amendment 1 section 5 ties phase bins to the conditional-coverage test (R5/H5), which is Phase 5.

## Items left for confirmation or later steps
- family_id order (tfim, lfim, xxz) is taken from the Phase 2 convention; it must be confirmed against `src/simulation` before the design is tagged; if it differs, correct `partition.py`, Amendment 5 section 3 and `configs/phase4.json` first.
- K1/K2 use one pooled statistic each at alpha 0.1; this is a proposal within the preregistered family and is fixed by this amendment. Holm over K1 to K5 is applied in Phase 7.2.
- The Phase 4 time estimate (about one to two working days) is unbenchmarked; step 4.3 measures it.
- Phase 6 note: calibration labels stop at tau = 5, so a certified horizon beyond 5 is an extrapolation; TFIM at tolerance 0.05 has 0 to 5 failing tcal trajectories per seed.

## Risks and handling
| Risk | Handling |
|---|---|
| Heavy-tailed residuals from zbits states | marginal coverage still valid; per-kind coverage informational; formal conditional test in Phase 5 |
| Simultaneous bands wide and uninformative | report normalized widths and the time-scaled band; no usefulness claim beyond the tables |
| GP has seed 0 only | labelled single-seed |
| Ensemble of 5 members gives a noisy SD | B = 20 draws with their spread; Gaussian z-interval stated as the construction |
| Bug found after freeze | incident entry and numbered amendment; later results labelled post hoc |
