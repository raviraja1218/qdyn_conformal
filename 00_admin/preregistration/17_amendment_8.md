# Amendment 8: Phase 7 confirmatory family, verdict table, regeneration rules

Status: frozen before any Phase 7 statistic is computed. Applies to Phase 7 only.
It does not change any Phase 1 to 6 design, code, table or lock.

## 1. The Holm family (familywise alpha = 0.05, two-sided, 12 tests)

| # | Test | Statistic (as stored) | Source table |
|---|------|-----------------------|--------------|
| 1 | K1, ID | pooled over families, horizon observable, alpha 0.10 | results/phase4/tables/k1_k2_id.csv (scope pooled_over_families, comparison K1, role PRIMARY) |
| 2 | K1, S1 | mean over families | results/phase5/tables/k1_k3_shift.csv (role "K1 test") |
| 3 | K1, S2 (N = 14 and 16 pooled; S2N18 excluded) | same | same |
| 4 | K1, S3 | same | same |
| 5 | K1, S4 (S4a and S4b pooled) | same | same |
| 6 | K2, ID | pooled over families, horizon observable, alpha 0.10 | results/phase4/tables/k1_k2_id.csv (comparison K2, role PRIMARY) |
| 7 | K3, S3 | mean over families | results/phase5/tables/k1_k3_shift.csv (role "K3 test") |
| 8 | K4, ID test | pooled validated families (LFIM, XXZ), seed-averaged AUROC difference | results/phase6/tables/k4_auroc.csv |
| 9 to 12 | K5, S1, S2, S3, S4 | pooled validated families, alpha 0.10 | results/phase6/tables/k5_horizon.csv |

Rules:
1. The p-value of each test is the stored one (`p_boot` or `p_two` or the Phase 6 equivalent). No test is recomputed or re-bootstrapped in Phase 7.
2. Holm step-down over all 12 p-values, adjusted p = min(1, max over earlier ranks of (12 - rank + 1) * p).
3. TFIM-only and any exploratory (family, observable) pair is not a member of the family. K4 and K5 use the validated families only (Phase 6 rule).
4. The Phase 5 R5 Holm over 5 contrasts (Amendment 6, section 9) is a separate, finished Holm. It is not recomputed and is not merged into this family.
5. alpha = 0.05 K5 rows, family-level rows, S2N18 and all placebo rows are descriptive.

## 2. Floor p-values

Every bootstrap has 2000 resamples, so the smallest reportable two-sided p is about 0.001. A stored p at the floor is reported as "P <= 0.001 (resolution of 2000 resamples)". For Holm it enters as 0.001, which gives an adjusted value of at most 12 * 0.001 = 0.012, reported as "adjusted P <= 0.012". No exact tiny p-value is ever quoted, and no normal-approximation p is substituted.

## 3. Hypothesis verdict table

One row per preregistered hypothesis (R1 to R5, H2, H3 as already defined in earlier amendments). Columns: hypothesis, role (confirmatory or exploratory), preregistered statistic, source table, estimate, 95% CI, stored p, Holm-adjusted p (only for the 12 family members), verdict.
Verdict wording is copied from the locked outcome tables (r1_h2_outcome, r2_h3_outcome, r5_conditional_outcome, h3_risk_outcome, h4_auroc_outcome). Phase 7 adds no new verdict category and re-grades nothing. R3 is "partially supported". R4 is exploratory and "falsified".

## 4. Regeneration tolerance (step 7.1)

Tables derived from stored predictions are regenerated in a scratch directory. A table passes if its csv bytes are identical (gz compared after decompression). If bytes differ, it passes only if all non-numeric columns are equal, the NaN pattern is equal, and the maximum relative difference of numeric columns is at most 1e-12. Anything else is reported as a failure and is not smoothed over.
Not regenerated: model training (GPU, stored checkpoints and predictions are the root data), and step43 conformal calibration parameters (the script writes into data/predictions/intervals, outside git). Their integrity rests on the lock hashes.
The three superseded_* lock files fail verification by design and are listed, not counted as errors.

## 5. Wording constraints carried from Phase 6

The manuscript and README must state: TFIM horizon results are exploratory (all 10 seeds choose "never stop"); the preregistered half-width signal depends on time only (at most 5 values); S1 stops can be triggered at the tau = 5 splice; e0 is read from the t = 0 label; the preregistered loss counts failures up to the stop index, which differs from the older horizon_loss convention (largest effect on S2N18, S4a, S4b, up to -0.74); the GP baseline has one seed; ACI uses oracle feedback; weighted conformal is vacuous on S2 and TFIM S3; K4 AUROC contains a shared time trend; the placebo missed its band on two TFIM cells; memos 09 and 10 were written after seeing results; the compound-window table, the horizon store location, and the omitted CQR-sim and shuffled-signal controls are deviations.
