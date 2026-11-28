**Table 2. Coverage under distribution shift (SC-sim, horizon observable, alpha = 0.10, nominal 0.90) and preregistered contrasts**

| Axis | Condition | TFIM | LFIM | XXZ | K1/K3 contrast (95% CI) | Holm-adjusted P |
|---|---|---|---|---|---|---|
| ID | ID | 0.890 [0.865, 0.912] | 0.906 [0.882, 0.926] | 0.913 [0.889, 0.932] | -0.0314 [-0.0376, -0.0209] | <= 0.012 |
| Time (tau 5 to 10) | S1 | 0.181 [0.154, 0.212] | 0.244 [0.217, 0.282] | 0.444 [0.428, 0.502] | -0.0515 [-0.0602, -0.0426] | <= 0.012 |
| Size | N=14 | 0.439 [0.373, 0.488] | 0.759 [0.715, 0.813] | 0.500 [0.462, 0.578] | +0.2155 [+0.2045, +0.2268] | <= 0.012 |
| Size | N=16 | 0.068 [0.031, 0.102] | 0.558 [0.498, 0.640] | 0.108 [0.078, 0.173] | pooled above |  |
| Size | N=18 | 0.003 [0.000, 0.036] | 0.326 [0.239, 0.431] | 0.015 [0.002, 0.070] | not in K1 (descriptive) |  |
| Parameters | S3 | 0.370 [0.324, 0.397] | 0.584 [0.555, 0.630] | 0.539 [0.514, 0.589] | +0.1302 [+0.0971, +0.1621] | <= 0.012 |
| Initial state | S4a | 0.000 [0.000, 0.006] | 0.022 [0.014, 0.040] | 0.030 [0.020, 0.049] | +0.4444 [+0.4336, +0.4551] | <= 0.012 |
| Initial state | S4b | 0.087 [0.059, 0.102] | 0.198 [0.176, 0.239] | 0.043 [0.030, 0.063] | pooled above |  |
| Parameters | S3 weighted vs unweighted (K3) | - | - | - | -0.2867 [-0.3391, -0.2360] | <= 0.012 |

Coverage: mean over seeds and partitions with Clopper-Pearson 95% interval (results/phase5/tables/fig3_shift_coverage_data.csv). K1 = |pointwise coverage - 0.90| of split conformal minus that of the ensemble, horizon observable, alpha 0.10 (negative: split conformal closer to nominal); K3 as defined in Amendment 1 section 4. Contrasts from results/phase5/tables/k1_k3_shift.csv and K1 ID from results/phase4/tables/k1_k2_id.csv, cluster bootstrap over Hamiltonian cells (2000 resamples), pooled over families.
Holm correction over the 12-test family of Amendment 8; P at the bootstrap floor is reported as <= 0.012 after adjustment (resolution of 2000 resamples).
